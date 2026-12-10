"""De-duplication and ranking of collected items.

1. **Exact duplicates across sections** (same canonical URL): keep the item in
   the most specific section (startups > benchmarks > github > papers > news).
2. **Near duplicates** (same story, different URL): title similarity via
   sentence-transformers embeddings when installed, otherwise a lexical
   fallback (token Jaccard + character ratio).
3. **Score** = popularity (log-normalised within the section) + recency +
   relevance (AI keyword density) + a small source-authority prior.
4. **Select** the top ``n`` per section with a per-source diversity cap.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import structlog

from app.collectors.base import Category, CollectedItem
from app.db.window import TimeWindow

log = structlog.get_logger(__name__)

#: When one URL appears in several sections, keep it in the first listed here.
SECTION_PRIORITY: tuple[Category, ...] = (
    Category.STARTUPS,
    Category.BENCHMARKS,
    Category.GITHUB,
    Category.PAPERS,
    Category.NEWS,
)
#: Metric(s) that measure popularity in each section (max of those present).
POPULARITY_METRICS: dict[Category, tuple[str, ...]] = {
    Category.NEWS: ("points", "upvotes"),
    Category.GITHUB: ("stars_gained",),
    Category.PAPERS: ("upvotes",),
    Category.BENCHMARKS: ("rank_score",),
    Category.STARTUPS: ("points",),
}
#: Prior popularity (0-1) for sources without engagement metrics (official blogs, press).
SOURCE_PRIOR: dict[str, float] = {
    "OpenAI": 0.75,
    "Anthropic": 0.75,
    "Google DeepMind": 0.7,
    "Google AI": 0.6,
    "Meta AI": 0.6,
    "Hugging Face Blog": 0.55,
    "Google Research": 0.5,
    "MIT Technology Review": 0.5,
    "The Verge": 0.45,
    "TechCrunch": 0.5,
    "Product Hunt": 0.35,
}
DEFAULT_PRIOR = 0.3
MAX_PER_SOURCE: dict[Category, int] = {
    Category.NEWS: 2,
    Category.STARTUPS: 2,
    Category.BENCHMARKS: 2,  # leaderboard rows are near-identical; leave room for papers
}
WEIGHTS = {"popularity": 0.55, "recency": 0.30, "relevance": 0.15}

_WORD = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    [
        "a",
        "an",
        "the",
        "and",
        "or",
        "of",
        "to",
        "in",
        "on",
        "for",
        "with",
        "by",
        "from",
        "at",
        "is",
        "are",
        "was",
        "be",
        "as",
        "its",
        "it",
        "this",
        "that",
        "new",
        "how",
        "why",
        "what",
        "your",
        "you",
        "we",
        "our",
        "show",
        "hn",
    ]
)
_AI_TERMS = re.compile(
    r"\b(ai|llms?|model|models|agents?|agentic|gpt|transformer|diffusion|neural|reasoning|"
    r"inference|training|fine-?tun\w*|benchmark|multimodal|open[- ]source|robot\w*|"
    r"machine learning|deep learning|genai|generative)\b",
    re.IGNORECASE,
)

#: ``texts -> pairwise cosine similarity matrix``; see :mod:`app.agents.embeddings`.
SimilarityFn = Callable[[Sequence[str]], list[list[float]]]


@dataclass(frozen=True, slots=True)
class Ranked:
    """An item and its final score."""

    item: CollectedItem
    score: float


# --------------------------------------------------------------------------- #
# Duplicates
# --------------------------------------------------------------------------- #


def dedupe_across_sections(
    by_category: Mapping[Category, Sequence[CollectedItem]],
) -> dict[Category, list[CollectedItem]]:
    """Keep each canonical URL in only its highest-priority section."""
    owner: dict[str, Category] = {}
    for category in SECTION_PRIORITY:
        for item in by_category.get(category, []):
            owner.setdefault(item.id, category)
    return {cat: [i for i in items if owner.get(i.id) == cat] for cat, items in by_category.items()}


def _tokens(title: str) -> set[str]:
    return {w for w in _WORD.findall(title.lower()) if w not in _STOPWORDS}


def lexical_similarity(a: str, b: str) -> float:
    """Title similarity in [0, 1]: Jaccard overlap of content words.

    Character-level ratios are deliberately not used: templated titles such as
    "X is #1 on <board>" / "Y is #2 on <board>" look alike character-wise but
    are different items.
    """
    ta, tb = _tokens(a), _tokens(b)
    return len(ta & tb) / len(ta | tb) if ta and tb else 0.0


#: Repackaging suffixes: a GGUF / quantised / uncensored copy is the same model to readers.
_VARIANT_SUFFIX = re.compile(
    r"[-_.](?:gguf|ggml|awq|gptq|exl2|mlx|onnx|fp8|fp16|bf16|int4|int8|[248]bit|bnb"
    r"|q[2-8](?:_k)?(?:_[msl])?|uncensored|abliterated|imatrix|i1)$",
    re.IGNORECASE,
)


def base_model_key(entry: str) -> str:
    """``"unsloth/Qwen4-35B-A3B-GGUF"`` -> ``"qwen4-35b-a3b"`` (org and repackaging dropped)."""
    name = entry.rsplit("/", 1)[-1].lower()
    while (stripped := _VARIANT_SUFFIX.sub("", name)) != name:
        name = stripped
    return name


def same_base_model(a: str, b: str) -> bool:
    """Whether two leaderboard entries are variants of one model.

    One key must equal the other or extend it at a separator, so
    ``qwen4-35b-a3b-gsq-rco`` matches ``qwen4-35b-a3b`` but ``qwen4-350b`` does
    not match ``qwen4-35b``.
    """
    short, long_ = sorted((base_model_key(a), base_model_key(b)), key=len)
    if not short:
        return False
    return long_ == short or (long_.startswith(short) and long_[len(short)] in "-_.")


def remove_near_duplicates(
    ranked: Sequence[Ranked],
    *,
    similarity: SimilarityFn | None = None,
    embedding_threshold: float = 0.86,
    lexical_threshold: float = 0.6,
) -> list[Ranked]:
    """Drop lower-scored items whose title is a near-duplicate of a kept one.

    ``ranked`` must be sorted best-first; the first of each cluster survives.
    """
    if len(ranked) < 2:
        return list(ranked)
    titles = [r.item.title for r in ranked]
    matrix: list[list[float]] | None = None
    if similarity is not None:
        try:
            matrix = similarity(titles)
        except Exception as exc:  # embeddings are optional: fall back
            log.warning("embedding_similarity_failed", error=str(exc))
    kept: list[int] = []
    for i in range(len(ranked)):
        duplicate = False
        if "movement" in ranked[i].item.extra:
            # Leaderboard rows have templated titles, so compare the models themselves:
            # keep only the best-ranked of several repackagings of one model.
            entry = str(ranked[i].item.extra.get("entry", ""))
            twin = next(
                (
                    j
                    for j in kept
                    if "movement" in ranked[j].item.extra
                    and same_base_model(entry, str(ranked[j].item.extra.get("entry", "")))
                ),
                None,
            )
            if twin is None:
                kept.append(i)
            else:
                log.debug("model_variant_dropped", dropped=entry, kept=titles[twin])
            continue
        for j in kept:
            if "movement" in ranked[j].item.extra:
                continue
            if matrix is not None:
                duplicate = matrix[i][j] >= embedding_threshold
            else:
                duplicate = lexical_similarity(titles[i], titles[j]) >= lexical_threshold
            if duplicate:
                log.debug("near_duplicate", dropped=titles[i], kept=titles[j])
                break
        if not duplicate:
            kept.append(i)
    return [ranked[i] for i in kept]


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #


def _popularity_value(item: CollectedItem) -> float:
    if item.category is Category.STARTUPS and item.extra.get("funding_amount"):
        # $1M -> ~6, $100M -> ~8: comparable scale to log points.
        return math.log10(float(item.extra["funding_amount"])) * 60
    keys = POPULARITY_METRICS[item.category]
    return max((item.metrics.get(k, 0.0) for k in keys), default=0.0)


def score_items(items: Sequence[CollectedItem], window: TimeWindow) -> list[Ranked]:
    """Score items of *one* section, best first."""
    if not items:
        return []
    values = [_popularity_value(i) for i in items]
    top = max(values) or 1.0
    ranked: list[Ranked] = []
    for item, value in zip(items, values, strict=True):
        if value > 0:
            popularity = math.log1p(value) / math.log1p(top)
        else:
            popularity = SOURCE_PRIOR.get(item.source, DEFAULT_PRIOR)
        if item.published_at is None:
            recency = 0.5
        else:
            age = (window.end - item.published_at).total_seconds()
            recency = max(
                0.0, min(1.0, 1 - age / max(1.0, (window.end - window.start).total_seconds()))
            )
        hits = len(_AI_TERMS.findall(f"{item.title} {item.summary[:400]}"))
        relevance = min(1.0, hits / 3)
        score = (
            WEIGHTS["popularity"] * popularity
            + WEIGHTS["recency"] * recency
            + WEIGHTS["relevance"] * relevance
        )
        ranked.append(Ranked(item, score))
    ranked.sort(key=lambda r: r.score, reverse=True)
    return ranked


def select_top(ranked: Sequence[Ranked], n: int, max_per_source: int | None) -> list[Ranked]:
    """Take the best ``n`` with at most ``max_per_source`` from any one source."""
    chosen: list[Ranked] = []
    per_source: dict[str, int] = {}
    for r in ranked:
        count = per_source.get(r.item.source, 0)
        if max_per_source is not None and count >= max_per_source:
            continue
        chosen.append(r)
        per_source[r.item.source] = count + 1
        if len(chosen) >= n:
            break
    return chosen


def rank_sections(
    by_category: Mapping[Category, Sequence[CollectedItem]],
    window: TimeWindow,
    *,
    per_section: int = 3,
    similarity: SimilarityFn | None = None,
) -> dict[Category, list[Ranked]]:
    """Full dedupe + ranking pipeline; returns the top items per section."""
    deduped = dedupe_across_sections(by_category)
    result: dict[Category, list[Ranked]] = {}
    for category, items in deduped.items():
        scored = score_items(items, window)
        unique = remove_near_duplicates(scored, similarity=similarity)
        result[category] = select_top(unique, per_section, MAX_PER_SOURCE.get(category))
    return result
