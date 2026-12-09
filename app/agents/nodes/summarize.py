"""``summarizer`` and ``editor`` nodes: the only places the LLM writes text."""

from __future__ import annotations

import re
from typing import Any

import structlog

from app.agents.digest import (
    SECTION_ORDER,
    Digest,
    DigestItem,
    EditorOutput,
    SectionSummaries,
    TopPick,
)
from app.agents.guards import strip_urls
from app.agents.prompting import editor_prompt, section_prompt, system_prompt
from app.agents.state import Deps, GraphState
from app.collectors.base import Category
from app.llm.base import LLMError

log = structlog.get_logger(__name__)

EDITOR_KEY = "editor"
MAX_SUMMARY_CHARS = 650
MAX_WHY_CHARS = 280
_SENTENCE = re.compile(r"(?<=[.!?])\s+")


def clean_prose(text: str, limit: int) -> str:
    """Strip links, collapse whitespace and cap length on a sentence boundary."""
    text = strip_urls(" ".join(text.split())).strip().strip('"').strip()
    if len(text) <= limit:
        return text
    kept = ""
    for sentence in _SENTENCE.split(text):
        if len(kept) + len(sentence) + 1 > limit:
            break
        kept = f"{kept} {sentence}".strip()
    return kept or text[: limit - 1].rsplit(" ", 1)[0] + "…"


def extractive_summary(item: DigestItem, sentences: int = 2, limit: int = 320) -> str:
    """Fallback summary made only of source text (cannot hallucinate)."""
    parts = _SENTENCE.split(item.source_text.strip())
    return clean_prose(" ".join(parts[:sentences]), limit) if item.source_text else ""


def apply_extractive(item: DigestItem) -> None:
    """Replace LLM prose with source excerpts."""
    item.summary = extractive_summary(item)
    item.why_it_matters = ""
    item.llm_summarized = False


def make_summarizer(deps: Deps) -> Any:
    """Build the node: one LLM call per section (only flagged items on QC retries)."""

    async def summarizer(state: GraphState) -> dict[str, Any]:
        digest: Digest = state["digest"].model_copy(deep=True)
        feedback = state.get("qc_feedback") or {}
        retry = bool(state.get("qc_attempts"))
        system = system_prompt()
        calls = failures = 0

        for category in SECTION_ORDER:
            items = [i for i in digest.sections.get(category, []) if not retry or i.id in feedback]
            if not items:
                continue
            calls += 1
            try:
                output = await deps.llm.generate(
                    system=system,
                    prompt=section_prompt(category, items, feedback),
                    schema=SectionSummaries,
                )
                by_label = {s.id.strip().strip('"#').lower(): s for s in output.items}
            except LLMError as exc:
                failures += 1
                log.error("summarize_failed", section=category.value, error=str(exc))
                by_label = {}
            for n, item in enumerate(items, start=1):
                result = by_label.get(str(n)) or by_label.get(f"item {n}")
                if result is None and len(by_label) == len(items):
                    result = list(by_label.values())[n - 1]  # ids mangled but order kept
                summary = clean_prose(result.summary, MAX_SUMMARY_CHARS) if result else ""
                if result is not None and summary:
                    item.summary = summary
                    item.why_it_matters = clean_prose(result.why_it_matters, MAX_WHY_CHARS)
                    item.llm_summarized = True
                else:
                    apply_extractive(item)
        if calls:
            digest.llm_ok = digest.llm_ok and failures < calls
        log.info("summarized", llm_calls=calls, llm_failures=failures, retry=retry)
        return {"digest": digest}

    return summarizer


def fallback_intro(digest: Digest) -> str:
    """Deterministic intro used when the editor LLM call fails."""
    counts = {c: len(digest.sections.get(c, [])) for c in SECTION_ORDER}
    parts = [
        f"{counts[c]} {label}"
        for c, label in zip(
            SECTION_ORDER,
            (
                "top stories",
                "trending repos",
                "research papers",
                "leaderboard updates",
                "startup launches",
            ),
            strict=True,
        )
        if counts[c]
    ]
    return "Here is what happened in AI this week: " + ", ".join(parts) + "." if parts else ""


def make_editor(deps: Deps) -> Any:
    """Build the node writing the intro, subject headline and top 3."""

    async def editor(state: GraphState) -> dict[str, Any]:
        digest: Digest = state["digest"].model_copy(deep=True)
        feedback = state.get("qc_feedback") or {}
        if state.get("qc_attempts") and EDITOR_KEY not in feedback and digest.intro:
            return {}  # editor output already passed QC

        candidates = sorted(
            (i for c in SECTION_ORDER for i in digest.sections.get(c, [])[:3]),
            key=lambda i: i.score,
            reverse=True,
        )
        if not candidates:
            return {"digest": digest}
        date_range = f"{digest.window_start:%b %d} to {digest.window_end:%b %d, %Y}"
        output: EditorOutput | None = None
        try:
            output = await deps.llm.generate(
                system=system_prompt(),
                prompt=editor_prompt(candidates, date_range, feedback.get(EDITOR_KEY, [])),
                schema=EditorOutput,
            )
        except LLMError as exc:
            digest.llm_ok = False
            log.error("editor_failed", error=str(exc))

        picks: list[TopPick] = []
        used: set[Category] = set()
        if output is not None:
            for pick in output.top3:
                label = pick.id.strip().strip('"#')
                if not label.isdigit() or not 1 <= int(label) <= len(candidates):
                    continue
                item = candidates[int(label) - 1]
                if item.category in used:  # enforce one pick per section
                    continue
                picks.append(
                    TopPick(
                        item_id=item.id,
                        headline=clean_prose(pick.headline, 120) or item.title,
                        blurb=clean_prose(pick.blurb, 240),
                    )
                )
                used.add(item.category)
            digest.intro = clean_prose(output.intro, 700)

        # Top up to three picks with the best items from sections not yet used.
        chosen = {p.item_id for p in picks}
        for item in candidates:
            if len(picks) >= 3:
                break
            if item.id not in chosen and item.category not in used:
                picks.append(
                    TopPick(item_id=item.id, headline=item.title, blurb=item.why_it_matters)
                )
                used.add(item.category)
        digest.top_picks = picks
        digest.intro = digest.intro or fallback_intro(digest)
        digest.subject_headline = picks[0].headline if picks else ""
        return {"digest": digest}

    return editor
