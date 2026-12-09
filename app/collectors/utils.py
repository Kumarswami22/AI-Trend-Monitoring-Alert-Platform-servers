"""Pure helpers shared by collectors: URLs, dates, text, keyword matching."""

from __future__ import annotations

import hashlib
import html
import re
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from bs4 import BeautifulSoup

# --------------------------------------------------------------------------- #
# URLs
# --------------------------------------------------------------------------- #

_TRACKING_PARAMS = re.compile(
    r"^(utm_\w+|fbclid|gclid|mc_cid|mc_eid|ref|ref_src|source|guccounter|_hsenc|_hsmi|"
    r"mkt_tok|cmpid|ncid|soc_src|soc_trk|taid|smid)$",
    re.IGNORECASE,
)
_ARXIV_ID = re.compile(r"(\d{4}\.\d{4,5})(v\d+)?")
_ARXIV_HOSTS = {"arxiv.org", "export.arxiv.org", "huggingface.co", "alphaxiv.org"}


def clean_url(url: str) -> str:
    """Strip tracking parameters and fragments; keep the link otherwise intact.

    This is the form shown to readers, so it must stay a working URL.
    """
    url = url.strip()
    parts = urlsplit(url)
    if not parts.scheme or not parts.netloc:
        return url
    query = urlencode(
        [
            (k, v)
            for k, v in parse_qsl(parts.query, keep_blank_values=True)
            if not _TRACKING_PARAMS.match(k)
        ]
    )
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), parts.path or "/", query, ""))


def canonical_key(url: str) -> str:
    """Aggressively normalised identity of a URL, used only for de-duplication.

    * scheme, ``www.`` and trailing slashes are ignored;
    * arXiv abs/pdf/HF-papers links collapse to ``arxiv:<id>`` (version-less);
    * GitHub repository links collapse to ``github:<owner>/<repo>``.
    """
    parts = urlsplit(clean_url(url))
    host = parts.netloc.lower().removeprefix("www.")
    path = parts.path.rstrip("/")

    if host in _ARXIV_HOSTS and re.match(r"^/(abs|pdf|papers|html)/", path):
        match = _ARXIV_ID.search(path)
        if match:
            return f"arxiv:{match.group(1)}"
    if host == "github.com":
        segments = [s for s in path.split("/") if s]
        if len(segments) >= 2:
            return f"github:{segments[0].lower()}/{segments[1].lower()}"

    query = f"?{parts.query}" if parts.query else ""
    return f"{host}{path}{query}"


def url_id(url: str) -> str:
    """Short stable id derived from :func:`canonical_key`."""
    return hashlib.sha1(canonical_key(url).encode()).hexdigest()[:16]


def arxiv_id_from(text: str) -> str | None:
    """Extract a version-less arXiv id (``2612.05429``) from a URL or id string."""
    match = _ARXIV_ID.search(text)
    return match.group(1) if match else None


# --------------------------------------------------------------------------- #
# Dates
# --------------------------------------------------------------------------- #


def parse_datetime(value: Any) -> datetime | None:
    """Best-effort conversion of feed/API timestamps to aware UTC datetimes.

    Accepts ISO-8601 strings (``Z`` suffix included), Unix epoch numbers,
    ``time.struct_time`` (feedparser) and datetimes. Returns ``None`` on failure.
    """
    if value is None or value == "":
        return None
    try:
        if isinstance(value, datetime):
            dt = value
        elif isinstance(value, time.struct_time):
            dt = datetime(*value[:6], tzinfo=UTC)
        elif isinstance(value, int | float):
            dt = datetime.fromtimestamp(float(value), tz=UTC)
        elif isinstance(value, str):
            dt = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        else:
            return None
    except (ValueError, OverflowError, OSError, TypeError):
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


_HUMAN_DATE_FORMATS = ("%b %d, %Y", "%B %d, %Y", "%d %b %Y", "%d %B %Y", "%Y-%m-%d")


def parse_human_date(text: str) -> datetime | None:
    """Parse dates like ``"Dec 4, 2026"`` or ``"December 9, 2026"`` as UTC midnight."""
    cleaned = " ".join(text.replace("Sept", "Sep").split())
    for fmt in _HUMAN_DATE_FORMATS:
        try:
            return datetime.strptime(cleaned, fmt).replace(tzinfo=UTC)
        except ValueError:
            continue
    return parse_datetime(cleaned)


# --------------------------------------------------------------------------- #
# Text
# --------------------------------------------------------------------------- #


def html_to_text(value: str | None) -> str:
    """Strip HTML tags/entities and collapse whitespace."""
    if not value:
        return ""
    if "<" in value:
        value = BeautifulSoup(value, "html.parser").get_text(" ")
    return " ".join(html.unescape(value).split())


def truncate(text: str, limit: int) -> str:
    """Truncate on a word boundary, appending an ellipsis if shortened."""
    if len(text) <= limit:
        return text
    cut = text[: limit - 1].rsplit(" ", 1)[0].rstrip(" ,;:.-")
    return f"{cut}…"


# --------------------------------------------------------------------------- #
# Keyword matching
# --------------------------------------------------------------------------- #

_AI_PATTERN = re.compile(
    r"\b("
    r"a\.?i\.?|ai[- ]?(?:powered|native|first)|artificial intelligence|agi|asi|"
    r"machine learning|deep learning|reinforcement learning|neural (?:net|network)s?|"
    r"llms?|large language models?|language models?|foundation models?|slms?|vlms?|"
    r"gpt[- ]?\w*|chatgpt|openai|anthropic|claude|gemini|deepmind|llama|mistral|qwen|"
    r"deepseek|grok|copilot|hugging ?face|transformers?|diffusion|stable diffusion|"
    r"genai|generative|chatbots?|agents?|agentic|multi-?agent|rag|embeddings?|"
    r"fine-?tun(?:e|ed|ing)|inference|nlp|computer vision|multimodal|text-to-\w+|"
    r"speech recognition|tts|ml|mlops|nvidia|prompt(?:s|ing)?|"
    r"vector (?:db|database|search)|mcp|model context protocol|robotics?|humanoid"
    r")\b",
    re.IGNORECASE,
)


def is_ai_related(*texts: str | None) -> bool:
    """Whether any of ``texts`` mentions an AI/ML keyword."""
    return any(t and _AI_PATTERN.search(t) for t in texts)


# --------------------------------------------------------------------------- #
# Startup / funding extraction
# --------------------------------------------------------------------------- #

_FUNDING_PATTERN = re.compile(
    r"(?P<currency>[$€£])\s?(?P<amount>\d+(?:[.,]\d+)?)\s?(?P<unit>billion|million|bn|b|m|k)\b",
    re.IGNORECASE,
)
_ROUND_PATTERN = re.compile(
    r"\b(pre-seed|seed|series [a-h](?:\d)?|series [a-h] extension|growth round|ipo)\b",
    re.IGNORECASE,
)
_COMPANY_BEFORE_VERB = re.compile(
    r"^(?:[\w\s,'’.-]*?(?:startup|company|maker|platform)\s)?"
    r"(?P<name>[A-Z0-9][\w.&'’-]*(?:\s[A-Z0-9][\w.&'’-]*){0,3})"
    r",?\s(?:raises|raised|secures|secured|lands|landed|closes|closed|bags|nabs|gets|snags|"
    r"launches|launched|emerges|unveils|announces)\b"
)
_UNIT_MULTIPLIER = {"k": 1e3, "m": 1e6, "million": 1e6, "b": 1e9, "bn": 1e9, "billion": 1e9}
_UNIT_LABEL = {"k": "K", "m": "M", "million": "M", "b": "B", "bn": "B", "billion": "B"}


@dataclass(frozen=True, slots=True)
class StartupInfo:
    """Fields extracted heuristically from a startup headline/blurb."""

    company: str | None = None
    funding: str | None = None
    funding_amount: float | None = None
    funding_round: str | None = None
    is_funding: bool = False

    def as_extra(self) -> dict[str, Any]:
        """Non-empty fields as a dict for ``CollectedItem.extra``."""
        return {
            k: v
            for k, v in {
                "company": self.company,
                "funding": self.funding,
                "funding_amount": self.funding_amount,
                "funding_round": self.funding_round,
            }.items()
            if v is not None
        }


def extract_startup_info(title: str, text: str = "") -> StartupInfo:
    """Pull company name, funding amount and round out of a headline.

    Only the headline is searched for the company; the amount/round may come
    from the body. The LLM later refines these, but never invents them: if a
    value is not present here or in the source text, it stays empty.
    """
    title = " ".join(title.split())
    company: str | None = None

    for prefix in ("Show HN:", "Launch HN:"):
        if title.startswith(prefix):
            rest = title[len(prefix) :].strip()
            company = re.split(r"\s[–—:-]\s|:\s|,\s", rest, maxsplit=1)[0].strip() or None
            break
    else:
        match = _COMPANY_BEFORE_VERB.search(title)
        if match:
            company = match.group("name").strip()

    haystack = f"{title} {text}"
    money = _FUNDING_PATTERN.search(haystack)
    funding = amount = None
    if money:
        raw_amount = float(money.group("amount").replace(",", "."))
        unit = money.group("unit").lower()
        amount = raw_amount * _UNIT_MULTIPLIER[unit]
        funding = f"{money.group('currency')}{money.group('amount')}{_UNIT_LABEL[unit]}"
    rnd = _ROUND_PATTERN.search(haystack)
    funding_round = rnd.group(1).title().replace("Ipo", "IPO") if rnd else None
    is_funding = bool(
        money and re.search(r"\b(rais|fund|round|seed|series|invest|valu)", haystack, re.IGNORECASE)
    )
    return StartupInfo(
        company=company,
        funding=funding if is_funding else None,
        funding_amount=amount if is_funding else None,
        funding_round=funding_round,
        is_funding=is_funding or funding_round is not None,
    )
