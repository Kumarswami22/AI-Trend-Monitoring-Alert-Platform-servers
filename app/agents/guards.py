"""Grounding checks for LLM prose (anti-hallucination rules).

* LLM text must not contain links: every link comes from collected data.
* Every number in LLM text must be supported by the item's source facts
  (text or metrics), allowing for human formatting such as ``12.3K`` or
  ``1,234``. Small counts (<= 10) are ignored because they are usually words
  like "two models" or list counts, and flagging them would cause noise.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

_URL = re.compile(
    r"(https?://\S+|www\.\S+|\b[\w-]+\.(?:com|ai|io|org|net|dev|co|app|so|gg|xyz)(?:/\S*)?\b)",
    re.IGNORECASE,
)
_NUMBER = re.compile(
    r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*(%|(?:k|m|b|bn|million|billion|thousand)\b)?",
    re.IGNORECASE,
)
_SCALE = {"k": 1e3, "thousand": 1e3, "m": 1e6, "million": 1e6, "b": 1e9, "bn": 1e9, "billion": 1e9}
_TOLERANCE = 0.06  # 6%: "12.3K" for 12,345 stars, "$1.7B" for 1.72e9


def find_urls(text: str) -> list[str]:
    """URLs or bare domains mentioned in ``text``."""
    return [m.group(0) for m in _URL.finditer(text)]


def strip_urls(text: str) -> str:
    """Remove URLs/domains from LLM prose (defence in depth after QC)."""
    return " ".join(_URL.sub("", text).split())


def _numbers(text: str) -> list[tuple[str, float]]:
    found: list[tuple[str, float]] = []
    for match in _NUMBER.finditer(text):
        raw, unit = match.group(1), (match.group(2) or "").lower()
        try:
            value = float(raw.replace(",", ""))
        except ValueError:
            continue
        if unit in _SCALE:
            value *= _SCALE[unit]
        found.append((match.group(0).strip(), value))
    return found


def unsupported_numbers(
    text: str, evidence: str, metrics: Iterable[float] = (), *, current_year: int | None = None
) -> list[str]:
    """Numbers in ``text`` that do not appear in ``evidence`` or ``metrics``.

    Returns the offending tokens as written (e.g. ``["42%", "3.5M"]``).
    """
    supported = [v for _, v in _numbers(evidence)] + [float(m) for m in metrics]
    # Raw digits in evidence also count ("GPT-5", "Qwen4-35B" -> 5, 4, 35).
    supported += [float(d) for d in re.findall(r"\d+(?:\.\d+)?", evidence)]
    problems: list[str] = []
    for token, value in _numbers(text):
        if value <= 10:
            continue
        if current_year and abs(value - current_year) <= 1 and float(value).is_integer():
            continue
        if not any(_close(value, s) for s in supported):
            problems.append(token)
    return problems


def _close(a: float, b: float) -> bool:
    if a == b:
        return True
    if b == 0:
        return False
    return abs(a - b) / abs(b) <= _TOLERANCE
