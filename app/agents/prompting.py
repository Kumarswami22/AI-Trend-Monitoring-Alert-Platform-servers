"""Prompt templates (``app/agents/prompts/*.md``) and the item blocks fed to the LLM.

Items are labelled ``1``, ``2``, ... within each prompt rather than by their
hash ids: small local models copy short ids back far more reliably.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import cache
from importlib import resources
from string import Template

from app.agents.digest import SECTION_TITLES, DigestItem
from app.collectors.base import Category

SECTION_GUIDANCE: dict[Category, str] = {
    Category.NEWS: (
        "These are AI news stories from lab blogs, the tech press and Hacker News. Explain what "
        "happened and who is involved."
    ),
    Category.GITHUB: (
        "These are GitHub repositories gaining stars this week. Say what the project does and who "
        "it is for. You may quote the star counts from 'facts' exactly as written."
    ),
    Category.PAPERS: (
        "These are research papers. Summarise the problem, the approach and the main result as "
        "stated in the abstract. Make 'why_it_matters' a one-line takeaway."
    ),
    Category.BENCHMARKS: (
        "These are leaderboard movements and new benchmark papers. For leaderboard items, state "
        "what moved and by how much using only the numbers in 'facts' (for example 'rank 9 to "
        "3'); if facts give no previous_rank, state only the current rank and what the model "
        "is. For benchmark papers, say what the benchmark measures."
    ),
    Category.STARTUPS: (
        "These are startup launches and funding announcements. Name the company and what it "
        "builds. Mention a funding amount or round only if it appears in the item."
    ),
}

# Popularity counts (HN points, paper upvotes) are deliberately NOT shown to the model:
# small models narrate them ("highly rated with many comments") instead of the substance.
_FACT_KEYS: dict[Category, tuple[str, ...]] = {
    Category.NEWS: (),
    Category.GITHUB: ("stars_gained", "stars"),
    Category.PAPERS: (),
    Category.BENCHMARKS: ("rank", "previous_rank", "rank_change", "score"),
    Category.STARTUPS: (),
}
_MOVEMENT_FACT = {
    "baseline": "current position only (do not describe any rise, fall or change)",
    "new": "new entry this week (was not on last week's list; no previous rank)",
    "up": "climbed since last week",
    "down": "fell since last week",
}
_EXTRA_FACT_KEYS = (
    "language",
    "company",
    "funding",
    "funding_round",
    "leaderboard",
    "organization",
)
MAX_TEXT_CHARS = 900


@cache
def load_prompt(name: str) -> str:
    """Read ``app/agents/prompts/<name>.md``."""
    return (resources.files("app.agents") / "prompts" / f"{name}.md").read_text(encoding="utf-8")


def system_prompt() -> str:
    """The shared system prompt with the anti-hallucination rules."""
    return load_prompt("system").strip()


def facts_line(item: DigestItem) -> str:
    """Structured numbers/labels the model may use verbatim."""
    parts = [
        f"{key}={item.metrics[key]:,.0f}"
        for key in _FACT_KEYS[item.category]
        if item.metrics.get(key)
    ]
    parts += [f"{k}={item.extra[k]}" for k in _EXTRA_FACT_KEYS if item.extra.get(k)]
    if movement := _MOVEMENT_FACT.get(str(item.extra.get("movement", ""))):
        parts.append(f"movement={movement}")
    if item.authors and item.category is Category.PAPERS:
        names = ", ".join(item.authors[:4]) + (" et al." if len(item.authors) > 4 else "")
        parts.append(f"authors={names}")
    return "; ".join(parts) or "none"


def item_block(label: str, item: DigestItem) -> str:
    """One ``<item>`` block."""
    text = item.source_text[:MAX_TEXT_CHARS] or "(no description provided)"
    return (
        f'<item id="{label}">\n'
        f"title: {item.title}\n"
        f"source: {item.source}\n"
        f"facts: {facts_line(item)}\n"
        f"text: {text}\n"
        f"</item>"
    )


def section_prompt(
    category: Category,
    items: Sequence[DigestItem],
    feedback: Mapping[str, Sequence[str]] | None = None,
) -> str:
    """Prompt asking for summaries of ``items`` (labelled 1..n)."""
    notes = []
    for n, item in enumerate(items, start=1):
        for problem in (feedback or {}).get(item.id, []):
            notes.append(f"- Item {n}: your previous answer was rejected because {problem}.")
    feedback_text = (
        "\nIMPORTANT: fix these problems from your previous attempt:\n" + "\n".join(notes) + "\n"
        if notes
        else ""
    )
    return Template(load_prompt("summarize_section")).substitute(
        section_title=SECTION_TITLES[category],
        section_guidance=SECTION_GUIDANCE[category],
        count=len(items),
        feedback=feedback_text,
        items="\n".join(item_block(str(n), i) for n, i in enumerate(items, start=1)),
    )


def editor_prompt(
    items: Sequence[DigestItem], date_range: str, problems: Sequence[str] = ()
) -> str:
    """Prompt for intro, subject headline and top 3 (items labelled 1..n)."""
    blocks = [
        f'<item id="{n}">\nsection: {SECTION_TITLES[i.category]}\ntitle: {i.title}\n'
        f"summary: {i.summary or i.source_text[:300]}\n</item>"
        for n, i in enumerate(items, start=1)
    ]
    feedback_text = (
        "\nIMPORTANT: your previous answer was rejected because: " + "; ".join(problems) + ".\n"
        if problems
        else ""
    )
    return Template(load_prompt("editor")).substitute(
        date_range=date_range, feedback=feedback_text, items="\n".join(blocks)
    )
