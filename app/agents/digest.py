"""Digest data model (what the newsletter contains) and LLM output schemas.

Anti-hallucination contract:

* ``title``, ``url``, ``source``, ``metrics`` and every link come from collected
  data and are never touched by the LLM.
* The LLM only writes prose: ``summary``, ``why_it_matters``, the intro and the
  "top 3" headlines/blurbs, each tied to an item ``id`` we supplied.
* ``source_text`` keeps the raw collected text, the evidence that quality
  checks compare the LLM prose against.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from app.collectors.base import Category, CollectedItem

SECTION_ORDER: tuple[Category, ...] = (
    Category.NEWS,
    Category.GITHUB,
    Category.PAPERS,
    Category.BENCHMARKS,
    Category.STARTUPS,
)
SECTION_TITLES: dict[Category, str] = {
    Category.NEWS: "Top Stories",
    Category.GITHUB: "Trending Repos",
    Category.PAPERS: "Research Papers",
    Category.BENCHMARKS: "Benchmarks & Leaderboards",
    Category.STARTUPS: "New Startups",
}
SECTION_EMOJI: dict[Category, str] = {
    Category.NEWS: "📰",
    Category.GITHUB: "⭐",
    Category.PAPERS: "📄",
    Category.BENCHMARKS: "📊",
    Category.STARTUPS: "🚀",
}
#: ``extra`` keys whose values are links that may legitimately appear in the email.
LINK_EXTRA_KEYS = ("discussion_url", "hf_url", "leaderboard_url", "github_repo")


class DigestItem(BaseModel):
    """A ranked, summarised item as it appears in the newsletter."""

    id: str
    category: Category
    title: str
    url: str
    source: str
    source_text: str = ""
    summary: str = ""
    why_it_matters: str = ""
    llm_summarized: bool = False
    published_at: datetime | None = None
    authors: list[str] = Field(default_factory=list)
    metrics: dict[str, float] = Field(default_factory=dict)
    extra: dict[str, Any] = Field(default_factory=dict)
    score: float = 0.0

    @classmethod
    def from_collected(cls, item: CollectedItem, score: float) -> DigestItem:
        """Wrap a collected item; prose fields start empty."""
        return cls(
            id=item.id,
            category=item.category,
            title=item.title,
            url=item.url,
            source=item.source,
            source_text=item.summary,
            published_at=item.published_at,
            authors=item.authors,
            metrics=item.metrics,
            extra=item.extra,
            score=round(score, 4),
        )

    @property
    def links(self) -> set[str]:
        """Every URL this item may contribute to the email."""
        links = {self.url}
        for key in LINK_EXTRA_KEYS:
            value = self.extra.get(key)
            if isinstance(value, str) and value.startswith("http"):
                links.add(value)
        return links

    @property
    def evidence(self) -> str:
        """All source facts the LLM was given (for grounding checks)."""
        facts = " ".join(f"{k} {v:g}" for k, v in self.metrics.items())
        extra = " ".join(
            str(v) for k, v in self.extra.items() if isinstance(v, str | int | float) and k != "id"
        )
        return f"{self.title} {self.source_text} {' '.join(self.authors)} {facts} {extra}"


class TopPick(BaseModel):
    """One entry of "Top 3 things to know this week"."""

    item_id: str
    headline: str
    blurb: str = ""


class Digest(BaseModel):
    """The complete newsletter content (stored as ``newsletter_runs.content_json``)."""

    run_key: str
    mode: str
    window_start: datetime
    window_end: datetime
    generated_at: datetime
    model: str
    llm_ok: bool = True
    subject_headline: str = ""
    intro: str = ""
    top_picks: list[TopPick] = Field(default_factory=list)
    sections: dict[Category, list[DigestItem]] = Field(default_factory=dict)
    collector_errors: list[str] = Field(default_factory=list)

    def items(self) -> list[DigestItem]:
        """All items in section order."""
        return [i for cat in SECTION_ORDER for i in self.sections.get(cat, [])]

    def item(self, item_id: str) -> DigestItem | None:
        """Look up an item by id."""
        return next((i for i in self.items() if i.id == item_id), None)

    def allowed_links(self) -> set[str]:
        """Every URL that may appear in the email body (all from collected data)."""
        return {link for item in self.items() for link in item.links}


# --------------------------------------------------------------------------- #
# LLM output schemas (JSON-schema constrained)
# --------------------------------------------------------------------------- #


class ItemSummary(BaseModel):
    """LLM summary of one item."""

    id: str = Field(description="The exact id of the item being summarised.")
    summary: str = Field(description="2-3 sentences using only facts from the item.")
    why_it_matters: str = Field(description="One sentence: why this matters to practitioners.")


class SectionSummaries(BaseModel):
    """LLM output for one newsletter section."""

    items: list[ItemSummary]


class EditorPick(BaseModel):
    """LLM choice for the top-3 block."""

    id: str = Field(description="Exact id of the chosen item.")
    headline: str = Field(description="Punchy headline, at most 12 words.")
    blurb: str = Field(description="One sentence on why it is a top story.")


class EditorOutput(BaseModel):
    """LLM output for the editor step."""

    intro: str = Field(description="2-3 sentence intro paragraph for the issue.")
    top3: list[EditorPick] = Field(description="Exactly three picks from different sections.")
