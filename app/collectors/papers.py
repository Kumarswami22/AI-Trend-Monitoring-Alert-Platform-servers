"""Top research papers: Hugging Face Daily Papers (community upvotes) + arXiv.

HF Daily Papers is the popularity signal (upvotes). arXiv supplies the newest
submissions in cs.AI / cs.LG / cs.CL / cs.CV; with zero upvotes they sort after
HF papers, so they act as filler and as the fallback when HF is unavailable.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

import feedparser

from app.collectors.base import Category, CollectedItem, Collector, CollectorContext, SourceMap
from app.collectors.http import HttpClient
from app.collectors.sources import SUMMARY_CHARS, fetch_hf_daily_papers, hf_paper_to_item
from app.collectors.utils import arxiv_id_from, html_to_text, parse_datetime, truncate
from app.db.window import TimeWindow

ARXIV_API_URL = "http://export.arxiv.org/api/query"
DEFAULT_ARXIV_CATEGORIES: tuple[str, ...] = ("cs.AI", "cs.LG", "cs.CL", "cs.CV")


class PapersCollector(Collector):
    """Collects the most-discussed AI papers of the week."""

    name = "papers"
    category = Category.PAPERS

    def __init__(
        self,
        arxiv_categories: Sequence[str] = DEFAULT_ARXIV_CATEGORIES,
        *,
        arxiv_max_results: int = 50,
    ) -> None:
        self.arxiv_categories = tuple(arxiv_categories)
        self.arxiv_max_results = arxiv_max_results

    def sources(self, ctx: CollectorContext) -> SourceMap:
        return {
            "hf-daily-papers": self._hf(ctx),
            "arxiv": fetch_arxiv(
                ctx.http, ctx.window, self.arxiv_categories, max_results=self.arxiv_max_results
            ),
        }

    def sort_key(self, item: CollectedItem) -> tuple[float, float]:
        """Rank by community upvotes, then recency."""
        recency = item.published_at.timestamp() if item.published_at else 0.0
        return item.metrics.get("upvotes", 0.0), recency

    async def _hf(self, ctx: CollectorContext) -> list[CollectedItem]:
        entries = await fetch_hf_daily_papers(ctx.http, ctx.window)
        return [
            item
            for entry in entries
            if (item := hf_paper_to_item(entry, self.category, "Hugging Face Daily Papers"))
        ]


def _arxiv_ts(moment: datetime) -> str:
    return moment.strftime("%Y%m%d%H%M")


async def fetch_arxiv(
    http: HttpClient,
    window: TimeWindow,
    categories: Sequence[str],
    *,
    max_results: int = 50,
) -> list[CollectedItem]:
    """Newest arXiv submissions in ``categories`` submitted inside ``window``."""
    cats = " OR ".join(f"cat:{c}" for c in categories)
    query = f"({cats}) AND submittedDate:[{_arxiv_ts(window.start)} TO {_arxiv_ts(window.end)}]"
    body = await http.get_text(
        ARXIV_API_URL,
        params={
            "search_query": query,
            "sortBy": "submittedDate",
            "sortOrder": "descending",
            "max_results": max_results,
        },
    )
    return parse_arxiv(body)


def parse_arxiv(body: str) -> list[CollectedItem]:
    """Parse an arXiv Atom response."""
    parsed = feedparser.parse(body)
    if parsed.bozo and not parsed.entries:
        raise ValueError(f"Unparseable arXiv response: {parsed.get('bozo_exception')}")
    items: list[CollectedItem] = []
    for entry in parsed.entries:
        paper_id = arxiv_id_from(entry.get("id", ""))
        title = html_to_text(entry.get("title"))
        if not paper_id or not title:
            continue
        items.append(
            CollectedItem(
                category=Category.PAPERS,
                source="arXiv",
                title=title,
                url=f"https://arxiv.org/abs/{paper_id}",
                summary=truncate(html_to_text(entry.get("summary")), SUMMARY_CHARS),
                published_at=parse_datetime(entry.get("published_parsed")),
                authors=[a.get("name") for a in entry.get("authors", []) if a.get("name")],
                metrics={"upvotes": 0.0},
                extra={
                    "arxiv_id": paper_id,
                    "primary_category": (entry.get("arxiv_primary_category") or {}).get("term"),
                },
            )
        )
    return items
