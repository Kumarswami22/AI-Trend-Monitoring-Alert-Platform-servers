"""New AI startups: funding rounds and launches.

Sources: TechCrunch AI (funding/launch stories), Product Hunt (AI launches)
and Hacker News "Show HN"/"Launch HN" posts. Each item gets heuristically
extracted ``company`` / ``funding`` / ``funding_round`` fields in ``extra``;
the LLM may only restate these or what the source text says.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from app.collectors.base import Category, CollectedItem, Collector, CollectorContext, SourceMap
from app.collectors.sources import Feed, fetch_feed, hn_hit_to_item, search_hn
from app.collectors.utils import extract_startup_info, is_ai_related

_STARTUP_SIGNAL = re.compile(
    r"\b(raises?|raised|raising|funding|seed|series [a-h]|valuation|valued at|backed|"
    r"startup|launch(?:es|ed)?|debuts?|unveils?|emerges? from stealth|stealth|acquires?|"
    r"acquired|acquisition|founders?|y combinator|yc)\b",
    re.IGNORECASE,
)

_PH_SUFFIX = re.compile(r"\s*Discussion\s*\|\s*Link\s*$")

DEFAULT_STARTUP_FEEDS: tuple[Feed, ...] = (
    Feed("TechCrunch", "https://techcrunch.com/category/artificial-intelligence/feed/", limit=30),
    Feed(
        "Product Hunt",
        "https://www.producthunt.com/feed?category=artificial-intelligence",
        ai_filter=True,
        limit=20,
    ),
)


class StartupsCollector(Collector):
    """Collects AI startup funding and launch news."""

    name = "startups"
    category = Category.STARTUPS
    max_per_source = 15
    balance_sources = True

    def __init__(
        self, feeds: Sequence[Feed] = DEFAULT_STARTUP_FEEDS, *, show_hn_min_points: int = 20
    ) -> None:
        self.feeds = tuple(feeds)
        self.show_hn_min_points = show_hn_min_points

    def sources(self, ctx: CollectorContext) -> SourceMap:
        sources = {f"rss:{f.name}": self._feed(ctx, f) for f in self.feeds}
        sources["show-hn"] = self._show_hn(ctx)
        return sources

    def sort_key(self, item: CollectedItem) -> tuple[float, float]:
        """Funding news first (largest rounds), then launch popularity."""
        return float(item.extra.get("funding_amount") or 0.0), item.metrics.get("points", 0.0)

    async def _feed(self, ctx: CollectorContext, feed: Feed) -> list[CollectedItem]:
        is_launch_site = feed.name == "Product Hunt"

        def keep(title: str, summary: str) -> bool:
            return is_launch_site or bool(_STARTUP_SIGNAL.search(title))

        items = await fetch_feed(ctx.http, feed, self.category, keep=keep)
        if is_launch_site:  # PH summaries end with "Discussion | Link" anchor text
            items = [i.model_copy(update={"summary": _PH_SUFFIX.sub("", i.summary)}) for i in items]
        return [_enrich(i, launch=is_launch_site) for i in items]

    async def _show_hn(self, ctx: CollectorContext) -> list[CollectedItem]:
        hits = await search_hn(
            ctx.http, ctx.window, tags="show_hn", min_points=self.show_hn_min_points, hits=200
        )
        items: list[CollectedItem] = []
        for hit in hits:
            if not is_ai_related(hit.get("title")):  # body text is too noisy
                continue
            item = hn_hit_to_item(hit, self.category, "Show HN")
            if item:
                items.append(_enrich(item, launch=True))
        return items


def _enrich(item: CollectedItem, *, launch: bool) -> CollectedItem:
    """Attach extracted company/funding fields to ``extra``."""
    info = extract_startup_info(item.title, item.summary)
    extra = {**item.extra, **info.as_extra()}
    if launch and "company" not in extra:
        # Product Hunt titles are "<Product> - <tagline>"; Show HN handled by the extractor.
        name = re.split(r"\s[–—-]\s", item.title, maxsplit=1)[0].strip()
        if name and len(name) <= 60:
            extra["company"] = name
    extra["kind"] = "funding" if info.is_funding else "launch"
    return item.model_copy(update={"extra": extra})
