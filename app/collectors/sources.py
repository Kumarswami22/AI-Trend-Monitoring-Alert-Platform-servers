"""Source fetchers shared by several collectors (RSS, Hacker News, HF papers)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

import feedparser

from app.collectors.base import Category, CollectedItem
from app.collectors.http import HttpClient
from app.collectors.utils import (
    arxiv_id_from,
    html_to_text,
    is_ai_related,
    parse_datetime,
    truncate,
)
from app.db.window import TimeWindow

SUMMARY_CHARS = 1_200

# --------------------------------------------------------------------------- #
# RSS / Atom
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class Feed:
    """An RSS/Atom feed.

    Attributes:
        name: Display name, used as the item's ``source``.
        url: Feed URL.
        ai_filter: Keep only entries mentioning AI keywords (for general feeds).
        limit: Max entries taken from this feed.
    """

    name: str
    url: str
    ai_filter: bool = False
    limit: int = 15


async def fetch_feed(
    http: HttpClient,
    feed: Feed,
    category: Category,
    *,
    keep: Callable[[str, str], bool] | None = None,
) -> list[CollectedItem]:
    """Download and parse a feed into items.

    Args:
        keep: Optional extra predicate on ``(title, summary)``.

    Raises:
        HttpError: If the feed cannot be downloaded.
        ValueError: If the body is not a parseable feed.
    """
    body = await http.get_text(feed.url)
    parsed = feedparser.parse(body)
    if parsed.bozo and not parsed.entries:
        raise ValueError(f"Unparseable feed {feed.url}: {parsed.get('bozo_exception')}")

    items: list[CollectedItem] = []
    for entry in parsed.entries:
        title = html_to_text(entry.get("title"))
        link = entry.get("link") or ""
        if not title or not link.startswith("http"):
            continue
        summary = html_to_text(entry.get("summary") or entry.get("description"))
        if feed.ai_filter and not is_ai_related(title, summary):
            continue
        if keep is not None and not keep(title, summary):
            continue
        published = parse_datetime(entry.get("published_parsed") or entry.get("updated_parsed"))
        author = entry.get("author")
        items.append(
            CollectedItem(
                category=category,
                source=feed.name,
                title=title,
                url=link,
                summary=truncate(summary, SUMMARY_CHARS),
                published_at=published,
                authors=[author] if author else [],
            )
        )
        if len(items) >= feed.limit:
            break
    return items


# --------------------------------------------------------------------------- #
# Hacker News (Algolia search API)
# --------------------------------------------------------------------------- #

HN_SEARCH_URL = "https://hn.algolia.com/api/v1/search"
HN_ITEM_URL = "https://news.ycombinator.com/item?id={id}"


async def search_hn(
    http: HttpClient,
    window: TimeWindow,
    *,
    tags: str = "story",
    min_points: int = 50,
    hits: int = 300,
) -> list[dict[str, Any]]:
    """Return HN stories created inside ``window`` with at least ``min_points``."""
    params = {
        "tags": tags,
        "numericFilters": (
            f"created_at_i>={int(window.start.timestamp())},"
            f"created_at_i<{int(window.end.timestamp())},points>={min_points}"
        ),
        "hitsPerPage": hits,
    }
    data = await http.get_json(HN_SEARCH_URL, params=params)
    return list(data.get("hits", []))


def hn_hit_to_item(hit: dict[str, Any], category: Category, source: str) -> CollectedItem | None:
    """Convert an Algolia hit to an item (link-less posts point at the HN thread)."""
    title = (hit.get("title") or "").strip()
    object_id = hit.get("objectID")
    if not title or not object_id:
        return None
    discussion = HN_ITEM_URL.format(id=object_id)
    return CollectedItem(
        category=category,
        source=source,
        title=title,
        url=hit.get("url") or discussion,
        summary=truncate(html_to_text(hit.get("story_text")), SUMMARY_CHARS),
        published_at=parse_datetime(hit.get("created_at_i")),
        authors=[hit["author"]] if hit.get("author") else [],
        metrics={
            "points": float(hit.get("points") or 0),
            "comments": float(hit.get("num_comments") or 0),
        },
        extra={"discussion_url": discussion},
    )


# --------------------------------------------------------------------------- #
# Hugging Face Daily Papers
# --------------------------------------------------------------------------- #

HF_DAILY_PAPERS_URL = "https://huggingface.co/api/daily_papers"
MAX_PAPER_DAYS = 14


def window_dates(window: TimeWindow) -> list[date]:
    """Calendar dates (UTC) touched by ``window``, newest first, capped at 14."""
    first, last = window.start.date(), window.end.date()
    days = [last - timedelta(days=n) for n in range((last - first).days + 1)]
    return days[:MAX_PAPER_DAYS]


async def fetch_hf_daily_papers(http: HttpClient, window: TimeWindow) -> list[dict[str, Any]]:
    """Fetch the raw HF Daily Papers entries for every day of the window.

    Days with no list yet (e.g. today, early UTC) are skipped silently; if every
    day fails, the first error is raised so the source is reported as failed.
    """
    entries: list[dict[str, Any]] = []
    errors: list[Exception] = []
    for day in window_dates(window):
        try:
            data = await http.get_json(HF_DAILY_PAPERS_URL, params={"date": day.isoformat()})
        except Exception as exc:
            errors.append(exc)
            continue
        if isinstance(data, list):
            entries.extend(d for d in data if isinstance(d, dict))
    if not entries and errors:
        raise errors[0]
    return entries


def hf_paper_to_item(
    entry: dict[str, Any], category: Category, source: str
) -> CollectedItem | None:
    """Convert a Daily Papers entry to an item linking to arXiv."""
    paper = entry.get("paper") or {}
    paper_id = arxiv_id_from(str(paper.get("id", "")))
    title = (paper.get("title") or entry.get("title") or "").strip()
    if not paper_id or not title:
        return None
    authors = [a["name"] for a in paper.get("authors", []) if isinstance(a, dict) and a.get("name")]
    extra: dict[str, Any] = {
        "arxiv_id": paper_id,
        "hf_url": f"https://huggingface.co/papers/{paper_id}",
    }
    if paper.get("ai_keywords"):
        extra["keywords"] = list(paper["ai_keywords"])[:8]
    if paper.get("githubRepo"):
        extra["github_repo"] = paper["githubRepo"]
    if paper.get("organization") and isinstance(paper["organization"], dict):
        extra["organization"] = paper["organization"].get("fullname") or paper["organization"].get(
            "name"
        )
    return CollectedItem(
        category=category,
        source=source,
        title=title,
        url=f"https://arxiv.org/abs/{paper_id}",
        summary=truncate(html_to_text(paper.get("summary") or entry.get("summary")), SUMMARY_CHARS),
        published_at=parse_datetime(entry.get("publishedAt") or paper.get("submittedOnDailyAt")),
        authors=authors,
        metrics={
            "upvotes": float(paper.get("upvotes") or 0),
            "comments": float(entry.get("numComments") or 0),
            "github_stars": float(paper.get("githubStars") or 0),
        },
        extra=extra,
    )
