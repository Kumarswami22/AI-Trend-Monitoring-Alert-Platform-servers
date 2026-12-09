"""Trending AI/ML GitHub repositories.

Two complementary sources:

* **GitHub Search API**: repos *created* inside the window with AI topics,
  sorted by stars. For a brand-new repo, total stars == stars gained.
* **github.com/trending?since=weekly**: established repos with the most stars
  gained this week (the API has no "stars gained" metric), AI-filtered. It also
  serves as the fallback when the Search API is rate-limited.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from bs4 import BeautifulSoup, Tag

from app.collectors.base import Category, CollectedItem, Collector, CollectorContext, SourceMap
from app.collectors.http import HttpClient
from app.collectors.utils import is_ai_related, parse_datetime, truncate

GITHUB_SEARCH_URL = "https://api.github.com/search/repositories"
GITHUB_TRENDING_URL = "https://github.com/trending"

DEFAULT_TOPICS: tuple[str, ...] = (
    "llm",
    "large-language-models",
    "machine-learning",
    "deep-learning",
    "artificial-intelligence",
    "generative-ai",
    "ai-agents",
    "rag",
)
_NUMBER = re.compile(r"[\d,]+")


class GitHubCollector(Collector):
    """Collects trending AI repositories."""

    name = "github"
    category = Category.GITHUB

    def __init__(self, topics: Sequence[str] = DEFAULT_TOPICS, *, min_stars: int = 25) -> None:
        self.topics = tuple(topics)
        self.min_stars = min_stars

    def sources(self, ctx: CollectorContext) -> SourceMap:
        headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
        if ctx.settings.github_token:
            headers["Authorization"] = f"Bearer {ctx.settings.github_token.get_secret_value()}"
        return {
            "github-search": self._search(ctx, headers),
            "github-trending": fetch_trending(ctx.http),
        }

    def sort_key(self, item: CollectedItem) -> tuple[float, float]:
        """Rank by stars gained in the period, then total stars."""
        return item.metrics.get("stars_gained", 0.0), item.metrics.get("stars", 0.0)

    async def _search(self, ctx: CollectorContext, headers: dict[str, str]) -> list[CollectedItem]:
        since = ctx.window.start.date().isoformat()
        items: list[CollectedItem] = []
        errors: list[Exception] = []
        for topic in self.topics:  # sequential: the search API allows ~10 req/min
            try:
                data = await ctx.http.get_json(
                    GITHUB_SEARCH_URL,
                    params={
                        "q": f"topic:{topic} created:>={since} stars:>={self.min_stars}",
                        "sort": "stars",
                        "order": "desc",
                        "per_page": 20,
                    },
                    headers=headers,
                )
            except Exception as exc:
                errors.append(exc)
                continue
            items.extend(
                item for repo in data.get("items", []) if (item := search_repo_to_item(repo))
            )
        if not items and errors:
            raise errors[0]
        return items


def search_repo_to_item(repo: dict[str, Any]) -> CollectedItem | None:
    """Convert a Search API repository object to an item."""
    if repo.get("fork") or repo.get("archived") or not repo.get("html_url"):
        return None
    if not repo.get("full_name"):
        return None
    stars = float(repo.get("stargazers_count") or 0)
    return CollectedItem(
        category=Category.GITHUB,
        source="GitHub Search",
        title=repo["full_name"],
        url=repo["html_url"],
        summary=truncate(repo.get("description") or "", 500),
        published_at=parse_datetime(repo.get("created_at")),
        authors=[repo["owner"]["login"]] if repo.get("owner") else [],
        metrics={
            "stars": stars,
            "stars_gained": stars,
            "forks": float(repo.get("forks_count") or 0),
        },
        extra={
            "language": repo.get("language"),
            "topics": list(repo.get("topics") or [])[:8],
            "created_at": repo.get("created_at"),
            "new_repo": True,
        },
    )


async def fetch_trending(http: HttpClient, since: str = "weekly") -> list[CollectedItem]:
    """Scrape github.com/trending and keep AI-related repositories."""
    html = await http.get_text(GITHUB_TRENDING_URL, params={"since": since})
    items = parse_trending(html)
    if not items and "Box-row" not in html:
        raise ValueError("No repositories found on GitHub trending (layout changed?)")
    return items


def parse_trending(html: str) -> list[CollectedItem]:
    """Parse the trending page; repos whose name/description lack AI keywords are dropped."""
    soup = BeautifulSoup(html, "html.parser")
    items: list[CollectedItem] = []
    for row in soup.select("article.Box-row"):
        link = row.select_one("h2 a")
        if not isinstance(link, Tag) or not link.get("href"):
            continue
        full_name = "/".join(p.strip() for p in str(link["href"]).strip("/").split("/")[:2])
        desc_tag = row.select_one("p")
        description = desc_tag.get_text(" ", strip=True) if isinstance(desc_tag, Tag) else ""
        if not is_ai_related(full_name.replace("-", " ").replace("_", " "), description):
            continue
        lang_tag = row.select_one('[itemprop="programmingLanguage"]')
        items.append(
            CollectedItem(
                category=Category.GITHUB,
                source="GitHub Trending",
                title=full_name,
                url=f"https://github.com/{full_name}",
                summary=truncate(description, 500),
                metrics={
                    "stars": _first_number(row.select_one('a[href$="/stargazers"]')),
                    "stars_gained": _first_number(row.select_one("span.float-sm-right")),
                    "forks": _first_number(row.select_one('a[href$="/forks"]')),
                },
                extra={
                    "language": lang_tag.get_text(strip=True) if isinstance(lang_tag, Tag) else None
                },
            )
        )
    return items


def _first_number(tag: Tag | None) -> float:
    if not isinstance(tag, Tag):
        return 0.0
    match = _NUMBER.search(tag.get_text(" ", strip=True))
    return float(match.group(0).replace(",", "")) if match else 0.0
