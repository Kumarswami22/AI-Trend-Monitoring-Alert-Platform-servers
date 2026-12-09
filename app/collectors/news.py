"""Top AI news: lab/press RSS feeds, Anthropic's news page, Hacker News, Reddit."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any
from urllib.parse import urljoin

from bs4 import BeautifulSoup, Tag

from app.collectors.base import Category, CollectedItem, Collector, CollectorContext, SourceMap
from app.collectors.http import HttpClient
from app.collectors.sources import SUMMARY_CHARS, Feed, fetch_feed, hn_hit_to_item, search_hn
from app.collectors.utils import html_to_text, is_ai_related, parse_datetime, parse_human_date
from app.collectors.utils import truncate as _truncate

DEFAULT_NEWS_FEEDS: tuple[Feed, ...] = (
    Feed("Hugging Face Blog", "https://huggingface.co/blog/feed.xml"),
    Feed("OpenAI", "https://openai.com/news/rss.xml"),
    Feed("Google AI", "https://blog.google/technology/ai/rss/"),
    Feed("Google Research", "https://research.google/blog/rss/"),
    Feed("Google DeepMind", "https://deepmind.google/blog/rss.xml"),
    Feed("Meta AI", "https://engineering.fb.com/category/ai-research/feed/"),
    Feed(
        "MIT Technology Review",
        "https://www.technologyreview.com/topic/artificial-intelligence/feed",
    ),
    Feed("The Verge", "https://www.theverge.com/rss/ai-artificial-intelligence/index.xml"),
    # VentureBeat is not listed: its feed answers HTTP 429 to automated clients.
)

ANTHROPIC_NEWS_URL = "https://www.anthropic.com/news"
REDDIT_TOKEN_URL = "https://www.reddit.com/api/v1/access_token"
REDDIT_TOP_URL = "https://oauth.reddit.com/r/{subreddit}/top"


class NewsCollector(Collector):
    """Collects AI news from official blogs, tech press, Hacker News and Reddit."""

    name = "news"
    category = Category.NEWS
    max_per_source = 8
    balance_sources = True

    def __init__(
        self,
        feeds: Sequence[Feed] = DEFAULT_NEWS_FEEDS,
        *,
        hn_min_points: int = 50,
        subreddits: Sequence[str] = ("MachineLearning",),
        include_anthropic: bool = True,
    ) -> None:
        self.feeds = tuple(feeds)
        self.hn_min_points = hn_min_points
        self.subreddits = tuple(subreddits)
        self.include_anthropic = include_anthropic

    def sources(self, ctx: CollectorContext) -> SourceMap:
        sources: dict[str, Any] = {
            f"rss:{feed.name}": fetch_feed(ctx.http, feed, self.category) for feed in self.feeds
        }
        if self.include_anthropic:
            sources["html:Anthropic"] = fetch_anthropic_news(ctx.http)
        sources["hackernews"] = self._hacker_news(ctx)
        settings = ctx.settings
        if settings.reddit_client_id and settings.reddit_client_secret:
            for sub in self.subreddits:
                sources[f"reddit:{sub}"] = fetch_reddit_top(
                    ctx.http,
                    sub,
                    client_id=settings.reddit_client_id,
                    client_secret=settings.reddit_client_secret.get_secret_value(),
                    user_agent=settings.http_user_agent,
                )
        return sources

    async def _hacker_news(self, ctx: CollectorContext) -> list[CollectedItem]:
        hits = await search_hn(ctx.http, ctx.window, tags="story", min_points=self.hn_min_points)
        items: list[CollectedItem] = []
        for hit in hits:
            title = hit.get("title") or ""
            # Show HN launches belong to the Startups section.
            if title.startswith(("Show HN", "Launch HN")) or not is_ai_related(title):
                continue
            item = hn_hit_to_item(hit, self.category, "Hacker News")
            if item:
                items.append(item)
        return items


# --------------------------------------------------------------------------- #
# Anthropic (no RSS feed: parse the public news listing)
# --------------------------------------------------------------------------- #


async def fetch_anthropic_news(http: HttpClient, limit: int = 15) -> list[CollectedItem]:
    """Parse article cards (title link + ``<time>``) from Anthropic's news page."""
    html = await http.get_text(ANTHROPIC_NEWS_URL)
    items = parse_anthropic_news(html, limit=limit)
    if not items:
        raise ValueError("No articles found on the Anthropic news page (layout changed?)")
    return items


def parse_anthropic_news(html: str, *, limit: int = 15) -> list[CollectedItem]:
    """Extract dated articles from the news listing HTML.

    The page uses hashed CSS class names, so we rely on structure instead: an
    ``<a href="/news/...">`` wrapping a heading, and the closest ancestor
    "card" that contains a single article link plus a ``<time>`` element.
    """
    soup = BeautifulSoup(html, "html.parser")
    seen: set[str] = set()
    items: list[CollectedItem] = []
    for link in soup.select('a[href^="/news/"]'):
        heading = link.find(["h1", "h2", "h3", "h4"])
        href = str(link.get("href", ""))
        if not isinstance(heading, Tag) or href in seen:
            continue
        card = _enclosing_card(link, href)
        if card is None:
            continue
        time_tag = card.find("time")
        published = (
            parse_datetime(time_tag.get("datetime")) or parse_human_date(time_tag.get_text())
            if isinstance(time_tag, Tag)
            else None
        )
        if published is None:
            continue
        paragraph = card.find("p")
        seen.add(href)
        items.append(
            CollectedItem(
                category=Category.NEWS,
                source="Anthropic",
                title=heading.get_text(" ", strip=True),
                url=urljoin(ANTHROPIC_NEWS_URL, href),
                summary=_truncate(html_to_text(paragraph.get_text(" ")), SUMMARY_CHARS)
                if isinstance(paragraph, Tag)
                else "",
                published_at=published,
            )
        )
        if len(items) >= limit:
            break
    return items


def _enclosing_card(link: Tag, href: str, max_depth: int = 8) -> Tag | None:
    node: Tag | None = link
    for _ in range(max_depth):
        node = node.parent if node is not None else None
        if node is None:
            return None
        article_links = {
            str(a.get("href"))
            for a in node.select('a[href^="/news/"]')
            if a.find(["h1", "h2", "h3", "h4"])
        }
        if len(article_links) > 1 or (article_links and href not in article_links):
            return None
        if node.find("time"):
            return node
    return None


# --------------------------------------------------------------------------- #
# Reddit (official OAuth API, app-only; skipped without credentials)
# --------------------------------------------------------------------------- #


async def fetch_reddit_top(
    http: HttpClient,
    subreddit: str,
    *,
    client_id: str,
    client_secret: str,
    user_agent: str,
    limit: int = 25,
) -> list[CollectedItem]:
    """Top posts of the week from ``r/<subreddit>`` via Reddit's OAuth API."""
    token_response = await http.request(
        "POST",
        REDDIT_TOKEN_URL,
        data={"grant_type": "client_credentials"},
        auth=(client_id, client_secret),
        headers={"User-Agent": user_agent},
    )
    token = token_response.json()["access_token"]
    data = await http.get_json(
        REDDIT_TOP_URL.format(subreddit=subreddit),
        params={"t": "week", "limit": limit},
        headers={"Authorization": f"Bearer {token}", "User-Agent": user_agent},
        use_cache=False,
    )
    items: list[CollectedItem] = []
    for child in data.get("data", {}).get("children", []):
        post = child.get("data", {})
        if post.get("stickied") or not post.get("title"):
            continue
        permalink = f"https://www.reddit.com{post.get('permalink', '')}"
        link = post.get("url_overridden_by_dest") or permalink
        items.append(
            CollectedItem(
                category=Category.NEWS,
                source=f"r/{subreddit}",
                title=post["title"],
                url=link if link.startswith("http") else permalink,
                summary=_truncate(html_to_text(post.get("selftext")), SUMMARY_CHARS),
                published_at=parse_datetime(post.get("created_utc")),
                authors=[post["author"]] if post.get("author") else [],
                metrics={
                    "upvotes": float(post.get("score") or 0),
                    "comments": float(post.get("num_comments") or 0),
                },
                extra={"discussion_url": permalink},
            )
        )
    return items
