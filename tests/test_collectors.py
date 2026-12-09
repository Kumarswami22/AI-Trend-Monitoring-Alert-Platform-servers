"""Collector tests with all HTTP mocked (respx). No network access."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import httpx
import pytest
import respx
from pydantic import SecretStr

from app.collectors.base import (
    Category,
    CollectedItem,
    Collector,
    CollectorContext,
    SourceMap,
    balanced_take,
    merge_duplicates,
    run_collectors,
)
from app.collectors.benchmarks import (
    BenchmarksCollector,
    HFTrendingModels,
    LeaderboardEntry,
    MoveKind,
    diff_leaderboard,
)
from app.collectors.github import GitHubCollector, parse_trending
from app.collectors.news import NewsCollector, parse_anthropic_news
from app.collectors.papers import PapersCollector
from app.collectors.sources import Feed, window_dates
from app.collectors.startups import StartupsCollector
from app.config import Settings
from tests.conftest import IN_WINDOW, TEST_WINDOW

# --------------------------------------------------------------------------- #
# Fixtures (payloads)
# --------------------------------------------------------------------------- #

RSS = """<?xml version="1.0"?>
<rss version="2.0"><channel><title>Lab</title>
<item><title>Introducing Model X</title>
  <link>https://lab.example/blog/model-x?utm_source=rss</link>
  <description>&lt;p&gt;We release &lt;b&gt;Model X&lt;/b&gt;.&lt;/p&gt;</description>
  <pubDate>Fri, 11 Dec 2026 10:00:00 GMT</pubDate><author>lab@example.com</author></item>
<item><title>Last month's update</title><link>https://lab.example/blog/old</link>
  <description>old</description><pubDate>Mon, 02 Nov 2026 10:00:00 GMT</pubDate></item>
</channel></rss>"""

ANTHROPIC_HTML = """<html><body><div class="grid">
  <div class="card">
    <div><a href="/news/claude-x"><span><h3>Introducing Claude X</h3></span></a></div>
    <div><a tabindex="-1" href="/news/claude-x"><p>Our newest model.</p></a></div>
    <div><a href="/news/announcements">Announcements</a></div>
    <div><time>Dec 10, 2026</time></div>
  </div>
  <div class="card">
    <a href="/news/old-thing"><h3>An older post</h3></a><p>Older.</p><time>Oct 1, 2026</time>
  </div>
  <div class="card"><a href="/news/undated"><h3>No date here</h3></a></div>
</div></body></html>"""


def hn_hit(object_id: str, title: str, url: str | None, points: int = 200) -> dict[str, Any]:
    return {
        "objectID": object_id,
        "title": title,
        "url": url,
        "points": points,
        "num_comments": 42,
        "author": "pg",
        "created_at_i": int(IN_WINDOW.timestamp()),
    }


def hf_paper(
    paper_id: str, title: str, upvotes: int, keywords: list[str] | None = None
) -> dict[str, Any]:
    return {
        "paper": {
            "id": paper_id,
            "title": title,
            "summary": "We propose a thing.",
            "upvotes": upvotes,
            "authors": [{"name": "Ada Lovelace"}, {"name": "Alan Turing", "hidden": False}],
            "ai_keywords": keywords or [],
            "githubStars": 10,
        },
        "publishedAt": IN_WINDOW.isoformat(),
        "numComments": 2,
    }


ARXIV_ATOM = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <id>http://arxiv.org/abs/2612.00001v2</id>
    <published>2026-12-11T12:00:00Z</published>
    <title>A Fresh
      Paper</title>
    <summary>Abstract text.</summary>
    <author><name>Grace Hopper</name></author>
    <arxiv:primary_category term="cs.LG"/>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/2612.05429v1</id>
    <published>2026-12-10T12:00:00Z</published>
    <title>Popular Paper</title>
    <summary>Longer abstract from arXiv for the popular paper.</summary>
    <author><name>Ada Lovelace</name></author>
  </entry>
</feed>"""

TRENDING_HTML = """<html><body>
<article class="Box-row">
  <h2><a href="/acme/agent-kit">acme / agent-kit</a></h2>
  <p>Build LLM agents in minutes</p>
  <span itemprop="programmingLanguage">Python</span>
  <a href="/acme/agent-kit/stargazers">12,345</a><a href="/acme/agent-kit/forks">1,001</a>
  <span class="d-inline-block float-sm-right">2,345 stars this week</span>
</article>
<article class="Box-row">
  <h2><a href="/someone/css-tricks">someone / css-tricks</a></h2>
  <p>A collection of CSS tips</p>
  <a href="/someone/css-tricks/stargazers">999</a>
  <span class="d-inline-block float-sm-right">500 stars this week</span>
</article>
</body></html>"""


def repo(full_name: str, stars: int, **extra: Any) -> dict[str, Any]:
    return {
        "full_name": full_name,
        "html_url": f"https://github.com/{full_name}",
        "description": "An LLM thing",
        "stargazers_count": stars,
        "forks_count": 3,
        "language": "Python",
        "topics": ["llm"],
        "created_at": IN_WINDOW.isoformat(),
        "owner": {"login": full_name.split("/")[0]},
        **extra,
    }


# --------------------------------------------------------------------------- #
# Base class: isolation, window filtering, merging, balancing
# --------------------------------------------------------------------------- #


def item(title: str, url: str, source: str = "S", **kwargs: Any) -> CollectedItem:
    return CollectedItem(category=Category.NEWS, source=source, title=title, url=url, **kwargs)


class FakeCollector(Collector):
    name = "fake"
    category = Category.NEWS

    def __init__(self, sources: dict[str, Any]) -> None:
        self._sources = sources

    def sources(self, ctx: CollectorContext) -> SourceMap:
        return {name: factory() for name, factory in self._sources.items()}


class CrashingCollector(Collector):
    name = "crashing"
    category = Category.PAPERS

    def sources(self, ctx: CollectorContext) -> SourceMap:
        raise RuntimeError("bug in collector")


async def _ok() -> list[CollectedItem]:
    return [item("Good", "https://a.example/1", published_at=IN_WINDOW)]


async def _boom() -> list[CollectedItem]:
    raise ConnectionError("feed down")


class TestBaseCollector:
    async def test_one_failing_source_keeps_the_others(self, ctx: CollectorContext) -> None:
        result = await FakeCollector({"good": _ok, "bad": _boom}).run(ctx)
        assert [i.title for i in result.items] == ["Good"]
        assert result.sources_ok == ["good"]
        assert result.errors == ["bad: ConnectionError: feed down"]
        assert result.ok

    async def test_crashing_collector_never_raises(self, ctx: CollectorContext) -> None:
        result = await CrashingCollector().run(ctx)
        assert result.items == []
        assert not result.ok
        assert "RuntimeError: bug in collector" in result.errors[0]

    async def test_run_collectors_isolates_collectors(self, ctx: CollectorContext) -> None:
        results = await run_collectors([CrashingCollector(), FakeCollector({"g": _ok})], ctx)
        assert [len(r.items) for r in results] == [0, 1]

    async def test_out_of_window_items_dropped_undated_kept(self, ctx: CollectorContext) -> None:
        async def mixed() -> list[CollectedItem]:
            return [
                item("in", "https://a.example/in", published_at=IN_WINDOW),
                item("old", "https://a.example/old", published_at=TEST_WINDOW.start - timedelta(1)),
                item("future", "https://a.example/f", published_at=TEST_WINDOW.end),
                item("undated", "https://a.example/u"),
            ]

        result = await FakeCollector({"m": mixed}).run(ctx)
        assert sorted(i.title for i in result.items) == ["in", "undated"]

    def test_merge_duplicates_combines_metrics_and_sources(self) -> None:
        a = item("T", "https://x.example/p?utm_source=a", source="RSS")
        b = item(
            "T",
            "https://www.x.example/p/",
            source="HN",
            summary="longer summary",
            metrics={"points": 120.0},
            published_at=IN_WINDOW,
        )
        [merged] = merge_duplicates([a, b])
        assert merged.metrics == {"points": 120.0}
        assert merged.summary == "longer summary"
        assert merged.published_at == IN_WINDOW
        assert merged.extra["sources"] == ["HN", "RSS"]

    def test_item_rejects_relative_urls(self) -> None:
        with pytest.raises(ValueError, match="absolute"):
            item("T", "/news/x")

    def test_balanced_take_round_robin(self) -> None:
        ranked = [item(f"hn{n}", f"https://h.example/{n}", source="HN") for n in range(5)]
        ranked += [item(f"rss{n}", f"https://r.example/{n}", source="RSS") for n in range(2)]
        picked = balanced_take(ranked, limit=4, round_robin=True)
        assert [i.title for i in picked] == ["hn0", "rss0", "hn1", "rss1"]

    def test_balanced_take_per_source_cap(self) -> None:
        ranked = [item(f"hn{n}", f"https://h.example/{n}", source="HN") for n in range(5)]
        ranked.append(item("rss0", "https://r.example/0", source="RSS"))
        picked = balanced_take(ranked, limit=10, per_source=2)
        assert [i.title for i in picked] == ["hn0", "hn1", "rss0"]


# --------------------------------------------------------------------------- #
# News
# --------------------------------------------------------------------------- #


class TestNewsCollector:
    def test_parse_anthropic_cards(self) -> None:
        items = parse_anthropic_news(ANTHROPIC_HTML)
        assert [(i.title, i.published_at.day if i.published_at else None) for i in items] == [
            ("Introducing Claude X", 10),
            ("An older post", 1),
        ]
        assert items[0].url == "https://www.anthropic.com/news/claude-x"
        assert items[0].summary == "Our newest model."

    @respx.mock
    async def test_collects_rss_anthropic_and_hn(self, ctx: CollectorContext) -> None:
        respx.get("https://lab.example/feed").mock(return_value=httpx.Response(200, text=RSS))
        respx.get("https://www.anthropic.com/news").mock(
            return_value=httpx.Response(200, text=ANTHROPIC_HTML)
        )
        hn = respx.get("https://hn.algolia.com/api/v1/search").mock(
            return_value=httpx.Response(
                200,
                json={
                    "hits": [
                        hn_hit("1", "OpenAI ships a new LLM", "https://openai.example/llm"),
                        hn_hit("2", "Why I love woodworking", "https://wood.example"),
                        hn_hit("3", "Show HN: My AI startup", "https://startup.example"),
                        # Same article as the RSS item -> merged, keeps HN points.
                        hn_hit("4", "Introducing Model X (AI)", "https://lab.example/blog/model-x"),
                        hn_hit("5", "Ask HN: Best LLM for code?", None),
                    ]
                },
            )
        )
        collector = NewsCollector(feeds=[Feed("Lab", "https://lab.example/feed")])
        result = await collector.run(ctx)

        assert result.errors == []
        titles = {i.title for i in result.items}
        assert titles == {
            "Introducing Model X",
            "Introducing Claude X",
            "OpenAI ships a new LLM",
            "Ask HN: Best LLM for code?",
        }
        model_x = next(i for i in result.items if i.title == "Introducing Model X")
        assert model_x.url == "https://lab.example/blog/model-x"
        assert model_x.summary == "We release Model X ."
        assert model_x.metrics["points"] == 200
        assert model_x.extra["sources"] == ["Hacker News", "Lab"]
        ask = next(i for i in result.items if i.title.startswith("Ask HN"))
        assert ask.url == "https://news.ycombinator.com/item?id=5"

        params = hn.calls.last.request.url.params
        assert params["tags"] == "story"
        assert f"created_at_i>={int(TEST_WINDOW.start.timestamp())}" in params["numericFilters"]

    @respx.mock
    async def test_failing_feed_is_reported_not_raised(self, ctx: CollectorContext) -> None:
        respx.get("https://lab.example/feed").mock(return_value=httpx.Response(403))
        respx.get("https://hn.algolia.com/api/v1/search").mock(
            return_value=httpx.Response(
                200, json={"hits": [hn_hit("1", "AI news", "https://n.ex")]}
            )
        )
        collector = NewsCollector(
            feeds=[Feed("Lab", "https://lab.example/feed")], include_anthropic=False
        )
        result = await collector.run(ctx)
        assert len(result.items) == 1
        assert len(result.errors) == 1
        assert result.errors[0].startswith("rss:Lab: HttpError: HTTP 403")

    @respx.mock
    async def test_reddit_only_with_credentials(self, ctx: CollectorContext) -> None:
        respx.get("https://hn.algolia.com/api/v1/search").mock(
            return_value=httpx.Response(200, json={"hits": []})
        )
        collector = NewsCollector(feeds=[], include_anthropic=False)
        sources = collector.sources(ctx)
        for coro in sources.values():
            coro.close()  # inspected only, never awaited
        assert "reddit:MachineLearning" not in sources

        token = respx.post("https://www.reddit.com/api/v1/access_token").mock(
            return_value=httpx.Response(200, json={"access_token": "tok"})
        )
        respx.get("https://oauth.reddit.com/r/MachineLearning/top").mock(
            return_value=httpx.Response(
                200,
                json={
                    "data": {
                        "children": [
                            {
                                "data": {
                                    "title": "[R] New transformer variant",
                                    "permalink": "/r/ML/x",
                                    "url_overridden_by_dest": "https://arxiv.org/abs/2612.00009",
                                    "score": 900,
                                    "num_comments": 50,
                                    "created_utc": IN_WINDOW.timestamp(),
                                    "author": "u1",
                                }
                            },
                            {
                                "data": {
                                    "title": "Weekly thread",
                                    "stickied": True,
                                    "permalink": "/r/ML/y",
                                }
                            },
                        ]
                    }
                },
            )
        )
        ctx.settings = Settings(reddit_client_id="id", reddit_client_secret=SecretStr("secret"))
        result = await collector.run(ctx)
        assert token.calls.last.request.headers["Authorization"].startswith("Basic ")
        assert [i.source for i in result.items] == ["r/MachineLearning"]
        assert result.items[0].url == "https://arxiv.org/abs/2612.00009"
        assert result.items[0].metrics["upvotes"] == 900


# --------------------------------------------------------------------------- #
# GitHub
# --------------------------------------------------------------------------- #


class TestGitHubCollector:
    def test_parse_trending_filters_non_ai(self) -> None:
        [repo_item] = parse_trending(TRENDING_HTML)
        assert repo_item.title == "acme/agent-kit"
        assert repo_item.url == "https://github.com/acme/agent-kit"
        assert repo_item.metrics == {"stars": 12345, "stars_gained": 2345, "forks": 1001}
        assert repo_item.extra["language"] == "Python"

    @respx.mock
    async def test_search_and_trending_merge(self, ctx: CollectorContext) -> None:
        search = respx.get("https://api.github.com/search/repositories").mock(
            return_value=httpx.Response(
                200,
                json={
                    "items": [
                        repo("new/llm-tool", 800),
                        repo("acme/agent-kit", 12345),  # also trending -> merged
                        repo("old/fork", 999, fork=True),
                    ]
                },
            )
        )
        respx.get("https://github.com/trending").mock(
            return_value=httpx.Response(200, text=TRENDING_HTML)
        )
        ctx.settings = Settings(github_token=SecretStr("ghp_test"))
        result = await GitHubCollector(topics=["llm"]).run(ctx)

        assert result.errors == []
        assert [i.title for i in result.items] == ["acme/agent-kit", "new/llm-tool"]
        agent_kit = result.items[0]
        assert agent_kit.metrics["stars_gained"] == 12345  # max of both sources
        assert sorted(agent_kit.extra["sources"]) == ["GitHub Search", "GitHub Trending"]

        request = search.calls.last.request
        assert request.headers["Authorization"] == "Bearer ghp_test"
        assert request.url.params["q"] == "topic:llm created:>=2026-12-06 stars:>=25"

    @respx.mock
    async def test_trending_is_fallback_when_search_rate_limited(
        self, ctx: CollectorContext
    ) -> None:
        respx.get("https://api.github.com/search/repositories").mock(
            return_value=httpx.Response(403, json={"message": "rate limit"})
        )
        respx.get("https://github.com/trending").mock(
            return_value=httpx.Response(200, text=TRENDING_HTML)
        )
        result = await GitHubCollector(topics=["llm"]).run(ctx)
        assert [i.title for i in result.items] == ["acme/agent-kit"]
        assert result.sources_ok == ["github-trending"]
        assert "github-search" in result.errors[0]


# --------------------------------------------------------------------------- #
# Papers
# --------------------------------------------------------------------------- #


class TestPapersCollector:
    def test_window_dates(self) -> None:
        dates = window_dates(TEST_WINDOW)
        assert len(dates) == 8  # Sunday 6th through Sunday 13th
        assert dates[0].day == 13

    @respx.mock
    async def test_hf_ranked_by_upvotes_and_merged_with_arxiv(self, ctx: CollectorContext) -> None:
        def daily(request: httpx.Request) -> httpx.Response:
            if request.url.params["date"] == "2026-12-13":
                return httpx.Response(200, json=[])  # today's list not out yet
            return httpx.Response(
                200,
                json=[
                    hf_paper("2612.05429", "Popular Paper", 193),
                    hf_paper("2612.07777", "Niche Paper", 4),
                ],
            )

        respx.get("https://huggingface.co/api/daily_papers").mock(side_effect=daily)
        arxiv = respx.get("http://export.arxiv.org/api/query").mock(
            return_value=httpx.Response(200, text=ARXIV_ATOM)
        )
        result = await PapersCollector().run(ctx)

        assert result.errors == []
        assert [i.title for i in result.items] == ["Popular Paper", "Niche Paper", "A Fresh Paper"]
        popular = result.items[0]
        assert popular.url == "https://arxiv.org/abs/2612.05429"
        assert popular.metrics["upvotes"] == 193
        assert popular.authors == ["Ada Lovelace", "Alan Turing"]
        assert sorted(popular.extra["sources"]) == ["Hugging Face Daily Papers", "arXiv"]
        assert result.items[2].authors == ["Grace Hopper"]

        query = arxiv.calls.last.request.url.params["search_query"]
        assert "cat:cs.AI OR cat:cs.LG OR cat:cs.CL OR cat:cs.CV" in query
        assert "submittedDate:[202612060900 TO 202612130900]" in query

    @respx.mock
    async def test_arxiv_is_fallback_when_hf_down(self, ctx: CollectorContext) -> None:
        respx.get("https://huggingface.co/api/daily_papers").mock(return_value=httpx.Response(500))
        respx.get("http://export.arxiv.org/api/query").mock(
            return_value=httpx.Response(200, text=ARXIV_ATOM)
        )
        result = await PapersCollector().run(ctx)
        assert {i.source for i in result.items} == {"arXiv"}
        assert len(result.errors) == 1


# --------------------------------------------------------------------------- #
# Benchmarks
# --------------------------------------------------------------------------- #


def entries(*keys: str) -> list[LeaderboardEntry]:
    return [
        LeaderboardEntry(key=k, name=k, rank=n, url=f"https://huggingface.co/{k}", score=100.0 - n)
        for n, k in enumerate(keys, start=1)
    ]


class TestLeaderboardDiff:
    def test_first_snapshot_reports_baseline_top(self) -> None:
        moves = diff_leaderboard(entries("a", "b", "c"), None, baseline_n=2)
        assert [(m.entry.key, m.kind) for m in moves] == [
            ("a", MoveKind.BASELINE),
            ("b", MoveKind.BASELINE),
        ]

    def test_new_entries_climbers_and_fallers(self) -> None:
        previous = entries("a", "b", "c", "d", "e", "f")
        current = entries("new1", "e", "a", "b", "c", "d", "f")
        moves = diff_leaderboard(current, previous, top_n=5, min_move=3)
        summary = [(m.entry.key, m.kind, m.previous_rank, m.entry.rank) for m in moves]
        assert summary == [
            ("new1", MoveKind.NEW, None, 1),
            ("e", MoveKind.UP, 5, 2),
        ]
        assert moves[1].rank_change == 3

    def test_big_drop_from_top10_is_reported(self) -> None:
        previous = entries("a", "b", "c", "d", "e")
        current = entries("b", "c", "d", "e", "a")
        moves = diff_leaderboard(current, previous, top_n=5, min_move=4)
        assert [(m.entry.key, m.kind, m.rank_change) for m in moves] == [("a", MoveKind.DOWN, -4)]

    def test_small_moves_are_ignored(self) -> None:
        moves = diff_leaderboard(entries("b", "a", "c"), entries("a", "b", "c"), min_move=3)
        assert moves == []

    @respx.mock
    async def test_collector_diffs_against_previous_and_returns_snapshot(
        self, ctx: CollectorContext
    ) -> None:
        respx.get("https://huggingface.co/api/models").mock(
            return_value=httpx.Response(
                200,
                json=[
                    {"id": "org/new-model", "trendingScore": 900, "likes": 10, "downloads": 5},
                    {"id": "org/steady", "trendingScore": 500, "likes": 7},
                    {"id": "org/climber", "trendingScore": 400},
                ],
            )
        )
        respx.get("https://huggingface.co/api/daily_papers").mock(
            return_value=httpx.Response(
                200,
                json=[
                    hf_paper("2612.01111", "HardBench: A Benchmark for Agents", 40),
                    hf_paper("2612.02222", "Unrelated Method", 90),
                    hf_paper("2612.03333", "Tiny eval", 1, keywords=["benchmark"]),
                ],
            )
        )
        ctx.previous_snapshots = {
            "hf_trending_models": [
                {"key": "org/steady", "name": "org/steady", "rank": 1, "url": "u"},
                {"key": "x", "name": "x", "rank": 2, "url": "u"},
                {"key": "y", "name": "y", "rank": 3, "url": "u"},
                {"key": "z", "name": "z", "rank": 4, "url": "u"},
                {"key": "w", "name": "w", "rank": 5, "url": "u"},
                {"key": "org/climber", "name": "org/climber", "rank": 9, "url": "u"},
            ]
        }
        result = await BenchmarksCollector(min_move=3).run(ctx)

        assert result.errors == []
        titles = [i.title for i in result.items]
        assert titles == [
            "org/new-model enters the Hugging Face Trending Models at #1",
            "org/climber climbs from #9 to #3 on Hugging Face Trending Models",
            "HardBench: A Benchmark for Agents",
        ]
        new = result.items[0]
        assert new.url == "https://huggingface.co/org/new-model"
        assert new.summary == "Trending score 900; 10 likes; 5 downloads."
        assert result.items[1].metrics["rank_change"] == 6

        snapshot = result.snapshots["hf_trending_models"]
        assert [row["key"] for row in snapshot] == ["org/new-model", "org/steady", "org/climber"]
        assert LeaderboardEntry.from_dict(snapshot[0]).rank == 1

    @respx.mock
    async def test_leaderboard_failure_keeps_papers(self, ctx: CollectorContext) -> None:
        respx.get("https://huggingface.co/api/models").mock(return_value=httpx.Response(503))
        respx.get("https://huggingface.co/api/daily_papers").mock(
            return_value=httpx.Response(200, json=[hf_paper("2612.01111", "X Leaderboard", 40)])
        )
        result = await BenchmarksCollector(leaderboards=[HFTrendingModels()]).run(ctx)
        assert [i.title for i in result.items] == ["X Leaderboard"]
        assert result.snapshots == {}
        assert len(result.errors) == 1


# --------------------------------------------------------------------------- #
# Startups
# --------------------------------------------------------------------------- #

TECHCRUNCH_RSS = """<?xml version="1.0"?><rss version="2.0"><channel><title>TC</title>
<item><title>Concept raises $18M to teach AI agents how to be good coworkers</title>
  <link>https://techcrunch.example/concept</link><description>Series A led by X.</description>
  <pubDate>Thu, 10 Dec 2026 10:00:00 GMT</pubDate></item>
<item><title>The best AI features in the new phones, reviewed</title>
  <link>https://techcrunch.example/review</link><description>Review.</description>
  <pubDate>Thu, 10 Dec 2026 11:00:00 GMT</pubDate></item>
</channel></rss>"""

PRODUCT_HUNT_ATOM = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom"><title>PH</title>
<entry><title>Doan</title><link rel="alternate" href="https://www.producthunt.com/products/doan"/>
  <content type="html">&lt;p&gt;Design screens with your coding agent&lt;/p&gt;
  &lt;p&gt;&lt;a href="x"&gt;Discussion&lt;/a&gt; |
  &lt;a href="y"&gt;Link&lt;/a&gt;&lt;/p&gt;</content>
  <published>2026-12-09T12:00:00Z</published></entry>
<entry><title>Sock Club</title><link rel="alternate" href="https://www.producthunt.com/products/socks"/>
  <content type="html">Monthly socks</content><published>2026-12-09T12:00:00Z</published></entry>
</feed>"""


class TestStartupsCollector:
    @respx.mock
    async def test_extracts_funding_and_launches(self, ctx: CollectorContext) -> None:
        respx.get("https://techcrunch.example/feed").mock(
            return_value=httpx.Response(200, text=TECHCRUNCH_RSS)
        )
        respx.get("https://ph.example/feed").mock(
            return_value=httpx.Response(200, text=PRODUCT_HUNT_ATOM)
        )
        respx.get("https://hn.algolia.com/api/v1/search").mock(
            return_value=httpx.Response(
                200,
                json={
                    "hits": [
                        hn_hit(
                            "9",
                            "Show HN: Opsh – A terminal AI assistant",
                            "https://opsh.example",
                            80,
                        ),
                        hn_hit("10", "Show HN: A GPU PDF viewer", "https://pdf.example", 300),
                    ]
                },
            )
        )
        collector = StartupsCollector(
            feeds=[
                Feed("TechCrunch", "https://techcrunch.example/feed"),
                Feed("Product Hunt", "https://ph.example/feed", ai_filter=True),
            ]
        )
        result = await collector.run(ctx)

        assert result.errors == []
        by_title = {i.title: i for i in result.items}
        assert set(by_title) == {
            "Concept raises $18M to teach AI agents how to be good coworkers",
            "Doan",
            "Show HN: Opsh – A terminal AI assistant",
        }
        concept = by_title["Concept raises $18M to teach AI agents how to be good coworkers"]
        assert (
            concept.extra.items()
            >= {
                "company": "Concept",
                "funding": "$18M",
                "kind": "funding",
                "funding_round": "Series A",
            }.items()
        )
        assert result.items[0] is concept  # funding news ranks first

        doan = by_title["Doan"]
        assert doan.summary == "Design screens with your coding agent"
        assert (doan.extra["company"], doan.extra["kind"]) == ("Doan", "launch")
        assert by_title["Show HN: Opsh – A terminal AI assistant"].extra["company"] == "Opsh"
