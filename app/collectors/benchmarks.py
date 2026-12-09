"""Benchmarks & leaderboards: what moved this week, and new benchmark papers.

* :class:`LeaderboardSource` implementations fetch a ranked list. Each run's
  list is returned as a *snapshot* (persisted by the caller) and diffed against
  last week's snapshot to report new entrants and big rank moves.
* New benchmark / state-of-the-art papers are picked out of HF Daily Papers.

Shipped leaderboard: Hugging Face trending models. LMArena (blocks automated
clients), the Open LLM Leaderboard (archived) and Papers with Code (shut down;
redirects to HF papers) are not usable as live sources. Add another board by
subclassing :class:`LeaderboardSource`.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any

from app.collectors.base import (
    Category,
    CollectedItem,
    Collector,
    CollectorContext,
    CollectorResult,
    SourceMap,
)
from app.collectors.http import HttpClient
from app.collectors.sources import fetch_hf_daily_papers, hf_paper_to_item

_BENCHMARK_PAPER = re.compile(
    r"\b(benchmark(?:s|ing)?|leaderboards?|state[- ]of[- ]the[- ]art|sota|eval(?:uation)? suite|"
    r"arena)\b",
    re.IGNORECASE,
)


# --------------------------------------------------------------------------- #
# Leaderboards
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class LeaderboardEntry:
    """One ranked row of a leaderboard (stored verbatim in snapshots)."""

    key: str
    name: str
    rank: int
    url: str
    score: float | None = None
    details: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LeaderboardEntry:
        """Rebuild an entry from a stored snapshot row."""
        return cls(
            key=str(data["key"]),
            name=str(data.get("name", data["key"])),
            rank=int(data["rank"]),
            url=str(data.get("url", "")),
            score=data.get("score"),
            details=dict(data.get("details") or {}),
        )


class LeaderboardSource(ABC):
    """A ranked list we can snapshot weekly."""

    key: str
    display_name: str
    page_url: str
    score_label: str = "score"

    @abstractmethod
    async def fetch(self, http: HttpClient) -> list[LeaderboardEntry]:
        """Return the current leaderboard, rank 1 first."""

    def describe(self, entry: LeaderboardEntry) -> str:
        """Factual one-liner about an entry (numbers only from the source)."""
        return f"{self.score_label.capitalize()}: {entry.score:g}." if entry.score else ""


class HFTrendingModels(LeaderboardSource):
    """Hugging Face's trending-models ranking (by ``trendingScore``)."""

    key = "hf_trending_models"
    display_name = "Hugging Face Trending Models"
    page_url = "https://huggingface.co/models?sort=trending"
    api_url = "https://huggingface.co/api/models"
    score_label = "trending score"

    def __init__(self, limit: int = 50) -> None:
        self.limit = limit

    async def fetch(self, http: HttpClient) -> list[LeaderboardEntry]:
        data = await http.get_json(
            self.api_url,
            params={"sort": "trendingScore", "direction": "-1", "limit": self.limit},
        )
        entries: list[LeaderboardEntry] = []
        for model in data:
            model_id = model.get("id") or model.get("modelId")
            if not model_id:
                continue
            entries.append(
                LeaderboardEntry(
                    key=model_id,
                    name=model_id,
                    rank=len(entries) + 1,
                    url=f"https://huggingface.co/{model_id}",
                    score=float(model.get("trendingScore") or 0),
                    details={
                        "likes": model.get("likes"),
                        "downloads": model.get("downloads"),
                        "pipeline_tag": model.get("pipeline_tag"),
                        "created_at": model.get("createdAt"),
                    },
                )
            )
        if not entries:
            raise ValueError("Hugging Face returned an empty trending list")
        return entries

    def describe(self, entry: LeaderboardEntry) -> str:
        d = entry.details
        parts = [f"Trending score {entry.score:,.0f}" if entry.score else None]
        if d.get("likes") is not None:
            parts.append(f"{int(d['likes']):,} likes")
        if d.get("downloads") is not None:
            parts.append(f"{int(d['downloads']):,} downloads")
        if d.get("pipeline_tag"):
            parts.append(f"task: {d['pipeline_tag']}")
        return "; ".join(p for p in parts if p) + "."


class MoveKind(StrEnum):
    """How an entry changed versus the previous snapshot."""

    NEW = "new"
    UP = "up"
    DOWN = "down"
    BASELINE = "baseline"  # first snapshot ever: no deltas to report


@dataclass(frozen=True, slots=True)
class Movement:
    """A notable change on a leaderboard."""

    entry: LeaderboardEntry
    kind: MoveKind
    previous_rank: int | None = None

    @property
    def rank_change(self) -> int:
        """Positive when the entry climbed."""
        return 0 if self.previous_rank is None else self.previous_rank - self.entry.rank


def diff_leaderboard(
    current: Sequence[LeaderboardEntry],
    previous: Sequence[LeaderboardEntry] | None,
    *,
    top_n: int = 20,
    min_move: int = 3,
    baseline_n: int = 5,
) -> list[Movement]:
    """Compare two snapshots and return notable movements, most notable first.

    * ``NEW``: in today's top ``top_n`` but absent from the previous snapshot.
    * ``UP``: climbed at least ``min_move`` places into the top ``top_n``.
    * ``DOWN``: was top 10 and fell at least ``min_move`` places.
    * With no previous snapshot, the top ``baseline_n`` are reported as ``BASELINE``.
    """
    ranked = sorted(current, key=lambda e: e.rank)
    if not previous:
        return [Movement(e, MoveKind.BASELINE) for e in ranked[:baseline_n]]

    prev_rank = {e.key: e.rank for e in previous}
    current_rank = {e.key: e.rank for e in ranked}
    moves: list[Movement] = []
    for entry in ranked[:top_n]:
        before = prev_rank.get(entry.key)
        if before is None:
            moves.append(Movement(entry, MoveKind.NEW))
        elif before - entry.rank >= min_move:
            moves.append(Movement(entry, MoveKind.UP, before))
    for old in sorted(previous, key=lambda e: e.rank)[:10]:
        now = current_rank.get(old.key)
        if now is not None and now - old.rank >= min_move:
            entry = next(e for e in ranked if e.key == old.key)
            moves.append(Movement(entry, MoveKind.DOWN, old.rank))

    def priority(m: Movement) -> tuple[int, int]:
        order = {MoveKind.NEW: 2, MoveKind.UP: 1, MoveKind.DOWN: 0, MoveKind.BASELINE: 0}
        return order[m.kind], -m.entry.rank if m.kind is MoveKind.NEW else abs(m.rank_change)

    return sorted(moves, key=priority, reverse=True)


def movement_to_item(move: Movement, board: LeaderboardSource, top_n: int) -> CollectedItem:
    """Render a movement as an item. Titles are template-generated, never LLM-written."""
    e, prev = move.entry, move.previous_rank
    title = {
        MoveKind.NEW: f"{e.name} enters the {board.display_name} at #{e.rank}",
        MoveKind.UP: f"{e.name} climbs from #{prev} to #{e.rank} on {board.display_name}",
        MoveKind.DOWN: f"{e.name} slips from #{prev} to #{e.rank} on {board.display_name}",
        MoveKind.BASELINE: f"{e.name} is #{e.rank} on {board.display_name}",
    }[move.kind]
    weight = {
        MoveKind.NEW: float(top_n - e.rank + 1) + 5,
        MoveKind.UP: float(move.rank_change),
        MoveKind.DOWN: float(abs(move.rank_change)) / 2,
        MoveKind.BASELINE: float(top_n - e.rank + 1),
    }[move.kind]
    metrics = {"rank": float(e.rank), "rank_score": weight}
    if prev is not None:
        metrics["previous_rank"] = float(prev)
        metrics["rank_change"] = float(move.rank_change)
    if e.score is not None:
        metrics["score"] = e.score
    return CollectedItem(
        category=Category.BENCHMARKS,
        source=board.display_name,
        title=title,
        url=e.url,
        summary=board.describe(e),
        metrics=metrics,
        extra={
            "leaderboard": board.display_name,
            "leaderboard_url": board.page_url,
            "movement": str(move.kind),
            "entry": e.name,
        },
    )


# --------------------------------------------------------------------------- #
# Collector
# --------------------------------------------------------------------------- #


class BenchmarksCollector(Collector):
    """Leaderboard movements + newly published benchmark papers."""

    name = "benchmarks"
    category = Category.BENCHMARKS

    def __init__(
        self,
        leaderboards: Sequence[LeaderboardSource] | None = None,
        *,
        top_n: int = 20,
        min_move: int = 3,
        min_paper_upvotes: int = 5,
    ) -> None:
        self.leaderboards = (
            tuple(leaderboards) if leaderboards is not None else (HFTrendingModels(),)
        )
        self.top_n = top_n
        self.min_move = min_move
        self.min_paper_upvotes = min_paper_upvotes

    def sources(self, ctx: CollectorContext) -> SourceMap:  # pragma: no cover - collect() overrides
        return {}

    async def collect(self, ctx: CollectorContext) -> CollectorResult:
        result = CollectorResult(collector=self.name, category=self.category)
        sources: dict[str, Any] = {
            f"leaderboard:{board.key}": self._leaderboard(board, ctx, result)
            for board in self.leaderboards
        }
        sources["benchmark-papers"] = self._benchmark_papers(ctx)
        await self.run_sources(sources, result)
        return result

    def sort_key(self, item: CollectedItem) -> tuple[float, float]:
        return item.metrics.get("rank_score", 0.0), item.metrics.get("upvotes", 0.0)

    async def _leaderboard(
        self, board: LeaderboardSource, ctx: CollectorContext, result: CollectorResult
    ) -> list[CollectedItem]:
        current = await board.fetch(ctx.http)
        result.snapshots[board.key] = [asdict(e) for e in current]
        stored = ctx.previous_snapshots.get(board.key)
        previous = [LeaderboardEntry.from_dict(row) for row in stored] if stored else None
        moves = diff_leaderboard(current, previous, top_n=self.top_n, min_move=self.min_move)
        return [movement_to_item(m, board, self.top_n) for m in moves]

    async def _benchmark_papers(self, ctx: CollectorContext) -> list[CollectedItem]:
        items: list[CollectedItem] = []
        for entry in await fetch_hf_daily_papers(ctx.http, ctx.window):
            item = hf_paper_to_item(entry, self.category, "Benchmark papers (HF Daily Papers)")
            if item is None or item.metrics.get("upvotes", 0) < self.min_paper_upvotes:
                continue
            keywords = " ".join(item.extra.get("keywords", []))
            if _BENCHMARK_PAPER.search(item.title) or _BENCHMARK_PAPER.search(keywords):
                item.metrics["rank_score"] = item.metrics.get("upvotes", 0.0) / 10
                items.append(item)
        return items
