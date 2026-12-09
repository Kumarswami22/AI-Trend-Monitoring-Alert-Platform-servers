"""The common ``Collector`` interface and the data it produces.

Failure isolation happens at two levels:

* **source** (one RSS feed, one API): :meth:`Collector.run_sources` runs every
  source concurrently and turns each exception into an entry in
  ``CollectorResult.errors`` while keeping the other sources' items;
* **collector**: :meth:`Collector.run` never raises. Even an unexpected bug
  yields an empty result with an error, so one source can't break the run.

Collectors do no database I/O. Inputs they need from the DB (previous
leaderboard snapshots) arrive through :class:`CollectorContext`, and data to
persist comes back in :attr:`CollectorResult.snapshots`.
"""

from __future__ import annotations

import asyncio
import time
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Coroutine, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Any, ClassVar

import structlog
from pydantic import BaseModel, Field, field_validator, model_validator

from app.collectors.http import HttpClient
from app.collectors.utils import clean_url, url_id
from app.config import Settings
from app.db.window import TimeWindow

log = structlog.get_logger(__name__)


class Category(StrEnum):
    """Newsletter sections."""

    NEWS = "news"
    GITHUB = "github"
    PAPERS = "papers"
    BENCHMARKS = "benchmarks"
    STARTUPS = "startups"


class CollectedItem(BaseModel):
    """One raw item gathered from a source.

    ``url`` is the only link that may ever appear in the newsletter for this
    item. The LLM never produces links; it only summarises ``title``/``summary``.
    """

    id: str = ""
    category: Category
    source: str
    title: str = Field(min_length=1)
    url: str
    summary: str = ""
    published_at: datetime | None = None
    authors: list[str] = Field(default_factory=list)
    metrics: dict[str, float] = Field(default_factory=dict)
    extra: dict[str, Any] = Field(default_factory=dict)

    @field_validator("url")
    @classmethod
    def _clean_url(cls, value: str) -> str:
        if not value.startswith(("http://", "https://")):
            raise ValueError(f"Item URL must be absolute http(s), got {value!r}")
        return clean_url(value)

    @field_validator("title", "summary")
    @classmethod
    def _squash_whitespace(cls, value: str) -> str:
        return " ".join(value.split())

    @model_validator(mode="after")
    def _derive_id(self) -> CollectedItem:
        if not self.id:
            self.id = url_id(self.url)
        return self

    def merge(self, other: CollectedItem) -> CollectedItem:
        """Combine two records of the same thing (same ``id``) from different sources.

        Numeric metrics keep the maximum, missing fields are filled from
        ``other``, and contributing sources are tracked in ``extra["sources"]``.
        """
        metrics = dict(self.metrics)
        for key, value in other.metrics.items():
            metrics[key] = max(value, metrics.get(key, value))
        extra = {**other.extra, **self.extra}
        sources = sorted(
            {*self.extra.get("sources", [self.source]), *other.extra.get("sources", [other.source])}
        )
        extra["sources"] = sources
        return self.model_copy(
            update={
                "summary": self.summary
                if len(self.summary) >= len(other.summary)
                else other.summary,
                "published_at": self.published_at or other.published_at,
                "authors": self.authors or other.authors,
                "metrics": metrics,
                "extra": extra,
            }
        )


@dataclass
class CollectorContext:
    """Everything a collector needs for one run."""

    window: TimeWindow
    http: HttpClient
    settings: Settings
    previous_snapshots: Mapping[str, list[dict[str, Any]]] = field(default_factory=dict)


@dataclass
class CollectorResult:
    """Outcome of one collector run (never an exception)."""

    collector: str
    category: Category
    items: list[CollectedItem] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    sources_ok: list[str] = field(default_factory=list)
    snapshots: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    duration_s: float = 0.0

    @property
    def ok(self) -> bool:
        """True if at least one source succeeded."""
        return bool(self.sources_ok)


#: ``{source name: coroutine}``. Coroutines (not bare awaitables) so unused ones can be closed.
SourceMap = Mapping[str, Coroutine[Any, Any, list[CollectedItem]]]


class Collector(ABC):
    """Base class for a section's collector.

    Subclasses set :attr:`name`/:attr:`category` and implement
    :meth:`sources`; or override :meth:`collect` for custom flows.
    """

    name: ClassVar[str]
    category: ClassVar[Category]
    #: Upper bound on items handed to ranking (the ranker picks the final few).
    max_items: int = 40
    #: If set, at most this many items per source survive the cap.
    max_per_source: int | None = None
    #: Fill the cap round-robin across sources, so sources without popularity
    #: metrics (e.g. RSS feeds) aren't crowded out by ones with them (HN points).
    balance_sources: bool = False

    @abstractmethod
    def sources(self, ctx: CollectorContext) -> SourceMap:
        """Return ``{source_name: coroutine}`` for this run."""

    async def collect(self, ctx: CollectorContext) -> CollectorResult:
        """Default flow: run all sources concurrently and merge their items."""
        result = CollectorResult(collector=self.name, category=self.category)
        await self.run_sources(self.sources(ctx), result)
        return result

    async def run(self, ctx: CollectorContext) -> CollectorResult:
        """Run the collector with full failure isolation, timing and post-processing."""
        started = time.perf_counter()
        try:
            result = await self.collect(ctx)
        except Exception as exc:  # isolation boundary: never propagate
            log.exception("collector_crashed", collector=self.name)
            result = CollectorResult(
                collector=self.name,
                category=self.category,
                errors=[f"{self.name}: unexpected {type(exc).__name__}: {exc}"],
            )
        result.items = self.postprocess(result.items, ctx)
        result.duration_s = round(time.perf_counter() - started, 2)
        log.info(
            "collector_finished",
            collector=self.name,
            items=len(result.items),
            sources_ok=len(result.sources_ok),
            errors=len(result.errors),
            duration_s=result.duration_s,
        )
        return result

    async def run_sources(self, sources: SourceMap, result: CollectorResult) -> None:
        """Await every source concurrently; record failures instead of raising."""
        names = list(sources)
        outcomes = await asyncio.gather(*sources.values(), return_exceptions=True)
        for name, outcome in zip(names, outcomes, strict=True):
            if isinstance(outcome, BaseException):
                if not isinstance(outcome, Exception):
                    raise outcome  # CancelledError / KeyboardInterrupt
                message = f"{name}: {type(outcome).__name__}: {outcome}"
                log.warning("source_failed", collector=self.name, source=name, error=str(outcome))
                result.errors.append(message)
            else:
                result.sources_ok.append(name)
                result.items.extend(outcome)

    def postprocess(
        self, items: Sequence[CollectedItem], ctx: CollectorContext
    ) -> list[CollectedItem]:
        """Drop out-of-window items, merge duplicates and keep the top ``max_items``."""
        in_window = [
            i for i in items if i.published_at is None or ctx.window.contains(i.published_at)
        ]
        merged = merge_duplicates(in_window)
        merged.sort(key=self.sort_key, reverse=True)
        if self.max_per_source is not None or self.balance_sources:
            merged = balanced_take(
                merged,
                limit=self.max_items,
                per_source=self.max_per_source,
                round_robin=self.balance_sources,
            )
            merged.sort(key=self.sort_key, reverse=True)
        return merged[: self.max_items]

    def sort_key(self, item: CollectedItem) -> tuple[float, float]:
        """Pre-ranking order: popularity first, then recency."""
        popularity = max(item.metrics.values(), default=0.0)
        recency = item.published_at.timestamp() if item.published_at else 0.0
        return popularity, recency


def merge_duplicates(items: Iterable[CollectedItem]) -> list[CollectedItem]:
    """Merge items sharing an ``id`` (same canonical URL), preserving first-seen order."""
    by_id: dict[str, CollectedItem] = {}
    for item in items:
        by_id[item.id] = by_id[item.id].merge(item) if item.id in by_id else item
    return list(by_id.values())


def balanced_take(
    ranked: Sequence[CollectedItem],
    *,
    limit: int,
    per_source: int | None = None,
    round_robin: bool = False,
) -> list[CollectedItem]:
    """Select up to ``limit`` items from an already-ranked list, fairly across sources.

    Each source keeps its own order and is capped at ``per_source``. With
    ``round_robin`` the sources take turns (best source first); otherwise the
    global ranking is kept and only the per-source cap applies.
    """
    groups: dict[str, list[CollectedItem]] = {}
    for item in ranked:
        bucket = groups.setdefault(item.source, [])
        if per_source is None or len(bucket) < per_source:
            bucket.append(item)
    if not round_robin:
        allowed = {id(i) for bucket in groups.values() for i in bucket}
        return [i for i in ranked if id(i) in allowed][:limit]

    queues = [deque(bucket) for bucket in groups.values()]
    selected: list[CollectedItem] = []
    while queues and len(selected) < limit:
        for queue in list(queues):
            if len(selected) >= limit:
                break
            selected.append(queue.popleft())
            if not queue:
                queues.remove(queue)
    return selected


async def run_collectors(
    collectors: Sequence[Collector], ctx: CollectorContext
) -> list[CollectorResult]:
    """Run several collectors concurrently. Never raises for collector failures."""
    return list(await asyncio.gather(*(c.run(ctx) for c in collectors)))
