"""Convenience entry point that runs collectors outside the agent graph.

Used by ``python -m app.cli collect`` for inspection/debugging; the LangGraph
pipeline runs the same collectors as parallel nodes.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from app.collectors import build_http_client, default_collectors
from app.collectors.base import Category, CollectorContext, CollectorResult, run_collectors
from app.config import Settings
from app.db.window import TimeWindow


async def collect_all(
    window: TimeWindow,
    settings: Settings,
    *,
    previous_snapshots: Mapping[str, list[dict[str, Any]]] | None = None,
    categories: Iterable[Category] | None = None,
) -> list[CollectorResult]:
    """Run the default collectors (optionally a subset) for ``window``."""
    wanted = set(categories) if categories else set(Category)
    collectors = [c for cat, c in default_collectors().items() if cat in wanted]
    async with build_http_client(settings) as http:
        ctx = CollectorContext(
            window=window,
            http=http,
            settings=settings,
            previous_snapshots=previous_snapshots or {},
        )
        return await run_collectors(collectors, ctx)
