"""Collector nodes (one per section, run in parallel) and ``dedupe_and_rank``."""

from __future__ import annotations

from typing import Any

import structlog

from app.agents.digest import SECTION_ORDER, Digest, DigestItem
from app.agents.ranking import rank_sections
from app.agents.state import Deps, GraphState
from app.collectors.base import Category, CollectorContext

log = structlog.get_logger(__name__)


def collector_node_name(category: Category) -> str:
    """Graph node name for a section's collector, e.g. ``news_collector``."""
    return f"{category.value}_collector"


def make_collector_node(category: Category, deps: Deps) -> Any:
    """Build the node that runs one section's collector."""

    async def collect(state: GraphState) -> dict[str, Any]:
        ctx = CollectorContext(
            window=state["window"],
            http=deps.http,
            settings=deps.settings,
            previous_snapshots=state.get("previous_snapshots", {}),
        )
        result = await deps.collectors[category].run(ctx)
        return {
            "collected": {category: result.items},
            "snapshots": result.snapshots,
            "collector_errors": result.errors,
        }

    return collect


def make_dedupe_and_rank(deps: Deps) -> Any:
    """Build the node that dedupes, scores and selects the top items per section."""

    async def dedupe_and_rank(state: GraphState) -> dict[str, Any]:
        collected = state.get("collected", {})
        ranked = rank_sections(
            collected,
            state["window"],
            per_section=deps.settings.items_per_section,
            similarity=deps.similarity,
        )
        window = state["window"]
        digest = Digest(
            run_key=state["run_key"],
            mode=state["mode"],
            window_start=window.start,
            window_end=window.end,
            generated_at=deps.clock(),
            model=deps.llm.model_name,
            sections={
                cat: [DigestItem.from_collected(r.item, r.score) for r in ranked.get(cat, [])]
                for cat in SECTION_ORDER
            },
            collector_errors=list(state.get("collector_errors", [])),
        )
        log.info(
            "ranked",
            collected={c.value: len(v) for c, v in collected.items()},
            selected={c.value: len(v) for c, v in digest.sections.items()},
        )
        return {"digest": digest}

    return dedupe_and_rank
