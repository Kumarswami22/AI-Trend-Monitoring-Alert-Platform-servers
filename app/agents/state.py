"""LangGraph state and the injected dependencies shared by all nodes."""

from __future__ import annotations

import operator
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Annotated, Any, TypedDict

from sqlalchemy.orm import Session, sessionmaker

from app.agents.digest import Digest
from app.agents.ranking import SimilarityFn
from app.collectors.base import Category, CollectedItem, Collector
from app.collectors.http import HttpClient
from app.config import Settings
from app.db.types import utcnow
from app.db.window import TimeWindow
from app.email.render import RenderedEmail
from app.email.sender import EmailSender
from app.llm.base import LLMClient


def merge_dicts(left: dict[Any, Any] | None, right: dict[Any, Any] | None) -> dict[Any, Any]:
    """Reducer letting parallel collector nodes each add their own keys."""
    return {**(left or {}), **(right or {})}


class Route:
    """Decisions taken by ``load_context``."""

    GENERATE = "generate"
    RESUME = "resume"
    SKIP = "skip"


class GraphState(TypedDict, total=False):
    """Everything that flows between nodes."""

    # input
    dry_run: bool
    # load_context
    route: str
    run_key: str
    mode: str
    window: TimeWindow
    run_id: int | None
    previous_snapshots: dict[str, list[dict[str, Any]]]
    # collectors (written in parallel -> reducers)
    collected: Annotated[dict[Category, list[CollectedItem]], merge_dicts]
    snapshots: Annotated[dict[str, list[dict[str, Any]]], merge_dicts]
    collector_errors: Annotated[list[str], operator.add]
    # generation
    digest: Digest
    rendered: RenderedEmail
    qc_passed: bool
    qc_issues: list[str]
    qc_fatal: list[str]
    qc_feedback: dict[str, list[str]]
    qc_attempts: int
    fallback_applied: bool
    # outcome
    status: str
    error: str | None
    preview_path: str
    sent: int
    failed: int
    recipients: int


@dataclass
class Deps:
    """Services injected into nodes (swapped for fakes in tests)."""

    settings: Settings
    llm: LLMClient
    http: HttpClient
    session_factory: sessionmaker[Session]
    sender_factory: Callable[[], EmailSender]
    collectors: Mapping[Category, Collector]
    similarity: SimilarityFn | None = None
    clock: Callable[[], datetime] = field(default=utcnow)
