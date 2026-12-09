"""Data collectors, one per newsletter section.

Use :func:`default_collectors` for the standard set, and
:func:`app.collectors.base.run_collectors` to run them concurrently.
"""

from __future__ import annotations

from app.collectors.base import (
    Category,
    CollectedItem,
    Collector,
    CollectorContext,
    CollectorResult,
    run_collectors,
)
from app.collectors.benchmarks import BenchmarksCollector
from app.collectors.github import GitHubCollector
from app.collectors.http import HttpClient
from app.collectors.news import NewsCollector
from app.collectors.papers import PapersCollector
from app.collectors.startups import StartupsCollector
from app.config import Settings

__all__ = [
    "BenchmarksCollector",
    "Category",
    "CollectedItem",
    "Collector",
    "CollectorContext",
    "CollectorResult",
    "GitHubCollector",
    "HttpClient",
    "NewsCollector",
    "PapersCollector",
    "StartupsCollector",
    "build_http_client",
    "default_collectors",
    "run_collectors",
]


def default_collectors() -> dict[Category, Collector]:
    """The standard collector for every section."""
    collectors: list[Collector] = [
        NewsCollector(),
        GitHubCollector(),
        PapersCollector(),
        BenchmarksCollector(),
        StartupsCollector(),
    ]
    return {c.category: c for c in collectors}


def build_http_client(settings: Settings) -> HttpClient:
    """Shared HTTP client configured from settings (GitHub token raises the search limit)."""
    rate_limits = {"api.github.com": (28.0, 60.0)} if settings.github_token else None
    return HttpClient(
        timeout=settings.http_timeout_seconds,
        user_agent=settings.http_user_agent,
        rate_limits=rate_limits,
    )
