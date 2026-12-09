"""Shared pytest fixtures."""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from sqlalchemy import Engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.collectors.base import CollectorContext
from app.collectors.http import DEFAULT_RATE_LIMITS, HttpClient
from app.config import Settings, get_settings
from app.db.models import Base
from app.db.session import build_engine, get_engine, get_session_factory
from app.db.window import TimeWindow

#: Window used by collector tests: Sunday 2026-12-06 09:00 -> Sunday 2026-12-13 09:00 UTC.
TEST_WINDOW = TimeWindow(
    datetime(2026, 12, 6, 9, 0, tzinfo=UTC), datetime(2026, 12, 13, 9, 0, tzinfo=UTC)
)
IN_WINDOW = TEST_WINDOW.end - timedelta(days=2)


@pytest.fixture
async def http() -> AsyncIterator[HttpClient]:
    """HTTP client with no backoff delays or throttling (HTTP is mocked with respx)."""
    fast = {host: (1000.0, 1.0) for host in DEFAULT_RATE_LIMITS}
    client = HttpClient(backoff_initial=0, rate_limits=fast, default_rate=(1000.0, 1.0))
    yield client
    await client.aclose()


@pytest.fixture
def ctx(http: HttpClient) -> CollectorContext:
    """Collector context for :data:`TEST_WINDOW`."""
    return CollectorContext(window=TEST_WINDOW, http=http, settings=Settings())


@pytest.fixture(autouse=True)
def _isolated_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    """Never touch the developer's real DB, .env secrets or mail server in tests."""
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    for var in ("SMTP_USERNAME", "SMTP_PASSWORD", "SENDER_EMAIL", "SENDER_APP_PASSWORD"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{(tmp_path / 'test.db').as_posix()}")
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "out"))
    get_settings.cache_clear()
    get_engine.cache_clear()
    get_session_factory.cache_clear()
    yield
    get_settings.cache_clear()
    get_engine.cache_clear()
    get_session_factory.cache_clear()


@pytest.fixture
def engine() -> Iterator[Engine]:
    """A fresh in-memory SQLite database with the full schema."""
    eng = build_engine("sqlite://", poolclass=StaticPool)
    Base.metadata.create_all(eng)
    yield eng
    eng.dispose()


@pytest.fixture
def session(engine: Engine) -> Iterator[Session]:
    """A session bound to the in-memory database (rolled back afterwards)."""
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    with factory() as sess:
        yield sess
        sess.rollback()
