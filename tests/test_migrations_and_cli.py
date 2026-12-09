"""Alembic migration consistency and CLI smoke tests (file-based SQLite)."""

from __future__ import annotations

from pathlib import Path

from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import inspect
from typer.testing import CliRunner

from app.cli import app
from app.config import get_settings
from app.db import migrate
from app.db.models import Base
from app.db.session import build_engine

runner = CliRunner()


def test_migrations_match_models(tmp_path: Path) -> None:
    """`alembic upgrade head` must produce exactly the schema the models describe."""
    url = f"sqlite:///{(tmp_path / 'm.db').as_posix()}"
    migrate.upgrade(url)
    engine = build_engine(url)
    with engine.connect() as conn:
        ctx = MigrationContext.configure(conn, opts={"compare_type": True})
        diff = compare_metadata(ctx, Base.metadata)
    assert diff == [], f"Models and migrations differ: {diff}"
    engine.dispose()


def test_downgrade_to_base_and_back(tmp_path: Path) -> None:
    url = f"sqlite:///{(tmp_path / 'm.db').as_posix()}"
    migrate.upgrade(url)
    migrate.downgrade(url, "base")
    engine = build_engine(url)
    assert set(inspect(engine).get_table_names()) == {"alembic_version"}
    engine.dispose()
    migrate.upgrade(url)


def test_cli_user_management_end_to_end() -> None:
    assert "test.db" in get_settings().database_url  # isolated by conftest

    result = runner.invoke(app, ["init-db"])
    assert result.exit_code == 0, result.output

    result = runner.invoke(app, ["add-user", "--name", "Ravi", "--email", "Ravi@Example.com"])
    assert result.exit_code == 0, result.output
    assert "ravi@example.com" in result.output

    result = runner.invoke(app, ["add-user", "--name", "Ravi", "--email", "ravi@example.com"])
    assert result.exit_code == 1
    assert "already exists" in result.output

    result = runner.invoke(app, ["add-user", "--name", "X", "--email", "not-an-email"])
    assert result.exit_code == 1
    assert "Invalid email" in result.output

    # Ravi already exists, so seeding is partial (and idempotent on a re-run).
    result = runner.invoke(app, ["seed"])
    assert result.exit_code == 0, result.output
    assert "Seeded 1" in result.output
    result = runner.invoke(app, ["seed"])
    assert "Nothing to seed" in result.output

    result = runner.invoke(app, ["deactivate-user", "--email", "priya@example.com"])
    assert result.exit_code == 0, result.output

    result = runner.invoke(app, ["list-users", "--active-only"])
    assert result.exit_code == 0, result.output
    assert "ravi@example.com" in result.output
    assert "priya@example.com" not in result.output
    assert "1 user(s)" in result.output

    result = runner.invoke(app, ["deactivate-user", "--email", "ghost@example.com"])
    assert result.exit_code == 1

    result = runner.invoke(app, ["runs"])
    assert result.exit_code == 0, result.output
    assert "7.0 days" in result.output
