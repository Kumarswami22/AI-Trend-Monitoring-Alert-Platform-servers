"""Programmatic access to Alembic (used by the CLI, Docker entrypoint and tests)."""

from __future__ import annotations

from importlib import resources
from pathlib import Path

from alembic import command
from alembic.config import Config

from app.config import PROJECT_ROOT, get_settings


def alembic_config(database_url: str | None = None) -> Config:
    """Build an Alembic ``Config`` that works from any working directory.

    Uses the repository's ``alembic.ini`` when present (source checkout),
    otherwise points straight at the packaged migration scripts.
    """
    ini_path = PROJECT_ROOT / "alembic.ini"
    cfg = Config(str(ini_path)) if ini_path.is_file() else Config()
    script_location = Path(str(resources.files("app") / "alembic"))
    cfg.set_main_option("script_location", str(script_location))
    url = database_url or get_settings().database_url
    # configparser treats "%" as interpolation; URL-encoded passwords contain it.
    cfg.set_main_option("sqlalchemy.url", url.replace("%", "%%"))
    cfg.attributes["configure_logger"] = False
    return cfg


def upgrade(database_url: str | None = None, revision: str = "head") -> None:
    """Apply migrations up to ``revision`` (default: latest)."""
    command.upgrade(alembic_config(database_url), revision)


def downgrade(database_url: str | None = None, revision: str = "base") -> None:
    """Revert migrations down to ``revision`` (default: empty schema)."""
    command.downgrade(alembic_config(database_url), revision)
