"""Local APScheduler fallback."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest
from apscheduler.triggers.cron import CronTrigger

from app.config import AppMode, Settings
from app.db import migrate
from app.scheduler import JOB_ID, build_scheduler, run_once


def _next_fire(settings: Settings, after: datetime) -> datetime:
    job = build_scheduler(settings, job=lambda: None).get_job(JOB_ID)
    assert job is not None
    assert isinstance(job.trigger, CronTrigger)
    fire = job.trigger.get_next_fire_time(None, after)
    assert isinstance(fire, datetime)
    return fire


def test_testing_mode_runs_every_30_minutes() -> None:
    settings = Settings(app_mode=AppMode.TESTING)
    assert settings.active_cron == "*/30 * * * *"
    fire = _next_fire(settings, datetime(2026, 12, 9, 10, 7, tzinfo=UTC))
    assert fire == datetime(2026, 12, 9, 10, 30, tzinfo=UTC)


def test_production_mode_runs_weekly_on_sunday() -> None:
    settings = Settings(app_mode=AppMode.PRODUCTION)
    fire = _next_fire(settings, datetime(2026, 12, 9, 10, 7, tzinfo=UTC))  # a Wednesday
    assert fire == datetime(2026, 12, 13, 9, 0, tzinfo=UTC)


def test_job_never_overlaps_and_coalesces_missed_runs() -> None:
    job = build_scheduler(Settings(), job=lambda: None).get_job(JOB_ID)
    assert job is not None
    assert job.max_instances == 1
    assert job.coalesce is True


def test_invalid_cron_is_rejected() -> None:
    with pytest.raises(ValueError, match="number of fields"):
        build_scheduler(Settings(test_schedule_cron="every half hour"), job=lambda: None)


def test_run_once_swallows_pipeline_crashes(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_: Any, **__: Any) -> None:
        raise RuntimeError("database is on fire")

    monkeypatch.setattr(migrate, "upgrade", boom)
    run_once(Settings())  # must not raise, or the scheduler would stop
