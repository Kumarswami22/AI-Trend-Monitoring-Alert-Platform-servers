"""Local scheduler: a fallback for when GitHub Actions is not used.

    python -m app.scheduler             # run forever on Settings.active_cron (UTC)
    python -m app.scheduler --run-now   # also run once immediately on start

Testing mode uses ``TEST_SCHEDULE_CRON`` (every 30 minutes by default),
production uses ``SCHEDULE_CRON`` (Sunday 09:00 UTC by default). Runs never
overlap, and missed runs (e.g. laptop asleep) are coalesced into one.
Re-running is safe: the pipeline itself is idempotent.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from collections.abc import Callable
from datetime import UTC, datetime

import structlog
from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger

from app.config import Settings, get_settings
from app.db import migrate
from app.logging_config import configure_logging

log = structlog.get_logger(__name__)
JOB_ID = "newsletter"
MISFIRE_GRACE_SECONDS = 15 * 60


def run_once(settings: Settings) -> None:
    """Run the pipeline once; never raises (a failed run must not stop the scheduler)."""
    from app.main import run_pipeline

    try:
        migrate.upgrade(settings.database_url)
        result = asyncio.run(run_pipeline(settings))
        log.info(
            "scheduled_run_finished",
            status=result.status,
            run_key=result.run_key,
            sent=result.sent,
            failed=result.failed,
            error=result.error,
        )
    except Exception:
        log.exception("scheduled_run_crashed")


def build_scheduler(
    settings: Settings,
    job: Callable[[], None] | None = None,
    *,
    run_now: bool = False,
) -> BlockingScheduler:
    """A scheduler with one non-overlapping job on ``settings.active_cron``."""
    scheduler = BlockingScheduler(timezone=UTC)
    scheduler.add_job(
        job or (lambda: run_once(settings)),
        CronTrigger.from_crontab(settings.active_cron, timezone=UTC),
        id=JOB_ID,
        max_instances=1,
        coalesce=True,
        misfire_grace_time=MISFIRE_GRACE_SECONDS,
        replace_existing=True,
        **({"next_run_time": datetime.now(UTC)} if run_now else {}),
    )
    return scheduler


def main(argv: list[str] | None = None) -> int:
    """Start the blocking scheduler."""
    parser = argparse.ArgumentParser(description="Run the newsletter on a local schedule.")
    parser.add_argument("--run-now", action="store_true", help="Also run once immediately.")
    args = parser.parse_args(argv)

    settings = get_settings()
    configure_logging(settings.log_level, settings.log_json)
    scheduler = build_scheduler(settings, run_now=args.run_now)
    log.info("scheduler_started", cron=settings.active_cron, mode=settings.app_mode.value)
    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        log.info("scheduler_stopped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
