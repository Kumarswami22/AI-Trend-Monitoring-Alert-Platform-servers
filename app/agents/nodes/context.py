"""``load_context``: decide run key, window and route (generate / resume / skip)."""

from __future__ import annotations

from typing import Any

import structlog

from app.agents.digest import Digest
from app.agents.state import Deps, GraphState, Route
from app.config import AppMode
from app.db.models import RunStatus
from app.db.repositories import RunRepository, SnapshotRepository, UserRepository
from app.db.window import compute_window

log = structlog.get_logger(__name__)


def make_load_context(deps: Deps) -> Any:
    """Build the node."""

    async def load_context(state: GraphState) -> dict[str, Any]:
        settings = deps.settings
        dry_run = bool(state.get("dry_run"))
        now = deps.clock()
        mode = settings.app_mode

        with deps.session_factory.begin() as session:
            users = UserRepository(session)
            runs = RunRepository(session)

            if not dry_run:
                if mode is AppMode.PRODUCTION and settings.subscriber_list:
                    # SUBSCRIBERS is the source of truth (survives a lost CI database).
                    result = users.sync(settings.subscriber_list)
                    log.info("subscribers_synced", **result)
                else:
                    # CI databases are ephemeral: make sure test recipients exist as users.
                    for name, email in settings.test_recipient_list:
                        if users.get(email) is None:
                            users.add(email, name)

            if mode is AppMode.TESTING:
                window = compute_window(
                    None,
                    now,
                    default_days=settings.default_window_days,
                    max_days=settings.max_window_days,
                )
                run_key = f"test-{now:%Y%m%d%H%M}"
            else:
                default_days, max_days = settings.production_window_days
                window = runs.next_window(now, default_days=default_days, max_days=max_days)
                # Daily issues are keyed by UTC date, weekly ones by ISO week.
                run_key = f"{now:%Y-%m-%d}" if settings.is_daily else window.week_id

            update: dict[str, Any] = {
                "mode": str(mode),
                "run_key": run_key,
                "window": window,
                "run_id": None,
                "qc_attempts": 0,
                "fallback_applied": False,
                "previous_snapshots": SnapshotRepository(session).latest_before(window.week_id),
            }

            existing = runs.get_by_week(run_key)
            if existing is not None and not dry_run:
                if existing.status is RunStatus.SENT:
                    log.info("run_already_sent", run_key=run_key, sent_at=existing.sent_at)
                    return {
                        **update,
                        "route": Route.SKIP,
                        "status": "skipped",
                        "run_id": existing.id,
                    }
                if existing.content_json and existing.status in (
                    RunStatus.GENERATED,
                    RunStatus.SENDING,
                    RunStatus.FAILED,
                ):
                    log.info("run_resuming", run_key=run_key, status=str(existing.status))
                    return {
                        **update,
                        "route": Route.RESUME,
                        "run_id": existing.id,
                        "digest": Digest.model_validate(existing.content_json),
                    }

            if not dry_run:
                run, _ = runs.get_or_create(window, run_key=run_key, mode=str(mode))
                update["run_id"] = run.id

        log.info(
            "context_loaded",
            mode=str(mode),
            run_key=run_key,
            dry_run=dry_run,
            window_start=window.start.isoformat(),
            window_end=window.end.isoformat(),
        )
        return {**update, "route": Route.GENERATE}

    return load_context
