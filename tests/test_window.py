"""Tests for the time-window rules (pure functions + repository integration)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone

import pytest
from sqlalchemy.orm import Session

from app.db.models import NewsletterRun, RunStatus
from app.db.repositories import RunRepository
from app.db.window import TimeWindow, compute_window, iso_week_id

NOW = datetime(2026, 12, 13, 9, 0, tzinfo=UTC)  # a Sunday, 09:00 UTC


class TestIsoWeekId:
    def test_sunday_belongs_to_the_week_that_started_monday(self) -> None:
        assert iso_week_id(NOW) == "2026-W50"
        assert iso_week_id(datetime(2026, 12, 7, tzinfo=UTC)) == "2026-W50"  # Monday

    def test_converts_to_utc_first(self) -> None:
        # 2026-12-14 01:00 in UTC+05:30 is still Sunday 2026-12-13 in UTC.
        ist = timezone(timedelta(hours=5, minutes=30))
        assert iso_week_id(datetime(2026, 12, 14, 1, 0, tzinfo=ist)) == "2026-W50"

    def test_iso_year_boundary(self) -> None:
        # 2027-01-01 is a Friday in ISO week 2026-W53.
        assert iso_week_id(datetime(2027, 1, 1, tzinfo=UTC)) == "2026-W53"


class TestComputeWindow:
    def test_first_run_defaults_to_last_7_days(self) -> None:
        window = compute_window(None, NOW)
        assert window.end == NOW
        assert window.start == NOW - timedelta(days=7)
        assert window.week_id == "2026-W50"

    def test_starts_at_last_sent_at(self) -> None:
        last = NOW - timedelta(days=7, minutes=3)
        window = compute_window(last, NOW)
        assert window.start == last

    def test_short_gap_after_manual_send(self) -> None:
        last = NOW - timedelta(days=2)
        assert compute_window(last, NOW).start == last

    def test_stale_last_sent_is_clamped_to_max_days(self) -> None:
        last = NOW - timedelta(days=90)
        window = compute_window(last, NOW, max_days=14)
        assert window.start == NOW - timedelta(days=14)

    def test_future_last_sent_falls_back_to_default(self) -> None:
        window = compute_window(NOW + timedelta(hours=1), NOW, default_days=7)
        assert window.start == NOW - timedelta(days=7)

    def test_naive_now_rejected(self) -> None:
        with pytest.raises(ValueError, match="timezone-aware"):
            compute_window(None, datetime(2026, 12, 13))

    def test_max_days_must_cover_default(self) -> None:
        with pytest.raises(ValueError, match="max_days"):
            compute_window(None, NOW, default_days=7, max_days=3)


class TestTimeWindow:
    def test_contains_is_half_open(self) -> None:
        w = TimeWindow(NOW - timedelta(days=7), NOW)
        assert w.contains(NOW - timedelta(days=7))
        assert not w.contains(NOW)
        assert w.days == pytest.approx(7.0)

    def test_rejects_inverted_window(self) -> None:
        with pytest.raises(ValueError, match="before"):
            TimeWindow(NOW, NOW - timedelta(days=1))


def _run(week: str, status: RunStatus, sent_at: datetime | None) -> NewsletterRun:
    return NewsletterRun(
        week_id=week,
        window_start=NOW - timedelta(days=30),
        window_end=NOW - timedelta(days=23),
        status=status,
        sent_at=sent_at,
        recipients_count=0,
    )


class TestNextWindowFromDatabase:
    def test_empty_db_uses_default(self, session: Session) -> None:
        window = RunRepository(session).next_window(NOW)
        assert window.start == NOW - timedelta(days=7)

    def test_uses_most_recent_sent_run(self, session: Session) -> None:
        older = NOW - timedelta(days=14)
        newest = NOW - timedelta(days=7, hours=1)
        session.add_all(
            [_run("2026-W48", RunStatus.SENT, older), _run("2026-W49", RunStatus.SENT, newest)]
        )
        session.flush()
        assert RunRepository(session).next_window(NOW).start == newest

    def test_ignores_failed_and_unsent_runs(self, session: Session) -> None:
        sent = NOW - timedelta(days=10)
        session.add_all(
            [
                _run("2026-W48", RunStatus.SENT, sent),
                # A failed run that got partway must not move the window forward.
                _run("2026-W49", RunStatus.FAILED, NOW - timedelta(days=3)),
                _run("2026-W50", RunStatus.GENERATED, None),
            ]
        )
        session.flush()
        assert RunRepository(session).next_window(NOW).start == sent

    def test_round_trips_timezone_through_sqlite(self, session: Session) -> None:
        ist = timezone(timedelta(hours=5, minutes=30))
        sent_local = datetime(2026, 12, 6, 14, 30, tzinfo=ist)  # == 09:00 UTC
        session.add(_run("2026-W49", RunStatus.SENT, sent_local))
        session.flush()
        session.expire_all()
        last = RunRepository(session).last_sent()
        assert last is not None
        assert last.sent_at == datetime(2026, 12, 6, 9, 0, tzinfo=UTC)
        assert last.sent_at.tzinfo is not None
