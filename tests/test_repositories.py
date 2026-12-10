"""Tests for users, run lifecycle, idempotent deliveries and snapshots."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.db.models import DeliveryStatus, EmailDelivery, NewsletterRun, RunStatus
from app.db.repositories import (
    DeliveryRepository,
    InvalidEmailError,
    InvalidNameError,
    InvalidRunTransitionError,
    RunRepository,
    SnapshotRepository,
    UserAlreadyExistsError,
    UserNotFoundError,
    UserRepository,
)
from app.db.window import TimeWindow

NOW = datetime(2026, 12, 13, 9, 0, tzinfo=UTC)
WINDOW = TimeWindow(NOW - timedelta(days=7), NOW)


# --------------------------------------------------------------------------- #
# Users
# --------------------------------------------------------------------------- #


class TestUserRepository:
    def test_add_lowercases_and_trims(self, session: Session) -> None:
        user = UserRepository(session).add("  Ravi.Kumar@Example.COM ", "  Ravi   Kumar ")
        assert user.email == "ravi.kumar@example.com"
        assert user.name == "Ravi Kumar"
        assert user.is_active is True
        assert user.created_at.tzinfo is not None

    @pytest.mark.parametrize("bad", ["not-an-email", "a@", "@example.com", "a b@example.com", ""])
    def test_rejects_invalid_email(self, session: Session, bad: str) -> None:
        with pytest.raises(InvalidEmailError):
            UserRepository(session).add(bad, "Someone")

    def test_rejects_blank_name(self, session: Session) -> None:
        with pytest.raises(InvalidNameError):
            UserRepository(session).add("a@example.com", "   ")

    def test_duplicate_is_case_insensitive(self, session: Session) -> None:
        repo = UserRepository(session)
        repo.add("ravi@example.com", "Ravi")
        with pytest.raises(UserAlreadyExistsError):
            repo.add("RAVI@example.com", "Ravi again")

    def test_reactivate_existing_inactive_user(self, session: Session) -> None:
        repo = UserRepository(session)
        repo.add("ravi@example.com", "Ravi")
        repo.deactivate("ravi@example.com")
        user = repo.add("ravi@example.com", "Ravi K", reactivate=True)
        assert user.is_active is True
        assert user.name == "Ravi K"

    def test_reactivate_does_not_mask_active_duplicate(self, session: Session) -> None:
        repo = UserRepository(session)
        repo.add("ravi@example.com", "Ravi")
        with pytest.raises(UserAlreadyExistsError):
            repo.add("ravi@example.com", "Ravi", reactivate=True)

    def test_deactivate_and_list(self, session: Session) -> None:
        repo = UserRepository(session)
        repo.add("a@example.com", "A")
        repo.add("b@example.com", "B")
        repo.deactivate("B@EXAMPLE.COM")
        assert [u.email for u in repo.list()] == ["a@example.com", "b@example.com"]
        assert [u.email for u in repo.list(active_only=True)] == ["a@example.com"]
        assert repo.count_active() == 1

    def test_deactivate_unknown_user(self, session: Session) -> None:
        with pytest.raises(UserNotFoundError):
            UserRepository(session).deactivate("ghost@example.com")


# --------------------------------------------------------------------------- #
# Runs
# --------------------------------------------------------------------------- #


def _generated_run(session: Session) -> NewsletterRun:
    runs = RunRepository(session)
    run, _ = runs.get_or_create(WINDOW)
    return runs.mark_generated(
        run, subject="AI Weekly", html="<p>hi</p>", text="hi", data={"sections": []}
    )


class TestRunRepository:
    def test_get_or_create_is_idempotent_per_week(self, session: Session) -> None:
        repo = RunRepository(session)
        run1, created1 = repo.get_or_create(WINDOW)
        # Same ISO week, later "now": must reuse the run and keep its original window.
        later = TimeWindow(WINDOW.start, WINDOW.end + timedelta(hours=5))
        run2, created2 = repo.get_or_create(later)
        assert (created1, created2) == (True, False)
        assert run1.id == run2.id
        assert run2.window_end == WINDOW.end
        assert run1.week_id == "2026-W50"
        assert run1.status is RunStatus.PENDING

    def test_week_id_is_unique(self, session: Session) -> None:
        RunRepository(session).get_or_create(WINDOW)
        session.add(
            NewsletterRun(
                week_id="2026-W50",
                window_start=WINDOW.start,
                window_end=WINDOW.end,
                status=RunStatus.PENDING,
                recipients_count=0,
            )
        )
        with pytest.raises(IntegrityError):
            session.flush()

    def test_happy_path_lifecycle(self, session: Session) -> None:
        users = UserRepository(session)
        users.add("a@example.com", "A")
        users.add("b@example.com", "B")
        runs = RunRepository(session)
        run = _generated_run(session)
        runs.mark_sending(run)
        deliveries = DeliveryRepository(session)
        deliveries.record_success(run.id, "a@example.com")
        deliveries.record_success(run.id, "b@example.com")
        runs.mark_sent(run, sent_at=NOW + timedelta(minutes=1))

        assert run.status is RunStatus.SENT
        assert run.recipients_count == 2
        assert run.content_json == {"sections": []}
        assert runs.last_sent() is run

    def test_cannot_send_without_content(self, session: Session) -> None:
        runs = RunRepository(session)
        run, _ = runs.get_or_create(WINDOW)
        with pytest.raises(InvalidRunTransitionError, match="no rendered content"):
            runs.mark_sending(run)

    def test_cannot_mark_sent_before_sending(self, session: Session) -> None:
        run = _generated_run(session)
        with pytest.raises(InvalidRunTransitionError):
            RunRepository(session).mark_sent(run)

    def test_sent_run_is_final(self, session: Session) -> None:
        runs = RunRepository(session)
        run = _generated_run(session)
        runs.mark_sending(run)
        runs.mark_sent(run)
        with pytest.raises(InvalidRunTransitionError):
            runs.mark_failed(run, "boom")
        with pytest.raises(InvalidRunTransitionError):
            runs.mark_sending(run)
        with pytest.raises(InvalidRunTransitionError):
            runs.mark_generated(run, subject="x", html="x", text="x", data={})
        assert run.status is RunStatus.SENT

    def test_failed_run_can_resume_sending(self, session: Session) -> None:
        runs = RunRepository(session)
        run = _generated_run(session)
        runs.mark_sending(run)
        runs.mark_failed(run, "SMTP down")
        assert run.status is RunStatus.FAILED
        assert run.error == "SMTP down"
        runs.mark_sending(run)
        assert str(run.status) == "sending"  # str(): mypy over-narrows after the assert above
        assert run.error is None

    def test_enum_persisted_as_lowercase_value(self, session: Session) -> None:
        run = _generated_run(session)
        raw = session.connection().exec_driver_sql(
            "SELECT status FROM newsletter_runs WHERE id = ?", (run.id,)
        )
        assert raw.scalar_one() == "generated"


# --------------------------------------------------------------------------- #
# Deliveries (idempotent, resumable sending)
# --------------------------------------------------------------------------- #


class TestIdempotentDeliveries:
    @pytest.fixture
    def run(self, session: Session) -> NewsletterRun:
        users = UserRepository(session)
        for email in ("a@example.com", "b@example.com", "c@example.com"):
            users.add(email, email[0].upper())
        users.add("gone@example.com", "Gone")
        users.deactivate("gone@example.com")
        return _generated_run(session)

    def test_all_active_users_pending_initially(self, session: Session, run: NewsletterRun) -> None:
        pending = DeliveryRepository(session).pending_recipients(run.id)
        assert [u.email for u in pending] == ["a@example.com", "b@example.com", "c@example.com"]

    def test_crash_midway_then_resume_sends_only_to_the_rest(
        self, session: Session, run: NewsletterRun
    ) -> None:
        deliveries = DeliveryRepository(session)
        # First attempt: a succeeds, b fails, then the process "crashes" before c.
        deliveries.record_success(run.id, "a@example.com")
        deliveries.record_failure(run.id, "b@example.com", "421 try later")

        resume = [u.email for u in deliveries.pending_recipients(run.id)]
        assert resume == ["b@example.com", "c@example.com"]

        for email in resume:
            deliveries.record_success(run.id, email)
        assert deliveries.pending_recipients(run.id) == []
        assert deliveries.count(run.id, DeliveryStatus.SENT) == 3

        b = deliveries.get(run.id, "b@example.com")
        assert b is not None
        assert (b.status, b.attempts, b.error) == (DeliveryStatus.SENT, 2, None)

    def test_retry_never_creates_duplicate_rows(self, session: Session, run: NewsletterRun) -> None:
        deliveries = DeliveryRepository(session)
        deliveries.record_failure(run.id, "a@example.com", "timeout")
        deliveries.record_failure(run.id, "a@example.com", "timeout")
        deliveries.record_success(run.id, "a@example.com")
        assert deliveries.count(run.id) == 1

    def test_unique_constraint_blocks_duplicates_at_db_level(
        self, session: Session, run: NewsletterRun
    ) -> None:
        DeliveryRepository(session).record_success(run.id, "a@example.com")
        session.add(
            EmailDelivery(
                run_id=run.id,
                user_email="a@example.com",
                status=DeliveryStatus.SENT,
                attempts=1,
            )
        )
        with pytest.raises(IntegrityError):
            session.flush()

    def test_failure_after_success_does_not_downgrade(
        self, session: Session, run: NewsletterRun
    ) -> None:
        deliveries = DeliveryRepository(session)
        deliveries.record_success(run.id, "a@example.com")
        row = deliveries.record_failure(run.id, "a@example.com", "late bounce")
        assert row.status is DeliveryStatus.SENT
        assert "a@example.com" not in [u.email for u in deliveries.pending_recipients(run.id)]

    def test_deliveries_are_scoped_per_run(self, session: Session, run: NewsletterRun) -> None:
        deliveries = DeliveryRepository(session)
        for email in ("a@example.com", "b@example.com", "c@example.com"):
            deliveries.record_success(run.id, email)

        next_week = TimeWindow(NOW, NOW + timedelta(days=7))
        run2, _ = RunRepository(session).get_or_create(next_week)
        assert len(deliveries.pending_recipients(run2.id)) == 3

    def test_unsubscribed_mid_run_is_skipped_on_resume(
        self, session: Session, run: NewsletterRun
    ) -> None:
        UserRepository(session).deactivate("c@example.com")
        pending = DeliveryRepository(session).pending_recipients(run.id)
        assert "c@example.com" not in [u.email for u in pending]

    def test_delivery_requires_existing_user(self, session: Session, run: NewsletterRun) -> None:
        with pytest.raises(IntegrityError):
            DeliveryRepository(session).record_success(run.id, "stranger@example.com")

    def test_mark_failed_records_partial_count(self, session: Session, run: NewsletterRun) -> None:
        runs = RunRepository(session)
        runs.mark_sending(run)
        DeliveryRepository(session).record_success(run.id, "a@example.com")
        runs.mark_failed(run, "crashed")
        assert run.recipients_count == 1


# --------------------------------------------------------------------------- #
# Benchmark snapshots
# --------------------------------------------------------------------------- #


class TestSnapshots:
    def test_previous_returns_latest_earlier_week(self, session: Session) -> None:
        repo = SnapshotRepository(session)
        repo.save("lmarena", "2026-W48", [{"model": "x", "rank": 1}])
        repo.save("lmarena", "2026-W49", [{"model": "y", "rank": 1}])
        repo.save("lmarena", "2026-W50", [{"model": "z", "rank": 1}])
        repo.save("other", "2026-W49", [])

        prev = repo.previous("lmarena", "2026-W50")
        assert prev is not None
        assert prev.week_id == "2026-W49"
        assert prev.entries == [{"model": "y", "rank": 1}]
        assert repo.previous("lmarena", "2026-W48") is None

    def test_save_overwrites_same_week(self, session: Session) -> None:
        repo = SnapshotRepository(session)
        first = repo.save("lmarena", "2026-W50", [{"rank": 1}])
        second = repo.save("lmarena", "2026-W50", [{"rank": 2}])
        assert first.id == second.id
        assert second.entries == [{"rank": 2}]


def test_sync_makes_active_users_exactly_the_list(session: Session) -> None:
    users = UserRepository(session)
    users.add("keep@example.com", "Keep")
    users.add("drop@example.com", "Drop")
    users.add("back@example.com", "Back")
    users.deactivate("back@example.com")

    result = users.sync(
        [
            ("Keep Renamed", "KEEP@example.com"),
            ("Back", "back@example.com"),
            ("New", "new@example.com"),
            ("Typo", "not-an-email"),
        ]
    )

    assert result == {
        "active": 3,
        "added": 1,
        "reactivated": 1,
        "deactivated": 1,
        "invalid": ["not-an-email"],
    }
    active = {u.email: u.name for u in users.list(active_only=True)}
    assert active == {
        "keep@example.com": "Keep Renamed",
        "back@example.com": "Back",
        "new@example.com": "New",
    }
    drop = users.get("drop@example.com")
    assert drop is not None
    assert not drop.is_active
