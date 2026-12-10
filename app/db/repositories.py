"""Repository classes encapsulating all database access.

Repositories take an open :class:`~sqlalchemy.orm.Session` and never commit;
transaction boundaries belong to the caller (see ``session_scope``). They do
call ``flush()`` where generated values (ids, constraint checks) are needed.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Any

from email_validator import EmailNotValidError, validate_email
from sqlalchemy import and_, exists, func, select
from sqlalchemy.orm import Session

from app.db.models import (
    BenchmarkSnapshot,
    DeliveryStatus,
    EmailDelivery,
    NewsletterRun,
    RunStatus,
    User,
)
from app.db.types import utcnow
from app.db.window import TimeWindow, compute_window

# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #


class RepositoryError(Exception):
    """Base class for repository-level errors."""


class InvalidEmailError(RepositoryError, ValueError):
    """The supplied email address is syntactically invalid."""


class InvalidNameError(RepositoryError, ValueError):
    """The supplied subscriber name is empty or too long."""


class UserAlreadyExistsError(RepositoryError):
    """A user with this email already exists."""


class UserNotFoundError(RepositoryError, LookupError):
    """No user with this email exists."""


class InvalidRunTransitionError(RepositoryError):
    """A run status change that the lifecycle does not allow."""


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

MAX_NAME_LENGTH = 200


def normalize_email(email: str) -> str:
    """Validate an email address and return its canonical lower-case form.

    Raises:
        InvalidEmailError: If the address is not syntactically valid.
    """
    try:
        result = validate_email(email.strip(), check_deliverability=False)
    except EmailNotValidError as exc:
        raise InvalidEmailError(f"Invalid email address {email!r}: {exc}") from exc
    return result.normalized.lower()


def normalize_name(name: str) -> str:
    """Trim a subscriber name and check it is non-empty and not too long."""
    cleaned = " ".join(name.split())
    if not cleaned:
        raise InvalidNameError("Name must not be empty.")
    if len(cleaned) > MAX_NAME_LENGTH:
        raise InvalidNameError(f"Name must be at most {MAX_NAME_LENGTH} characters.")
    return cleaned


# --------------------------------------------------------------------------- #
# Users
# --------------------------------------------------------------------------- #


class UserRepository:
    """CRUD operations for newsletter subscribers."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def get(self, email: str) -> User | None:
        """Return the user with ``email`` (case-insensitive), or ``None``."""
        return self.session.get(User, email.strip().lower())

    def add(self, email: str, name: str, *, reactivate: bool = False) -> User:
        """Create a subscriber.

        Args:
            email: Address to subscribe; validated and lower-cased.
            name: Display name used in the greeting.
            reactivate: If the address exists but is unsubscribed, re-activate
                it (and update the name) instead of raising.

        Raises:
            InvalidEmailError, InvalidNameError: On bad input.
            UserAlreadyExistsError: If the address is already subscribed (or
                exists and ``reactivate`` is false).
        """
        canonical = normalize_email(email)
        clean_name = normalize_name(name)

        existing = self.session.get(User, canonical)
        if existing is not None:
            if reactivate and not existing.is_active:
                existing.is_active = True
                existing.name = clean_name
                self.session.flush()
                return existing
            state = "active" if existing.is_active else "inactive"
            raise UserAlreadyExistsError(f"User {canonical} already exists ({state}).")

        user = User(email=canonical, name=clean_name, is_active=True, created_at=utcnow())
        self.session.add(user)
        self.session.flush()
        return user

    def list(self, *, active_only: bool = False) -> Sequence[User]:
        """Return users ordered by sign-up time."""
        stmt = select(User).order_by(User.created_at, User.email)
        if active_only:
            stmt = stmt.where(User.is_active.is_(True))
        return self.session.scalars(stmt).all()

    def count_active(self) -> int:
        """Number of active subscribers."""
        stmt = select(func.count()).select_from(User).where(User.is_active.is_(True))
        return int(self.session.scalar(stmt) or 0)

    def set_active(self, email: str, active: bool) -> User:
        """Activate or deactivate a subscriber.

        Raises:
            UserNotFoundError: If no such user exists.
        """
        user = self.get(email)
        if user is None:
            raise UserNotFoundError(f"No user with email {email.strip().lower()!r}.")
        user.is_active = active
        self.session.flush()
        return user

    def deactivate(self, email: str) -> User:
        """Unsubscribe a user (soft delete: history is kept)."""
        return self.set_active(email, False)

    def activate(self, email: str) -> User:
        """Re-subscribe a previously deactivated user."""
        return self.set_active(email, True)

    def sync(self, people: Sequence[tuple[str, str]]) -> dict[str, Any]:
        """Make the active subscribers exactly ``people`` (``(name, email)`` pairs).

        Listed addresses are added, or re-activated with their name updated;
        active users who are not listed are deactivated (history is kept).
        Invalid entries are skipped and reported, never raised: one typo in
        the list must not stop the newsletter.
        """
        wanted: dict[str, str] = {}
        invalid: list[str] = []
        for name, email in people:
            try:
                wanted[normalize_email(email)] = normalize_name(name)
            except RepositoryError:
                invalid.append(email)
        added = reactivated = deactivated = 0
        for email, name in wanted.items():
            user = self.get(email)
            if user is None:
                self.session.add(User(email=email, name=name, is_active=True, created_at=utcnow()))
                added += 1
                continue
            if not user.is_active:
                user.is_active = True
                reactivated += 1
            user.name = name
        for user in self.list(active_only=True):
            if user.email not in wanted:
                user.is_active = False
                deactivated += 1
        self.session.flush()
        return {
            "active": len(wanted),
            "added": added,
            "reactivated": reactivated,
            "deactivated": deactivated,
            "invalid": invalid,
        }


# --------------------------------------------------------------------------- #
# Newsletter runs
# --------------------------------------------------------------------------- #

# target status -> statuses it may be entered from
_ALLOWED_TRANSITIONS: dict[RunStatus, frozenset[RunStatus]] = {
    RunStatus.GENERATED: frozenset({RunStatus.PENDING, RunStatus.GENERATED, RunStatus.FAILED}),
    RunStatus.SENDING: frozenset({RunStatus.GENERATED, RunStatus.SENDING, RunStatus.FAILED}),
    RunStatus.SENT: frozenset({RunStatus.SENDING}),
    RunStatus.FAILED: frozenset(
        {RunStatus.PENDING, RunStatus.GENERATED, RunStatus.SENDING, RunStatus.FAILED}
    ),
}


class RunRepository:
    """Persistence and lifecycle of :class:`NewsletterRun` rows.

    Lifecycle::

        pending -> generated -> sending -> sent
             \\________\\___________\\-> failed -> (generated | sending)  [retry/resume]
    """

    def __init__(self, session: Session) -> None:
        self.session = session

    # ------------------------------------------------------------- queries
    def get(self, run_id: int) -> NewsletterRun | None:
        """Return a run by primary key."""
        return self.session.get(NewsletterRun, run_id)

    def get_by_week(self, week_id: str) -> NewsletterRun | None:
        """Return the run for an ISO week, if any."""
        return self.session.scalar(select(NewsletterRun).where(NewsletterRun.week_id == week_id))

    def last_sent(self, mode: str = "production") -> NewsletterRun | None:
        """Return the most recently *sent* run of ``mode`` (by ``sent_at``).

        Test runs are excluded by default so they never move the production window.
        """
        stmt = (
            select(NewsletterRun)
            .where(
                NewsletterRun.status == RunStatus.SENT,
                NewsletterRun.sent_at.is_not(None),
                NewsletterRun.mode == mode,
            )
            .order_by(NewsletterRun.sent_at.desc())
            .limit(1)
        )
        return self.session.scalar(stmt)

    def list_recent(self, limit: int = 10) -> Sequence[NewsletterRun]:
        """Return the newest runs first."""
        stmt = select(NewsletterRun).order_by(NewsletterRun.created_at.desc()).limit(limit)
        return self.session.scalars(stmt).all()

    def next_window(
        self, now: datetime | None = None, *, default_days: int = 7, max_days: int = 14
    ) -> TimeWindow:
        """Compute the window for a new run from the last successful send."""
        last = self.last_sent()
        return compute_window(
            last.sent_at if last else None,
            now or utcnow(),
            default_days=default_days,
            max_days=max_days,
        )

    # ------------------------------------------------------------- commands
    def get_or_create(
        self, window: TimeWindow, *, run_key: str | None = None, mode: str = "production"
    ) -> tuple[NewsletterRun, bool]:
        """Return the run for ``run_key`` (default: the window's ISO week), creating it if needed.

        An existing run keeps its *original* window so that a resumed run
        covers exactly the same period it was generated for.

        Returns:
            ``(run, created)``.
        """
        key = run_key or window.week_id
        existing = self.get_by_week(key)
        if existing is not None:
            return existing, False
        run = NewsletterRun(
            week_id=key,
            mode=mode,
            window_start=window.start,
            window_end=window.end,
            status=RunStatus.PENDING,
            recipients_count=0,
        )
        self.session.add(run)
        self.session.flush()
        return run, True

    def mark_generated(
        self,
        run: NewsletterRun,
        *,
        subject: str,
        html: str,
        text: str,
        data: dict[str, Any],
    ) -> NewsletterRun:
        """Store rendered content and move the run to ``generated``."""
        self._transition(run, RunStatus.GENERATED)
        run.subject = subject
        run.content_html = html
        run.content_text = text
        run.content_json = data
        run.error = None
        self.session.flush()
        return run

    def mark_sending(self, run: NewsletterRun) -> NewsletterRun:
        """Move the run to ``sending`` (also used when resuming)."""
        if not run.content_html:
            raise InvalidRunTransitionError(f"Run {run.week_id} has no rendered content to send.")
        self._transition(run, RunStatus.SENDING)
        run.error = None
        self.session.flush()
        return run

    def mark_sent(self, run: NewsletterRun, sent_at: datetime | None = None) -> NewsletterRun:
        """Finalise a run: record ``sent_at`` and the delivered-recipient count."""
        self._transition(run, RunStatus.SENT)
        run.sent_at = sent_at or utcnow()
        run.recipients_count = DeliveryRepository(self.session).count(run.id, DeliveryStatus.SENT)
        self.session.flush()
        return run

    def mark_failed(self, run: NewsletterRun, error: str) -> NewsletterRun:
        """Record a failure; the run can later be regenerated or resumed."""
        self._transition(run, RunStatus.FAILED)
        run.error = error[:10_000]
        run.recipients_count = DeliveryRepository(self.session).count(run.id, DeliveryStatus.SENT)
        self.session.flush()
        return run

    @staticmethod
    def _transition(run: NewsletterRun, target: RunStatus) -> None:
        if run.status not in _ALLOWED_TRANSITIONS[target]:
            raise InvalidRunTransitionError(
                f"Run {run.week_id}: cannot move from {run.status} to {target}."
            )
        run.status = target


# --------------------------------------------------------------------------- #
# Deliveries
# --------------------------------------------------------------------------- #


class DeliveryRepository:
    """Per-recipient delivery bookkeeping that makes sending idempotent."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def get(self, run_id: int, email: str) -> EmailDelivery | None:
        """Return the delivery row for ``(run_id, email)``, if any."""
        stmt = select(EmailDelivery).where(
            EmailDelivery.run_id == run_id, EmailDelivery.user_email == email.strip().lower()
        )
        return self.session.scalar(stmt)

    def pending_recipients(self, run_id: int) -> Sequence[User]:
        """Active users that have **not** yet successfully received ``run_id``.

        This is the resume set: users with no delivery row, or whose last
        attempt failed. Users with a ``sent`` row are excluded, so re-running
        a crashed job never emails anyone twice.
        """
        already_sent = exists().where(
            and_(
                EmailDelivery.run_id == run_id,
                EmailDelivery.user_email == User.email,
                EmailDelivery.status == DeliveryStatus.SENT,
            )
        )
        stmt = (
            select(User)
            .where(User.is_active.is_(True), ~already_sent)
            .order_by(User.created_at, User.email)
        )
        return self.session.scalars(stmt).all()

    def record_success(
        self, run_id: int, email: str, sent_at: datetime | None = None
    ) -> EmailDelivery:
        """Mark ``(run_id, email)`` as delivered (insert or update)."""
        delivery = self._get_or_new(run_id, email)
        delivery.status = DeliveryStatus.SENT
        delivery.sent_at = sent_at or utcnow()
        delivery.error = None
        delivery.attempts += 1
        self.session.flush()
        return delivery

    def record_failure(self, run_id: int, email: str, error: str) -> EmailDelivery:
        """Record a failed attempt. A row that is already ``sent`` is never downgraded."""
        delivery = self._get_or_new(run_id, email)
        delivery.attempts += 1
        if delivery.status != DeliveryStatus.SENT:
            delivery.status = DeliveryStatus.FAILED
            delivery.error = error[:2_000]
        self.session.flush()
        return delivery

    def count(self, run_id: int, status: DeliveryStatus | None = None) -> int:
        """Count deliveries for a run, optionally filtered by status."""
        stmt = select(func.count()).select_from(EmailDelivery).where(EmailDelivery.run_id == run_id)
        if status is not None:
            stmt = stmt.where(EmailDelivery.status == status)
        return int(self.session.scalar(stmt) or 0)

    def _get_or_new(self, run_id: int, email: str) -> EmailDelivery:
        delivery = self.get(run_id, email)
        if delivery is None:
            delivery = EmailDelivery(
                run_id=run_id,
                user_email=email.strip().lower(),
                status=DeliveryStatus.PENDING,
                attempts=0,
                created_at=utcnow(),
            )
            self.session.add(delivery)
        return delivery


# --------------------------------------------------------------------------- #
# Benchmark snapshots
# --------------------------------------------------------------------------- #


class SnapshotRepository:
    """Weekly leaderboard snapshots for week-over-week rank comparisons."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def save(self, source: str, week_id: str, entries: list[dict[str, Any]]) -> BenchmarkSnapshot:
        """Store (or overwrite) the snapshot for ``source`` in ``week_id``."""
        stmt = select(BenchmarkSnapshot).where(
            BenchmarkSnapshot.source == source, BenchmarkSnapshot.week_id == week_id
        )
        snapshot = self.session.scalar(stmt)
        if snapshot is None:
            snapshot = BenchmarkSnapshot(source=source, week_id=week_id, entries=entries)
            self.session.add(snapshot)
        else:
            snapshot.entries = entries
        snapshot.captured_at = utcnow()
        self.session.flush()
        return snapshot

    def latest_before(self, before_week_id: str) -> dict[str, list[dict[str, Any]]]:
        """Newest earlier-week snapshot of *every* source, as ``{source: entries}``."""
        stmt = (
            select(BenchmarkSnapshot)
            .where(BenchmarkSnapshot.week_id < before_week_id)
            .order_by(BenchmarkSnapshot.source, BenchmarkSnapshot.week_id.desc())
        )
        latest: dict[str, list[dict[str, Any]]] = {}
        for snapshot in self.session.scalars(stmt):
            latest.setdefault(snapshot.source, snapshot.entries)
        return latest

    def previous(self, source: str, before_week_id: str) -> BenchmarkSnapshot | None:
        """Most recent snapshot of ``source`` from an *earlier* week than ``before_week_id``.

        ISO week ids (``YYYY-Www``) sort lexicographically in time order.
        """
        stmt = (
            select(BenchmarkSnapshot)
            .where(BenchmarkSnapshot.source == source, BenchmarkSnapshot.week_id < before_week_id)
            .order_by(BenchmarkSnapshot.week_id.desc())
            .limit(1)
        )
        return self.session.scalar(stmt)
