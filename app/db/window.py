"""Pure helpers for the newsletter's time window and ISO-week identifiers.

Kept free of I/O so the rules are trivially unit-testable:

* ``window_start`` = ``sent_at`` of the most recent *sent* run.
* With no sent run (first ever run), fall back to the last ``default_days``.
* A stale ``sent_at`` (e.g. the job was paused for months) is clamped to
  ``max_days`` so one email never tries to cover a quarter's worth of news.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta


def iso_week_id(moment: datetime) -> str:
    """Return the ISO-8601 week id of ``moment`` in UTC, e.g. ``"2026-W50"``."""
    year, week, _ = moment.astimezone(UTC).isocalendar()
    return f"{year}-W{week:02d}"


@dataclass(frozen=True, slots=True)
class TimeWindow:
    """A half-open ``[start, end)`` UTC interval that a run collects data for."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        if self.start.tzinfo is None or self.end.tzinfo is None:
            raise ValueError("TimeWindow bounds must be timezone-aware.")
        if self.start >= self.end:
            raise ValueError(f"Window start {self.start} must be before end {self.end}.")

    @property
    def week_id(self) -> str:
        """ISO week of the window end, i.e. the week the newsletter is sent in."""
        return iso_week_id(self.end)

    @property
    def days(self) -> float:
        """Window length in (fractional) days."""
        return (self.end - self.start).total_seconds() / 86_400

    def contains(self, moment: datetime) -> bool:
        """Whether ``moment`` falls inside the window."""
        return self.start <= moment < self.end


def compute_window(
    last_sent_at: datetime | None,
    now: datetime,
    *,
    default_days: int = 7,
    max_days: int = 14,
) -> TimeWindow:
    """Compute the collection window for a new run.

    Args:
        last_sent_at: ``sent_at`` of the most recent run with status ``sent``,
            or ``None`` if nothing has ever been sent.
        now: Current time (aware). Becomes the window end.
        default_days: Lookback when there is no usable previous send.
        max_days: Upper bound on the window length.

    Returns:
        The ``[start, now)`` window.
    """
    if now.tzinfo is None:
        raise ValueError("`now` must be timezone-aware.")
    if max_days < default_days:
        raise ValueError("max_days must be >= default_days.")
    now = now.astimezone(UTC)

    if last_sent_at is None or last_sent_at.astimezone(UTC) >= now:
        # First run, or clock skew put the last send in the future.
        start = now - timedelta(days=default_days)
    else:
        start = max(last_sent_at.astimezone(UTC), now - timedelta(days=max_days))

    return TimeWindow(start=start, end=now)
