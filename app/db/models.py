"""SQLAlchemy 2.x ORM models.

Tables
------
``users``             subscribers (email is the primary key, always lower-case)
``newsletter_runs``   one row per ISO week; tracks status and ``sent_at``
``email_deliveries``  one row per (run, user); the UNIQUE pair makes retries safe
``benchmark_snapshots`` leaderboard snapshots used to detect week-over-week moves
"""

from __future__ import annotations

import enum
from datetime import datetime
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    Enum,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    String,
    Text,
    UniqueConstraint,
    true,
)
from sqlalchemy.dialects import postgresql
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship, validates

from app.db.types import UTCDateTime, utcnow

# Deterministic constraint names so Alembic migrations are portable.
NAMING_CONVENTION = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}

# JSONB on PostgreSQL, plain JSON elsewhere.
JSONType = JSON().with_variant(postgresql.JSONB(), "postgresql")


class Base(DeclarativeBase):
    """Declarative base with a shared naming convention."""

    metadata = MetaData(naming_convention=NAMING_CONVENTION)


class RunStatus(enum.StrEnum):
    """Lifecycle of a weekly newsletter run."""

    PENDING = "pending"
    GENERATED = "generated"
    SENDING = "sending"
    SENT = "sent"
    FAILED = "failed"


class DeliveryStatus(enum.StrEnum):
    """Outcome of sending a run to a single user."""

    PENDING = "pending"
    SENT = "sent"
    FAILED = "failed"


def _enum_values(enum_cls: type[enum.Enum]) -> list[str]:
    """Persist enum *values* (``"sent"``) rather than member names (``"SENT"``)."""
    return [str(member.value) for member in enum_cls]


class User(Base):
    """A newsletter subscriber."""

    __tablename__ = "users"

    email: Mapped[str] = mapped_column(String(320), primary_key=True)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    is_active: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True, server_default=true()
    )
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utcnow)

    deliveries: Mapped[list[EmailDelivery]] = relationship(back_populates="user")

    @validates("email")
    def _lowercase_email(self, _key: str, value: str) -> str:
        """Store emails trimmed and lower-cased so lookups are case-insensitive."""
        return value.strip().lower()

    def __repr__(self) -> str:
        return f"User(email={self.email!r}, active={self.is_active})"


class NewsletterRun(Base):
    """A single weekly newsletter generation + send cycle."""

    __tablename__ = "newsletter_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    #: ISO week (``2026-W50``) in production; ``test-YYYYMMDDHHMM`` for test runs.
    week_id: Mapped[str] = mapped_column(String(32), unique=True, nullable=False)
    mode: Mapped[str] = mapped_column(
        String(16), nullable=False, default="production", server_default="production"
    )
    window_start: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False)
    window_end: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False)
    status: Mapped[RunStatus] = mapped_column(
        Enum(RunStatus, name="run_status", values_callable=_enum_values, validate_strings=True),
        nullable=False,
        default=RunStatus.PENDING,
    )
    subject: Mapped[str | None] = mapped_column(String(300))
    sent_at: Mapped[datetime | None] = mapped_column(UTCDateTime())
    recipients_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default="0"
    )
    content_html: Mapped[str | None] = mapped_column(Text)
    content_text: Mapped[str | None] = mapped_column(Text)
    content_json: Mapped[dict[str, Any] | None] = mapped_column(JSONType)
    error: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), nullable=False, default=utcnow, onupdate=utcnow
    )

    deliveries: Mapped[list[EmailDelivery]] = relationship(
        back_populates="run", cascade="all, delete-orphan"
    )

    __table_args__ = (Index("ix_newsletter_runs_status_sent_at", "status", "sent_at"),)

    def __repr__(self) -> str:
        return f"NewsletterRun(id={self.id}, week_id={self.week_id!r}, status={self.status})"


class EmailDelivery(Base):
    """The delivery record of one run to one user."""

    __tablename__ = "email_deliveries"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[int] = mapped_column(
        ForeignKey("newsletter_runs.id", ondelete="CASCADE"), nullable=False
    )
    user_email: Mapped[str] = mapped_column(
        ForeignKey("users.email", ondelete="CASCADE", onupdate="CASCADE"), nullable=False
    )
    status: Mapped[DeliveryStatus] = mapped_column(
        Enum(
            DeliveryStatus,
            name="delivery_status",
            values_callable=_enum_values,
            validate_strings=True,
        ),
        nullable=False,
        default=DeliveryStatus.PENDING,
    )
    error: Mapped[str | None] = mapped_column(Text)
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    sent_at: Mapped[datetime | None] = mapped_column(UTCDateTime())
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utcnow)

    run: Mapped[NewsletterRun] = relationship(back_populates="deliveries")
    user: Mapped[User] = relationship(back_populates="deliveries")

    __table_args__ = (
        UniqueConstraint("run_id", "user_email", name="uq_email_deliveries_run_id_user_email"),
        Index("ix_email_deliveries_user_email", "user_email"),
    )

    def __repr__(self) -> str:
        return (
            f"EmailDelivery(run_id={self.run_id}, user_email={self.user_email!r}, "
            f"status={self.status})"
        )


class BenchmarkSnapshot(Base):
    """A point-in-time copy of a leaderboard, used to compute rank changes."""

    __tablename__ = "benchmark_snapshots"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    source: Mapped[str] = mapped_column(String(64), nullable=False)
    week_id: Mapped[str] = mapped_column(String(10), nullable=False)
    captured_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utcnow)
    entries: Mapped[list[dict[str, Any]]] = mapped_column(JSONType, nullable=False)

    __table_args__ = (
        UniqueConstraint("source", "week_id", name="uq_benchmark_snapshots_source_week_id"),
        Index("ix_benchmark_snapshots_source_captured_at", "source", "captured_at"),
    )
