"""Initial schema: users, newsletter_runs, email_deliveries, benchmark_snapshots.

Revision ID: 0001
Revises:
Create Date: 2026-12-09
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0001"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

JSON_TYPE = sa.JSON().with_variant(postgresql.JSONB(), "postgresql")
RUN_STATUS = sa.Enum("pending", "generated", "sending", "sent", "failed", name="run_status")
DELIVERY_STATUS = sa.Enum("pending", "sent", "failed", name="delivery_status")


def upgrade() -> None:
    op.create_table(
        "users",
        sa.Column("email", sa.String(length=320), nullable=False),
        sa.Column("name", sa.String(length=200), nullable=False),
        sa.Column("is_active", sa.Boolean(), server_default=sa.true(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("email", name=op.f("pk_users")),
    )

    op.create_table(
        "newsletter_runs",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("week_id", sa.String(length=10), nullable=False),
        sa.Column("window_start", sa.DateTime(timezone=True), nullable=False),
        sa.Column("window_end", sa.DateTime(timezone=True), nullable=False),
        sa.Column("status", RUN_STATUS, nullable=False),
        sa.Column("subject", sa.String(length=300), nullable=True),
        sa.Column("sent_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("recipients_count", sa.Integer(), server_default="0", nullable=False),
        sa.Column("content_html", sa.Text(), nullable=True),
        sa.Column("content_text", sa.Text(), nullable=True),
        sa.Column("content_json", JSON_TYPE, nullable=True),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_newsletter_runs")),
        sa.UniqueConstraint("week_id", name=op.f("uq_newsletter_runs_week_id")),
    )
    op.create_index("ix_newsletter_runs_status_sent_at", "newsletter_runs", ["status", "sent_at"])

    op.create_table(
        "email_deliveries",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("run_id", sa.Integer(), nullable=False),
        sa.Column("user_email", sa.String(length=320), nullable=False),
        sa.Column("status", DELIVERY_STATUS, nullable=False),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column("attempts", sa.Integer(), server_default="0", nullable=False),
        sa.Column("sent_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["run_id"],
            ["newsletter_runs.id"],
            name=op.f("fk_email_deliveries_run_id_newsletter_runs"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["user_email"],
            ["users.email"],
            name=op.f("fk_email_deliveries_user_email_users"),
            ondelete="CASCADE",
            onupdate="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_email_deliveries")),
        sa.UniqueConstraint("run_id", "user_email", name="uq_email_deliveries_run_id_user_email"),
    )
    op.create_index("ix_email_deliveries_user_email", "email_deliveries", ["user_email"])

    op.create_table(
        "benchmark_snapshots",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("source", sa.String(length=64), nullable=False),
        sa.Column("week_id", sa.String(length=10), nullable=False),
        sa.Column("captured_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("entries", JSON_TYPE, nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_benchmark_snapshots")),
        sa.UniqueConstraint("source", "week_id", name="uq_benchmark_snapshots_source_week_id"),
    )
    op.create_index(
        "ix_benchmark_snapshots_source_captured_at",
        "benchmark_snapshots",
        ["source", "captured_at"],
    )


def downgrade() -> None:
    op.drop_index("ix_benchmark_snapshots_source_captured_at", table_name="benchmark_snapshots")
    op.drop_table("benchmark_snapshots")
    op.drop_index("ix_email_deliveries_user_email", table_name="email_deliveries")
    op.drop_table("email_deliveries")
    op.drop_index("ix_newsletter_runs_status_sent_at", table_name="newsletter_runs")
    op.drop_table("newsletter_runs")
    op.drop_table("users")
    RUN_STATUS.drop(op.get_bind(), checkfirst=True)
    DELIVERY_STATUS.drop(op.get_bind(), checkfirst=True)
