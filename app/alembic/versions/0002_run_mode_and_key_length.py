"""Add newsletter_runs.mode and widen week_id for test-run keys.

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-09
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("newsletter_runs") as batch:
        batch.alter_column(
            "week_id", existing_type=sa.String(length=10), type_=sa.String(length=32)
        )
        batch.add_column(
            sa.Column("mode", sa.String(length=16), server_default="production", nullable=False)
        )


def downgrade() -> None:
    with op.batch_alter_table("newsletter_runs") as batch:
        batch.drop_column("mode")
        batch.alter_column(
            "week_id", existing_type=sa.String(length=32), type_=sa.String(length=10)
        )
