"""Seed the database with sample subscribers.

Run with ``python -m app.seed`` or ``python -m app.cli seed``. Safe to run
repeatedly: existing users are left untouched.
"""

from __future__ import annotations

from sqlalchemy.orm import Session

from app.db.repositories import UserAlreadyExistsError, UserRepository
from app.db.session import session_scope

SAMPLE_USERS: tuple[tuple[str, str], ...] = (
    ("Ravi Kumar", "ravi@example.com"),
    ("Priya Sharma", "priya@example.com"),
)


def seed_users(session: Session) -> list[str]:
    """Insert the sample users that are missing; return the emails created."""
    repo = UserRepository(session)
    created: list[str] = []
    for name, email in SAMPLE_USERS:
        try:
            repo.add(email=email, name=name)
        except UserAlreadyExistsError:
            continue
        created.append(email)
    return created


def main() -> None:
    """Entry point for ``python -m app.seed``."""
    with session_scope() as session:
        created = seed_users(session)
    if created:
        print(f"Seeded {len(created)} user(s): {', '.join(created)}")
    else:
        print("Sample users already present; nothing to do.")


if __name__ == "__main__":
    main()
