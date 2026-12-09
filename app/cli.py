"""Command-line interface.

Examples::

    python -m app.cli init-db
    python -m app.cli add-user --name "Ravi" --email ravi@example.com
    python -m app.cli list-users --active-only
    python -m app.cli deactivate-user --email ravi@example.com
    python -m app.cli runs
    python -m app.cli collect --only papers
    python -m app.cli run --dry-run
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from app.collectors.base import Category
from app.config import AppMode, get_settings
from app.db import migrate
from app.db.repositories import (
    InvalidEmailError,
    InvalidNameError,
    RepositoryError,
    RunRepository,
    SnapshotRepository,
    UserAlreadyExistsError,
    UserNotFoundError,
    UserRepository,
)
from app.db.session import session_scope
from app.db.types import utcnow
from app.db.window import compute_window
from app.email.unsubscribe import verify_token
from app.logging_config import configure_logging

app = typer.Typer(
    name="ai-trend-monitor",
    help="AI Trend Monitor: weekly multi-agent AI newsletter.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()
err_console = Console(stderr=True)

EmailOpt = Annotated[str, typer.Option("--email", "-e", help="Subscriber email address.")]


def _fail(message: str, code: int = 1) -> typer.Exit:
    err_console.print(f"[bold red]Error:[/] {message}")
    return typer.Exit(code)


@app.callback()
def _main(
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Debug logging.")] = False,
) -> None:
    """Configure logging before any command runs."""
    settings = get_settings()
    configure_logging("DEBUG" if verbose else settings.log_level, settings.log_json)


# --------------------------------------------------------------------------- #
# Database
# --------------------------------------------------------------------------- #


@app.command("init-db")
def init_db() -> None:
    """Create or upgrade the database schema (alembic upgrade head)."""
    migrate.upgrade()
    console.print("[green]Database is up to date.[/]")


@app.command("seed")
def seed() -> None:
    """Insert the two sample subscribers (idempotent)."""
    from app.seed import seed_users

    with session_scope() as session:
        created = seed_users(session)
    console.print(f"[green]Seeded {len(created)} user(s).[/]" if created else "Nothing to seed.")


# --------------------------------------------------------------------------- #
# Users
# --------------------------------------------------------------------------- #


@app.command("add-user")
def add_user(
    name: Annotated[str, typer.Option("--name", "-n", help="Display name for the greeting.")],
    email: EmailOpt,
    reactivate: Annotated[
        bool, typer.Option(help="Re-subscribe the address if it was deactivated.")
    ] = True,
) -> None:
    """Subscribe a new user."""
    try:
        with session_scope() as session:
            user = UserRepository(session).add(email=email, name=name, reactivate=reactivate)
            label = f"{user.name} <{user.email}>"
    except (InvalidEmailError, InvalidNameError, UserAlreadyExistsError) as exc:
        raise _fail(str(exc)) from exc
    console.print(f"[green]Subscribed[/] {label}")


@app.command("list-users")
def list_users(
    active_only: Annotated[bool, typer.Option(help="Hide unsubscribed users.")] = False,
) -> None:
    """List subscribers."""
    with session_scope() as session:
        users = UserRepository(session).list(active_only=active_only)
        table = Table("Email", "Name", "Active", "Subscribed (UTC)")
        for u in users:
            table.add_row(
                u.email,
                u.name,
                "[green]yes[/]" if u.is_active else "[red]no[/]",
                u.created_at.strftime("%Y-%m-%d %H:%M"),
            )
    console.print(table)
    console.print(f"{len(users)} user(s)")


@app.command("deactivate-user")
def deactivate_user(email: EmailOpt) -> None:
    """Unsubscribe a user (keeps their history)."""
    _set_active(email, active=False)


@app.command("activate-user")
def activate_user(email: EmailOpt) -> None:
    """Re-subscribe a previously deactivated user."""
    _set_active(email, active=True)


def _set_active(email: str, *, active: bool) -> None:
    try:
        with session_scope() as session:
            user = UserRepository(session).set_active(email, active)
            address = user.email
    except UserNotFoundError as exc:
        raise _fail(str(exc)) from exc
    console.print(f"[green]{'Activated' if active else 'Deactivated'}[/] {address}")


# --------------------------------------------------------------------------- #
# Runs
# --------------------------------------------------------------------------- #


@app.command("runs")
def runs(limit: Annotated[int, typer.Option(help="How many runs to show.")] = 10) -> None:
    """Show recent newsletter runs and the window the next run will cover."""
    settings = get_settings()
    try:
        with session_scope() as session:
            repo = RunRepository(session)
            table = Table("Week", "Status", "Window (UTC)", "Sent at (UTC)", "Recipients")
            for r in repo.list_recent(limit):
                table.add_row(
                    r.week_id,
                    str(r.status),
                    f"{r.window_start:%Y-%m-%d %H:%M} -> {r.window_end:%Y-%m-%d %H:%M}",
                    f"{r.sent_at:%Y-%m-%d %H:%M}" if r.sent_at else "-",
                    str(r.recipients_count),
                )
            window = repo.next_window(
                default_days=settings.default_window_days, max_days=settings.max_window_days
            )
    except RepositoryError as exc:
        raise _fail(str(exc)) from exc
    console.print(table)
    console.print(
        f"Next run ({window.week_id}) covers {window.start:%Y-%m-%d %H:%M} -> "
        f"{window.end:%Y-%m-%d %H:%M} UTC ({window.days:.1f} days)"
    )


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #


@app.command("run")
def run(
    dry_run: Annotated[bool, typer.Option(help="Render out/preview.html, send nothing.")] = False,
    mode: Annotated[AppMode | None, typer.Option(help="Override APP_MODE.")] = None,
    model: Annotated[str | None, typer.Option(help="Override OLLAMA_MODEL.")] = None,
) -> None:
    """Run the full agent pipeline once (same as ``python -m app.main``)."""
    from app.main import main as pipeline_main

    argv = ["--dry-run"] if dry_run else []
    argv += ["--mode", mode.value] if mode else []
    argv += ["--model", model] if model else []
    raise typer.Exit(pipeline_main(argv))


@app.command("schedule")
def schedule(
    run_now: Annotated[bool, typer.Option(help="Also run once immediately on start.")] = False,
) -> None:
    """Run the pipeline on a local cron (fallback for GitHub Actions)."""
    from app.scheduler import main as scheduler_main

    raise typer.Exit(scheduler_main(["--run-now"] if run_now else []))


@app.command("unsubscribe")
def unsubscribe(
    email: EmailOpt,
    token: Annotated[str, typer.Option(help="Token from the unsubscribe link.")],
) -> None:
    """Deactivate a user after verifying their unsubscribe-link token."""
    settings = get_settings()
    if not verify_token(email, token, settings.unsubscribe_secret.get_secret_value()):
        raise _fail("Invalid unsubscribe token.")
    _set_active(email, active=False)


# --------------------------------------------------------------------------- #
# Collectors
# --------------------------------------------------------------------------- #


@app.command("collect")
def collect(
    only: Annotated[
        list[Category] | None,
        typer.Option("--only", "-o", help="Run only these sections (repeatable)."),
    ] = None,
    days: Annotated[
        int | None, typer.Option(help="Override the window: look back N days from now.")
    ] = None,
    output: Annotated[
        Path | None, typer.Option(help="JSON output path (default: out/collected.json).")
    ] = None,
    save_snapshots: Annotated[
        bool, typer.Option(help="Persist leaderboard snapshots (normally done by the weekly run).")
    ] = False,
) -> None:
    """Run collectors for the next window and dump the raw items as JSON."""
    from app.collectors.runner import collect_all

    settings = get_settings()
    with session_scope() as session:
        if days:
            window = compute_window(None, utcnow(), default_days=days, max_days=days)
        else:
            window = RunRepository(session).next_window(
                default_days=settings.default_window_days, max_days=settings.max_window_days
            )
        previous = SnapshotRepository(session).latest_before(window.week_id)

    console.print(
        f"Collecting {window.start:%Y-%m-%d %H:%M} -> {window.end:%Y-%m-%d %H:%M} UTC "
        f"({window.days:.1f} days)…"
    )
    results = asyncio.run(
        collect_all(window, settings, previous_snapshots=previous, categories=only)
    )

    table = Table("Collector", "Items", "Sources OK", "Errors", "Seconds")
    for r in results:
        table.add_row(
            r.collector,
            str(len(r.items)),
            str(len(r.sources_ok)),
            f"[red]{len(r.errors)}[/]" if r.errors else "0",
            f"{r.duration_s:.1f}",
        )
    console.print(table)
    for r in results:
        for err in r.errors:
            console.print(f"  [yellow]![/] {r.collector}: {err}")

    path = output or settings.output_dir / "collected.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "window": {"start": window.start.isoformat(), "end": window.end.isoformat()},
        "results": [
            {
                "collector": r.collector,
                "errors": r.errors,
                "sources_ok": r.sources_ok,
                "items": [i.model_dump(mode="json") for i in r.items],
            }
            for r in results
        ],
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    console.print(f"Wrote {path}")

    if save_snapshots:
        with session_scope() as session:
            snapshots = SnapshotRepository(session)
            for r in results:
                for source, entries in r.snapshots.items():
                    snapshots.save(source, window.week_id, entries)
        console.print("[green]Saved leaderboard snapshots.[/]")


if __name__ == "__main__":
    app()
