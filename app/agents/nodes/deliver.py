"""``finalize_content``, ``send_emails`` and ``fail_run`` nodes.

Sending is idempotent and resumable: each recipient's outcome is committed to
``email_deliveries`` right after the SMTP/API call, and only users without a
successful delivery are (re)tried, so a crash mid-batch never double-sends.
"""

from __future__ import annotations

import json
from typing import Any

import structlog

from app.agents.digest import Digest
from app.agents.state import Deps, GraphState
from app.config import AppMode
from app.db.repositories import DeliveryRepository, RunRepository, SnapshotRepository
from app.email.render import render_email
from app.email.sender import OutgoingEmail, SendError
from app.email.unsubscribe import unsubscribe_link

log = structlog.get_logger(__name__)


def make_finalize_content(deps: Deps) -> Any:
    """Write preview files; for real runs store content + leaderboard snapshots."""

    async def finalize_content(state: GraphState) -> dict[str, Any]:
        out = deps.settings.output_dir
        out.mkdir(parents=True, exist_ok=True)
        rendered = state["rendered"]
        digest: Digest = state["digest"]
        (out / "preview.html").write_text(rendered.html, encoding="utf-8")
        (out / "preview.txt").write_text(
            f"Subject: {rendered.subject}\n\n{rendered.text}", encoding="utf-8"
        )
        (out / "digest.json").write_text(
            json.dumps(digest.model_dump(mode="json"), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        update: dict[str, Any] = {"preview_path": str(out / "preview.html")}
        if state.get("dry_run"):
            log.info("dry_run_complete", preview=update["preview_path"], subject=rendered.subject)
            return {**update, "status": "dry_run"}

        with deps.session_factory.begin() as session:
            run = RunRepository(session).get(state["run_id"])  # type: ignore[arg-type]
            assert run is not None
            RunRepository(session).mark_generated(
                run,
                subject=rendered.subject,
                html=rendered.html,
                text=rendered.text,
                data=digest.model_dump(mode="json"),
            )
            snapshots = SnapshotRepository(session)
            for source, entries in (state.get("snapshots") or {}).items():
                snapshots.save(source, state["window"].week_id, entries)
        return update

    return finalize_content


def make_send_emails(deps: Deps) -> Any:
    """Deliver to every pending recipient, recording each outcome immediately."""

    async def send_emails(state: GraphState) -> dict[str, Any]:
        settings = deps.settings
        run_id: int = state["run_id"]  # type: ignore[assignment]
        digest: Digest = state["digest"]

        with deps.session_factory.begin() as session:
            runs = RunRepository(session)
            run = runs.get(run_id)
            assert run is not None
            runs.mark_sending(run)
            pending = [
                (u.email, u.name) for u in DeliveryRepository(session).pending_recipients(run_id)
            ]

        if digest.mode == AppMode.TESTING:
            allowed = {email for _, email in settings.test_recipient_list}
            if not allowed:
                return _fail(
                    deps, run_id, "testing mode but TEST_RECIPIENTS/RECEIVER_EMAIL is empty"
                )
            pending = [(e, n) for e, n in pending if e in allowed]

        sent = permanent = transient = 0
        try:
            async with deps.sender_factory() as sender:
                for email, name in pending:
                    link = unsubscribe_link(settings, email)
                    rendered = render_email(
                        digest,
                        settings,
                        recipient_name=name,
                        unsubscribe_link=link,
                        sent_at=deps.clock(),
                    )
                    message = OutgoingEmail(
                        to_email=email,
                        to_name=name,
                        subject=rendered.subject,
                        html=rendered.html,
                        text=rendered.text,
                        headers={"List-Unsubscribe": f"<{link}>"},
                    )
                    try:
                        await sender.send(message)
                    except SendError as exc:
                        with deps.session_factory.begin() as session:
                            DeliveryRepository(session).record_failure(run_id, email, str(exc))
                        permanent += exc.permanent
                        transient += not exc.permanent
                        log.warning(
                            "send_failed", to=email, permanent=exc.permanent, error=str(exc)
                        )
                        continue
                    with deps.session_factory.begin() as session:
                        DeliveryRepository(session).record_success(run_id, email, deps.clock())
                    sent += 1
                    log.info("sent", to=email)
        except SendError as exc:  # could not even connect / log in
            return _fail(deps, run_id, f"email provider unavailable: {exc}", sent=sent)

        with deps.session_factory.begin() as session:
            runs = RunRepository(session)
            run = runs.get(run_id)
            assert run is not None
            if transient:
                runs.mark_failed(run, f"{transient} transient delivery failure(s); re-run to retry")
                status = "failed"
            else:
                runs.mark_sent(run, deps.clock())
                status = "sent"
            total = run.recipients_count
        log.info(
            "send_complete",
            status=status,
            sent_now=sent,
            delivered_total=total,
            permanent_failures=permanent,
            transient_failures=transient,
        )
        return {
            "status": status,
            "sent": sent,
            "failed": permanent + transient,
            "recipients": len(pending),
            "error": None if status == "sent" else "some deliveries failed",
        }

    return send_emails


def _fail(deps: Deps, run_id: int | None, error: str, **extra: Any) -> dict[str, Any]:
    log.error("run_failed", error=error)
    if run_id is not None:
        with deps.session_factory.begin() as session:
            runs = RunRepository(session)
            run = runs.get(run_id)
            if run is not None and str(run.status) != "sent":
                runs.mark_failed(run, error)
    return {"status": "failed", "error": error, **extra}


def make_fail_run(deps: Deps) -> Any:
    """Terminal failure node (e.g. QC could not be satisfied)."""

    async def fail_run(state: GraphState) -> dict[str, Any]:
        reasons = state.get("qc_fatal") or state.get("qc_issues") or ["unknown error"]
        run_id = None if state.get("dry_run") else state.get("run_id")
        return _fail(deps, run_id, "quality check failed: " + "; ".join(reasons[:5]))

    return fail_run
