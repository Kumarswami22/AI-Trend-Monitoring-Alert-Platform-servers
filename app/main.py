"""Pipeline entry point.

    python -m app.main                 # run with settings from env/.env
    python -m app.main --dry-run       # render out/preview.html, send nothing
    python -m app.main --mode production

Exit code 0 on success (sent / dry run / already sent), 1 on failure.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from dataclasses import dataclass, field
from typing import Any

import structlog

from app.agents.embeddings import load_similarity
from app.agents.graph import build_graph
from app.agents.state import Deps
from app.collectors import build_http_client, default_collectors
from app.config import AppMode, Settings, get_settings
from app.db import migrate
from app.db.session import get_session_factory
from app.email.sender import build_sender
from app.llm import LLMError, build_llm
from app.logging_config import configure_logging

log = structlog.get_logger(__name__)
OK_STATUSES = frozenset({"sent", "dry_run", "skipped"})


@dataclass
class PipelineResult:
    """Summary of one pipeline run."""

    status: str
    run_key: str = ""
    subject: str = ""
    preview_path: str = ""
    sent: int = 0
    failed: int = 0
    error: str | None = None
    qc_issues: list[str] = field(default_factory=list)
    collector_errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """Whether the run achieved its goal."""
        return self.status in OK_STATUSES


async def run_pipeline(settings: Settings, *, dry_run: bool = False) -> PipelineResult:
    """Build real dependencies and run the graph once."""
    llm = build_llm(settings)
    try:
        await llm.check()
    except LLMError as exc:
        # Keep going: summaries degrade to source excerpts and the email says so.
        log.error("llm_unavailable", error=str(exc))
    try:
        async with build_http_client(settings) as http:
            deps = Deps(
                settings=settings,
                llm=llm,
                http=http,
                session_factory=get_session_factory(),
                sender_factory=lambda: build_sender(settings),
                collectors=default_collectors(),
                similarity=load_similarity(settings.use_embeddings, settings.embedding_model),
            )
            final: dict[str, Any] = await build_graph(deps).ainvoke(
                {"dry_run": dry_run}, config={"recursion_limit": 60}
            )
    finally:
        await llm.aclose()

    rendered = final.get("rendered")
    return PipelineResult(
        status=final.get("status", "unknown"),
        run_key=final.get("run_key", ""),
        subject=rendered.subject if rendered else "",
        preview_path=final.get("preview_path", ""),
        sent=final.get("sent", 0),
        failed=final.get("failed", 0),
        error=final.get("error"),
        qc_issues=final.get("qc_issues", []),
        collector_errors=final.get("collector_errors", []),
    )


def main(argv: list[str] | None = None) -> int:
    """CLI wrapper around :func:`run_pipeline`."""
    parser = argparse.ArgumentParser(description="Generate and send the AI newsletter.")
    parser.add_argument("--dry-run", action="store_true", help="Render out/preview.html only.")
    parser.add_argument("--mode", choices=[m.value for m in AppMode], help="Override APP_MODE.")
    parser.add_argument("--model", help="Override OLLAMA_MODEL.")
    args = parser.parse_args(argv)

    overrides: dict[str, Any] = {}
    if args.mode:
        overrides["app_mode"] = AppMode(args.mode)
    if args.model:
        overrides["ollama_model"] = args.model
    settings = get_settings().model_copy(update=overrides)
    configure_logging(settings.log_level, settings.log_json)

    migrate.upgrade(settings.database_url)
    result = asyncio.run(run_pipeline(settings, dry_run=args.dry_run))

    log.info(
        "pipeline_finished",
        status=result.status,
        run_key=result.run_key,
        subject=result.subject,
        sent=result.sent,
        failed=result.failed,
        error=result.error,
        preview=result.preview_path,
        collector_errors=len(result.collector_errors),
    )
    # Machine-readable outcome for CI (e.g. marking today's issue as sent).
    settings.output_dir.mkdir(parents=True, exist_ok=True)
    (settings.output_dir / "result.json").write_text(
        json.dumps(
            {"status": result.status, "run_key": result.run_key, "mode": str(settings.app_mode)}
        ),
        encoding="utf-8",
    )
    return 0 if result.ok else 1


if __name__ == "__main__":
    sys.exit(main())
