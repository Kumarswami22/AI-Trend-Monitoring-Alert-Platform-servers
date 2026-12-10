"""End-to-end graph tests with fake LLM, sender and collectors (no network)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from pydantic import SecretStr
from sqlalchemy import Engine, func, select
from sqlalchemy.orm import Session, sessionmaker

from app.agents.digest import EditorOutput, EditorPick, ItemSummary, SectionSummaries
from app.agents.graph import COLLECTOR_NODES, build_graph, route_after_context
from app.agents.nodes.quality import route_after_qc
from app.agents.state import Deps, Route
from app.collectors.base import Category, Collector
from app.collectors.http import HttpClient
from app.config import AppMode, IssuePeriod, Settings
from app.db.models import DeliveryStatus, EmailDelivery, NewsletterRun, RunStatus
from app.db.repositories import DeliveryRepository, RunRepository, UserRepository
from app.email.sender import SendError
from tests.fakes import (
    FakeLLM,
    FakeSender,
    StaticCollector,
    distinct_why,
    item_labels,
    make_items,
    static_collectors,
)

NOW = datetime(2026, 12, 13, 9, 0, tzinfo=UTC)
TESTER = "tester@example.com"


@pytest.fixture
def factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, expire_on_commit=False)


def make_settings(tmp_path: Path, mode: AppMode = AppMode.TESTING, **kw: Any) -> Settings:
    values: dict[str, Any] = {
        "app_mode": mode,
        "test_recipients": f"Test User <{TESTER}>",
        "output_dir": tmp_path / "out",
        "public_base_url": "https://news.example.com",
        "unsubscribe_secret": SecretStr("s3cret"),
        **kw,
    }
    return Settings(**values)


async def run_graph(
    settings: Settings,
    factory: sessionmaker[Session],
    http: HttpClient,
    *,
    llm: FakeLLM | None = None,
    sender: FakeSender | None = None,
    collectors: dict[Category, Collector] | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    deps = Deps(
        settings=settings,
        llm=llm or FakeLLM(),
        http=http,
        session_factory=factory,
        sender_factory=lambda: sender or FakeSender(),
        collectors=collectors or static_collectors(),
        clock=lambda: NOW,
    )
    result: dict[str, Any] = await build_graph(deps).ainvoke(
        {"dry_run": dry_run}, config={"recursion_limit": 60}
    )
    return result


def count_runs(factory: sessionmaker[Session]) -> int:
    with factory() as s:
        return int(s.scalar(select(func.count()).select_from(NewsletterRun)) or 0)


# --------------------------------------------------------------------------- #
# Routing functions
# --------------------------------------------------------------------------- #


class TestRouting:
    def test_route_after_context(self) -> None:
        assert route_after_context({"route": Route.GENERATE}) == COLLECTOR_NODES
        assert route_after_context({"route": Route.RESUME}) == "send_emails"
        assert route_after_context({"route": Route.SKIP}) == "__end__"

    @pytest.mark.parametrize(
        ("state", "expected"),
        [
            ({"qc_passed": True, "qc_attempts": 1}, "pass"),
            ({"qc_fatal": ["too few sections"], "qc_attempts": 1}, "fail"),
            ({"qc_passed": False, "qc_attempts": 1}, "retry"),
            ({"qc_passed": False, "qc_attempts": 2}, "retry"),
            ({"qc_passed": False, "qc_attempts": 3}, "fallback"),
            ({"qc_passed": False, "qc_attempts": 4, "fallback_applied": True}, "fail"),
        ],
    )
    def test_route_after_qc(self, state: dict[str, Any], expected: str) -> None:
        assert route_after_qc(state, max_retries=2) == expected  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# Generation
# --------------------------------------------------------------------------- #


class TestGeneration:
    async def test_dry_run_renders_preview_and_writes_nothing_to_db(
        self, tmp_path: Path, factory: sessionmaker[Session], http: HttpClient
    ) -> None:
        settings = make_settings(tmp_path)
        llm = FakeLLM()
        result = await run_graph(settings, factory, http, llm=llm, dry_run=True)

        assert result["status"] == "dry_run"
        assert result["qc_attempts"] == 1
        assert count_runs(factory) == 0
        preview = (tmp_path / "out" / "preview.html").read_text(encoding="utf-8")
        assert "Hi there," in preview
        for header in ("Top Stories", "Trending Repos", "Research Papers", "New Startups"):
            assert header in preview
        assert (tmp_path / "out" / "digest.json").exists()

        digest = result["digest"]
        assert all(i.llm_summarized for i in digest.items())
        assert llm.count("SectionSummaries") == 5
        assert llm.count("EditorOutput") == 1
        # Editor picked items 1-3 (possibly same section); code enforces distinct sections.
        categories = [digest.item(p.item_id).category for p in digest.top_picks]
        assert len(categories) == 3
        assert len(set(categories)) == 3
        assert result["rendered"].subject.startswith("[TEST] AI Daily: ")
        assert result["rendered"].subject.endswith("| Dec 13, 2026")

    async def test_qc_retry_resummarizes_only_flagged_items(
        self, tmp_path: Path, factory: sessionmaker[Session], http: HttpClient
    ) -> None:
        def summarize(prompt: str, n: int, call_no: int) -> SectionSummaries:
            labels = item_labels(prompt)
            bad = call_no == 1  # the first section's first answer hallucinates a number
            return SectionSummaries(
                items=[
                    ItemSummary(
                        id=label,
                        summary=(
                            "It has 950 users and see example.com."
                            if bad and label == "1"
                            else f"Grounded summary {label}."
                        ),
                        why_it_matters=distinct_why(label, call_no),
                    )
                    for label in labels
                ]
            )

        llm = FakeLLM(summarize=summarize)
        result = await run_graph(make_settings(tmp_path), factory, http, llm=llm, dry_run=True)

        assert result["status"] == "dry_run"
        assert result["qc_attempts"] == 2
        assert llm.count("SectionSummaries") == 6  # 5 sections + 1 retry for one item
        retry_prompt = [p for name, p in llm.calls if name == "SectionSummaries"][-1]
        assert len(item_labels(retry_prompt)) == 1
        assert "950" in retry_prompt
        assert "fix these problems" in retry_prompt
        assert "950" not in result["rendered"].html

    async def test_persistent_hallucination_falls_back_to_source_text(
        self, tmp_path: Path, factory: sessionmaker[Session], http: HttpClient
    ) -> None:
        # The model invents the same number on every attempt.
        def always_numbers(prompt: str, n: int, call_no: int) -> SectionSummaries:
            return SectionSummaries(
                items=[
                    ItemSummary(
                        id=label,
                        summary="It reached 123456 users overnight.",
                        why_it_matters=distinct_why(label, call_no),
                    )
                    for label in item_labels(prompt)
                ]
            )

        settings = make_settings(tmp_path, qc_max_retries=1)
        llm = FakeLLM(summarize=always_numbers)
        result = await run_graph(settings, factory, http, llm=llm, dry_run=True)

        assert result["status"] == "dry_run"
        assert result["fallback_applied"] is True
        digest = result["digest"]
        assert not any(i.llm_summarized for i in digest.items())
        assert all("123456" not in i.summary for i in digest.items())
        assert digest.items()[0].summary.startswith("The ")  # extractive source text
        assert "123456" not in result["rendered"].html

    async def test_too_few_sections_fails_run(
        self, tmp_path: Path, factory: sessionmaker[Session], http: HttpClient
    ) -> None:
        collectors = static_collectors((Category.NEWS, Category.PAPERS))
        result = await run_graph(
            make_settings(tmp_path), factory, http, collectors=collectors, dry_run=False
        )
        assert result["status"] == "failed"
        assert "only 2 section(s)" in result["error"]
        with factory() as s:
            run = s.scalars(select(NewsletterRun)).one()
            assert run.status is RunStatus.FAILED

    async def test_llm_down_degrades_to_excerpts_and_says_so(
        self, tmp_path: Path, factory: sessionmaker[Session], http: HttpClient
    ) -> None:
        result = await run_graph(
            make_settings(tmp_path), factory, http, llm=FakeLLM(fail=True), dry_run=True
        )
        assert result["status"] == "dry_run"
        digest = result["digest"]
        assert digest.llm_ok is False
        assert digest.intro.startswith("This issue covers")
        assert len(digest.top_picks) == 3
        assert "language model was unavailable" in result["rendered"].html

    async def test_editor_bad_ids_are_ignored_and_topped_up(
        self, tmp_path: Path, factory: sessionmaker[Session], http: HttpClient
    ) -> None:
        def editor(prompt: str) -> EditorOutput:
            return EditorOutput(
                intro="Intro.",
                top3=[
                    EditorPick(id="99", headline="Ghost", blurb="x"),
                    EditorPick(id="2", headline="Real pick", blurb="y"),
                ],
            )

        result = await run_graph(
            make_settings(tmp_path), factory, http, llm=FakeLLM(editor=editor), dry_run=True
        )
        picks = result["digest"].top_picks
        assert len(picks) == 3
        assert picks[0].headline == "Real pick"
        assert "Ghost" not in result["rendered"].html
        assert result["digest"].subject_headline == "Real pick"


# --------------------------------------------------------------------------- #
# Delivery
# --------------------------------------------------------------------------- #


class TestDelivery:
    async def test_testing_mode_sends_only_to_test_recipients(
        self, tmp_path: Path, factory: sessionmaker[Session], http: HttpClient
    ) -> None:
        with factory.begin() as s:
            UserRepository(s).add("subscriber@example.com", "Real Subscriber")
        sender = FakeSender()
        result = await run_graph(make_settings(tmp_path), factory, http, sender=sender)

        assert result["status"] == "sent"
        assert sender.recipients == [TESTER]
        message = sender.sent[0]
        assert message.subject.startswith("[TEST] AI Daily:")
        assert "Hi Test," in message.html
        assert "https://news.example.com/unsubscribe?email=tester%40example.com" in message.html
        assert message.headers["List-Unsubscribe"].startswith("<https://news.example.com/")
        with factory() as s:
            run = s.scalars(select(NewsletterRun)).one()
            assert (run.status, run.mode, run.recipients_count) == (RunStatus.SENT, "testing", 1)
            assert run.week_id == "test-202612130900"
            assert run.content_json is not None
            # Test runs never move the production window.
            assert RunRepository(s).last_sent() is None

    async def test_testing_mode_without_recipients_fails(
        self, tmp_path: Path, factory: sessionmaker[Session], http: HttpClient
    ) -> None:
        settings = make_settings(tmp_path).model_copy(update={"test_recipients": ""})
        result = await run_graph(settings, factory, http)
        assert result["status"] == "failed"
        assert "TEST_RECIPIENTS" in result["error"]

    async def test_production_crash_resume_never_double_sends(
        self, tmp_path: Path, factory: sessionmaker[Session], http: HttpClient
    ) -> None:
        with factory.begin() as s:
            users = UserRepository(s)
            for email in ("a@example.com", "b@example.com", "c@example.com"):
                users.add(email, email[0].upper())
        settings = make_settings(
            tmp_path, mode=AppMode.PRODUCTION, test_recipients="", issue_period=IssuePeriod.WEEKLY
        )

        # Run 1: b@ fails transiently (e.g. SMTP 421) -> run marked failed.
        first = FakeSender(fail={"b@example.com": SendError("421 try later")})
        llm = FakeLLM()
        r1 = await run_graph(settings, factory, http, llm=llm, sender=first)
        assert r1["status"] == "failed"
        assert first.recipients == ["a@example.com", "c@example.com"]

        # Run 2 (same ISO week): resumes from stored content; only b@ is sent; no LLM calls.
        second = FakeSender()
        llm2 = FakeLLM()
        r2 = await run_graph(settings, factory, http, llm=llm2, sender=second)
        assert r2["status"] == "sent"
        assert second.recipients == ["b@example.com"]
        assert llm2.calls == []
        assert second.sent[0].subject == first.sent[0].subject

        # Run 3: already sent this week -> skipped entirely.
        third = FakeSender()
        r3 = await run_graph(settings, factory, http, sender=third)
        assert r3["status"] == "skipped"
        assert third.sent == []

        with factory() as s:
            run = s.scalars(select(NewsletterRun)).one()
            assert run.status is RunStatus.SENT
            assert run.recipients_count == 3
            assert run.week_id == "2026-W50"
            rows = s.scalars(select(EmailDelivery)).all()
            assert len(rows) == 3
            assert {r.status for r in rows} == {DeliveryStatus.SENT}
            assert RunRepository(s).last_sent() is not None

    async def test_production_sends_to_subscribers_secret_with_mailto_unsubscribe(
        self, tmp_path: Path, factory: sessionmaker[Session], http: HttpClient
    ) -> None:
        with factory.begin() as s:
            UserRepository(s).add("old@example.com", "Old Reader")
        settings = make_settings(
            tmp_path,
            mode=AppMode.PRODUCTION,
            test_recipients="",
            subscribers="Ravi Kumar <ravi@example.com>, priya@example.com",
            email_from="news@example.com",
            issue_period=IssuePeriod.WEEKLY,
        )
        sender = FakeSender()
        result = await run_graph(settings, factory, http, sender=sender)

        assert result["status"] == "sent"
        assert sorted(sender.recipients) == ["priya@example.com", "ravi@example.com"]
        message = sender.sent[0]
        assert message.headers["List-Unsubscribe"].startswith("<mailto:news@example.com?")
        assert "mailto:news@example.com?subject=Unsubscribe" in message.html
        assert not message.subject.startswith("[TEST]")
        with factory() as s:
            users = UserRepository(s)
            old = users.get("old@example.com")
            assert old is not None
            assert not old.is_active
            ravi = users.get("ravi@example.com")
            assert ravi is not None
            assert ravi.name == "Ravi Kumar"

    async def test_production_daily_issue_keyed_by_date_and_sent_once(
        self, tmp_path: Path, factory: sessionmaker[Session], http: HttpClient
    ) -> None:
        # Fresh items (last few hours): a daily window covers only the last 24 hours.
        collectors: dict[Category, Collector] = {
            cat: StaticCollector(
                cat,
                [
                    item.model_copy(update={"published_at": NOW - timedelta(hours=2 + n)})
                    for n, item in enumerate(make_items(cat, 3))
                ],
            )
            for cat in Category
        }
        settings = make_settings(
            tmp_path, mode=AppMode.PRODUCTION, test_recipients="", subscribers="r@example.com"
        )
        assert settings.issue_period is IssuePeriod.DAILY  # the default

        first = FakeSender()
        r1 = await run_graph(settings, factory, http, sender=first, collectors=collectors)
        assert r1["status"] == "sent"
        assert r1["run_key"] == "2026-12-13"
        assert first.sent[0].subject.startswith("AI Daily: ")
        assert first.sent[0].subject.endswith("| Dec 13, 2026")
        assert "Top 3 things to know today" in first.sent[0].html
        window = r1["window"]
        assert window.end - window.start == timedelta(days=1)

        # Same day again: already sent -> skipped.
        second = FakeSender()
        r2 = await run_graph(settings, factory, http, sender=second, collectors=collectors)
        assert r2["status"] == "skipped"
        assert second.sent == []

    async def test_permanent_failure_does_not_block_run(
        self, tmp_path: Path, factory: sessionmaker[Session], http: HttpClient
    ) -> None:
        with factory.begin() as s:
            UserRepository(s).add("good@example.com", "Good")
            UserRepository(s).add("bounce@example.com", "Bounce")
        settings = make_settings(
            tmp_path, mode=AppMode.PRODUCTION, test_recipients="", issue_period=IssuePeriod.WEEKLY
        )
        sender = FakeSender(
            fail={"bounce@example.com": SendError("550 no such user", permanent=True)}
        )
        result = await run_graph(settings, factory, http, sender=sender)
        assert result["status"] == "sent"
        assert (result["sent"], result["failed"]) == (1, 1)
        with factory() as s:
            run_id = s.scalars(select(NewsletterRun.id)).one()
            assert DeliveryRepository(s).count(run_id, DeliveryStatus.FAILED) == 1

    async def test_provider_down_marks_run_failed(
        self, tmp_path: Path, factory: sessionmaker[Session], http: HttpClient
    ) -> None:
        class DownSender(FakeSender):
            async def open(self) -> None:
                raise SendError("SMTP login failed")

        result = await run_graph(make_settings(tmp_path), factory, http, sender=DownSender())
        assert result["status"] == "failed"
        assert "email provider unavailable" in result["error"]
