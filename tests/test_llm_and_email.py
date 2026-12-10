"""Unit tests: grounding guards, ranking, Ollama client, rendering, senders, tokens."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import httpx
import pytest
import respx
from pydantic import SecretStr

from app.agents.digest import Digest, DigestItem, SectionSummaries, TopPick
from app.agents.guards import find_urls, strip_urls, unsupported_numbers
from app.agents.nodes.quality import check_digest
from app.agents.ranking import (
    dedupe_across_sections,
    lexical_similarity,
    rank_sections,
    remove_near_duplicates,
    same_base_model,
    score_items,
    select_top,
)
from app.collectors.base import Category, CollectedItem
from app.config import AppMode, EmailProvider, Settings
from app.email.render import build_subject, compact_number, render_email
from app.email.sender import (
    OutgoingEmail,
    ResendSender,
    SendError,
    SendGridSender,
    SmtpSender,
    build_sender,
)
from app.email.unsubscribe import make_token, unsubscribe_url, verify_token
from app.llm.base import LLMError
from app.llm.ollama import OllamaClient
from tests.conftest import IN_WINDOW, TEST_WINDOW

# --------------------------------------------------------------------------- #
# Guards
# --------------------------------------------------------------------------- #


class TestGuards:
    @pytest.mark.parametrize(
        "text", ["see https://x.io/a", "visit www.example.org", "on github.com/org/repo"]
    )
    def test_finds_urls(self, text: str) -> None:
        assert find_urls(text)

    def test_ignores_version_numbers_and_abbreviations(self) -> None:
        assert find_urls("Qwen2.5 beats GPT-4.1, e.g. on MMLU.") == []

    def test_strip_urls(self) -> None:
        assert strip_urls("Read it at https://a.b/c today") == "Read it at today"

    @pytest.mark.parametrize(
        ("text", "evidence", "metrics"),
        [
            ("Gained 12.3K stars this week.", "", [12_345.0]),
            ("Raised $4.5M in seed funding.", "raises $4.5 million", []),
            ("Hit 87% accuracy on the benchmark.", "reports 87% accuracy", []),
            ("Has 1,234 stars.", "", [1234.0]),
            ("Released in 2026 with two models.", "", []),
            ("Qwen4-35B tops the board.", "Qwen/Qwen4-35B-A3B", []),
        ],
    )
    def test_supported_numbers_pass(self, text: str, evidence: str, metrics: list[float]) -> None:
        assert unsupported_numbers(text, evidence, metrics, current_year=2026) == []

    def test_invented_numbers_are_flagged(self) -> None:
        problems = unsupported_numbers(
            "It has 950 users and grew 40% to $20M.", "raises $18M", [], current_year=2026
        )
        assert problems == ["950", "40%", "20M"]


# --------------------------------------------------------------------------- #
# Ranking
# --------------------------------------------------------------------------- #


def citem(cat: Category, title: str, url: str, source: str = "S", **kw: object) -> CollectedItem:
    return CollectedItem(category=cat, source=source, title=title, url=url, **kw)


class TestRanking:
    def test_same_url_kept_in_most_specific_section(self) -> None:
        url = "https://arxiv.org/abs/2612.01111"
        result = dedupe_across_sections(
            {
                Category.PAPERS: [citem(Category.PAPERS, "HardBench", url)],
                Category.BENCHMARKS: [citem(Category.BENCHMARKS, "HardBench", url + "v2")],
            }
        )
        assert result[Category.PAPERS] == []
        assert len(result[Category.BENCHMARKS]) == 1

    def test_lexical_similarity(self) -> None:
        a = "OpenAI releases GPT-6 with longer context"
        b = "OpenAI releases GPT-6 with a longer context window"
        assert lexical_similarity(a, b) > 0.6
        assert lexical_similarity(a, "Concept raises $18M for agent coworkers") < 0.2
        board = "on Hugging Face Trending Models"
        assert lexical_similarity(f"Qwen/Qwen4 is #1 {board}", f"Amazon/Ergo is #3 {board}") < 0.6

    def test_near_duplicates_keep_best_scored(self) -> None:
        items = [
            citem(
                Category.NEWS,
                "OpenAI releases GPT-6 with longer context",
                "https://a.com/1",
                metrics={"points": 900},
            ),
            citem(
                Category.NEWS,
                "OpenAI releases GPT-6 with a longer context window",
                "https://b.com/2",
                metrics={"points": 10},
            ),
            citem(Category.NEWS, "Unrelated robotics story", "https://c.com/3"),
        ]
        kept = remove_near_duplicates(score_items(items, TEST_WINDOW))
        assert [r.item.url for r in kept] == ["https://a.com/1", "https://c.com/3"]

    def test_leaderboard_movements_never_deduped(self) -> None:
        items = [
            citem(
                Category.BENCHMARKS,
                f"org/model-{n} is #{n} on Hugging Face Trending Models",
                f"https://huggingface.co/org/model-{n}",
                extra={"movement": "baseline", "entry": f"org/model-{n}"},
            )
            for n in range(1, 6)
        ]
        assert len(remove_near_duplicates(score_items(items, TEST_WINDOW))) == 5

    def test_repackaged_copies_of_one_model_collapse_to_the_best_ranked(self) -> None:
        entries = [
            "Qwen/Qwen4-35B-A3B",
            "unsloth/Qwen4-35B-A3B-GGUF",
            "Amazon-FMR/Ergo",
            "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF",
        ]
        items = [
            citem(
                Category.BENCHMARKS,
                f"{entry} is #{rank} on Hugging Face Trending Models",
                f"https://huggingface.co/{entry}",
                metrics={"rank": float(rank), "rank_score": float(10 - rank)},
                extra={"movement": "baseline", "entry": entry},
            )
            for rank, entry in enumerate(entries, start=1)
        ]
        kept = remove_near_duplicates(score_items(items, TEST_WINDOW))
        assert [r.item.extra["entry"] for r in kept] == ["Qwen/Qwen4-35B-A3B", "Amazon-FMR/Ergo"]

    @pytest.mark.parametrize(
        ("a", "b", "same"),
        [
            ("Qwen/Qwen4-35B-A3B", "unsloth/Qwen4-35B-A3B-GGUF", True),
            ("Qwen/Qwen4-35B-A3B", "lab/Qwen4-35B-A3B-GSQ-RCO-GGUF", True),
            ("meta/Llama-3.1-8B-Instruct", "bartowski/Llama-3.1-8B-Instruct-Q4_K_M", True),
            ("Qwen/Qwen4-35B", "other/Qwen4-350B", False),
            ("Qwen/Qwen4-35B-A3B", "Amazon-FMR/Ergo", False),
            ("", "Amazon-FMR/Ergo", False),
        ],
    )
    def test_same_base_model(self, a: str, b: str, same: bool) -> None:
        assert same_base_model(a, b) is same

    def test_embedding_similarity_used_when_available(self) -> None:
        items = [citem(Category.NEWS, f"Title {n}", f"https://x.com/{n}") for n in range(3)]
        ranked = score_items(items, TEST_WINDOW)
        same = remove_near_duplicates(ranked, similarity=lambda texts: [[1.0] * 3] * 3)
        assert len(same) == 1

    def test_popularity_and_recency_drive_score(self) -> None:
        fresh_popular = citem(
            Category.GITHUB,
            "agent framework",
            "https://github.com/a/b",
            metrics={"stars_gained": 5000},
            published_at=IN_WINDOW,
        )
        old_small = citem(
            Category.GITHUB,
            "agent tool",
            "https://github.com/c/d",
            metrics={"stars_gained": 50},
            published_at=TEST_WINDOW.start + timedelta(hours=1),
        )
        ranked = score_items([old_small, fresh_popular], TEST_WINDOW)
        assert ranked[0].item is fresh_popular

    def test_official_blogs_get_prior_over_unknown_sources(self) -> None:
        lab = citem(
            Category.NEWS,
            "Model release",
            "https://openai.com/x",
            source="OpenAI",
            published_at=IN_WINDOW,
        )
        blog = citem(
            Category.NEWS,
            "Model release notes",
            "https://blog.example/x",
            source="Random",
            published_at=IN_WINDOW,
        )
        assert score_items([blog, lab], TEST_WINDOW)[0].item is lab

    def test_select_top_caps_per_source(self) -> None:
        items = [
            citem(
                Category.NEWS,
                f"Story {n} about AI",
                f"https://hn.com/{n}",
                source="Hacker News",
                metrics={"points": 100 - n},
            )
            for n in range(5)
        ]
        items.append(citem(Category.NEWS, "Lab news", "https://lab.com/1", source="OpenAI"))
        top = select_top(score_items(items, TEST_WINDOW), 3, max_per_source=2)
        assert [r.item.source for r in top].count("Hacker News") == 2
        assert len(top) == 3

    def test_rank_sections_end_to_end(self) -> None:
        news = [
            citem(
                Category.NEWS,
                f"AI story {n}",
                f"https://n.com/{n}",
                source=f"s{n}",
                metrics={"points": n * 10},
            )
            for n in range(8)
        ]
        result = rank_sections({Category.NEWS: news}, TEST_WINDOW, per_section=5)
        assert len(result[Category.NEWS]) == 5


# --------------------------------------------------------------------------- #
# Ollama client
# --------------------------------------------------------------------------- #

BASE = "http://ollama.test"


def chat_reply(content: object) -> httpx.Response:
    body = content if isinstance(content, str) else json.dumps(content)
    return httpx.Response(200, json={"message": {"role": "assistant", "content": body}})


class TestOllamaClient:
    @respx.mock
    async def test_constrained_decoding_on_modern_server(self) -> None:
        respx.get(f"{BASE}/api/version").mock(
            return_value=httpx.Response(200, json={"version": "0.40.21"})
        )
        chat = respx.post(f"{BASE}/api/chat").mock(
            return_value=chat_reply(
                {"items": [{"id": "1", "summary": "S.", "why_it_matters": "W."}]}
            )
        )
        client = OllamaClient(base_url=BASE, model="qwen2.5:3b", temperature=0.1)
        out = await client.generate(system="sys", prompt="p", schema=SectionSummaries)
        await client.aclose()

        assert out.items[0].summary == "S."
        payload = json.loads(chat.calls.last.request.content)
        assert payload["model"] == "qwen2.5:3b"
        assert payload["format"]["title"] == "SectionSummaries"  # JSON schema, not "json"
        assert payload["options"]["temperature"] == 0.1
        assert payload["messages"][0] == {"role": "system", "content": "sys"}

    @respx.mock
    async def test_old_server_uses_json_mode_and_retries_invalid_output(self) -> None:
        respx.get(f"{BASE}/api/version").mock(
            return_value=httpx.Response(200, json={"version": "0.1.30"})
        )
        chat = respx.post(f"{BASE}/api/chat").mock(
            side_effect=[
                chat_reply('```json\n{"wrong": true}\n```'),
                chat_reply({"items": []}),
            ]
        )
        client = OllamaClient(base_url=BASE, model="m", max_retries=2)
        out = await client.generate(system="s", prompt="p", schema=SectionSummaries)
        await client.aclose()

        assert out.items == []
        first, second = (json.loads(c.request.content) for c in chat.calls)
        assert first["format"] == "json"
        assert "did not match the schema" in second["messages"][-1]["content"]

    @respx.mock
    async def test_gives_up_after_retries(self) -> None:
        respx.get(f"{BASE}/api/version").mock(
            return_value=httpx.Response(200, json={"version": "0.9"})
        )
        respx.post(f"{BASE}/api/chat").mock(return_value=chat_reply("not json"))
        client = OllamaClient(base_url=BASE, model="m", max_retries=1)
        with pytest.raises(LLMError, match="invalid JSON"):
            await client.generate(system="s", prompt="p", schema=SectionSummaries)
        await client.aclose()

    @respx.mock
    async def test_check_reports_missing_model(self) -> None:
        respx.get(f"{BASE}/api/tags").mock(
            return_value=httpx.Response(200, json={"models": [{"name": "llama3.1:8b"}]})
        )
        client = OllamaClient(base_url=BASE, model="qwen2.5:3b")
        with pytest.raises(LLMError, match=r"ollama pull qwen2.5:3b"):
            await client.check()
        await client.aclose()

    @respx.mock
    async def test_unreachable_server(self) -> None:
        respx.get(f"{BASE}/api/tags").mock(side_effect=httpx.ConnectError("refused"))
        client = OllamaClient(base_url=BASE, model="m")
        with pytest.raises(LLMError, match="not reachable"):
            await client.check()
        await client.aclose()


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #


def sample_digest(mode: str = "testing") -> Digest:
    item = DigestItem(
        id="i1",
        category=Category.GITHUB,
        title="acme/agent-kit <script>alert(1)</script>",
        url="https://github.com/acme/agent-kit",
        source="GitHub Trending",
        summary="A toolkit for agents.",
        why_it_matters="Teams ship agents faster.",
        metrics={"stars": 12_345, "stars_gained": 2_345},
        extra={"language": "Python"},
        llm_summarized=True,
    )
    paper = DigestItem(
        id="p1",
        category=Category.PAPERS,
        title="A Paper",
        url="https://arxiv.org/abs/2612.00001",
        source="arXiv",
        summary="We study X.",
        why_it_matters="Cheaper training.",
        authors=["Ada", "Alan", "Grace", "Linus"],
    )
    return Digest(
        run_key="2026-W50",
        mode=mode,
        window_start=datetime(2026, 12, 6, 9, tzinfo=UTC),
        window_end=datetime(2026, 12, 13, 9, tzinfo=UTC),
        generated_at=datetime(2026, 12, 13, 9, tzinfo=UTC),
        model="qwen2.5:3b",
        subject_headline="Agent toolkits take off",
        intro="Agents everywhere.",
        top_picks=[TopPick(item_id="i1", headline="Agent toolkits take off", blurb="Fast.")],
        sections={Category.GITHUB: [item], Category.PAPERS: [paper]},
    )


class TestRendering:
    def test_subject_format(self) -> None:
        daily = Settings()  # ISSUE_PERIOD defaults to daily
        assert build_subject(sample_digest("production"), daily) == (
            "AI Daily: Agent toolkits take off | Dec 13, 2026"
        )
        assert build_subject(sample_digest("testing"), daily).startswith("[TEST] AI Daily:")
        weekly = Settings(issue_period="weekly")
        assert build_subject(sample_digest("production"), weekly) == (
            "AI Weekly: Agent toolkits take off | Week of Dec 13, 2026"
        )
        named = Settings(app_name="Trend Radar")
        assert build_subject(sample_digest("production"), named).startswith("Trend Radar: ")

    def test_html_and_text(self) -> None:
        sent = datetime(2026, 12, 13, 9, 5, tzinfo=UTC)
        out = render_email(
            sample_digest("production"),
            Settings(),
            recipient_name="Ravi Kumar",
            unsubscribe_link="https://x.test/unsubscribe?t=1",
            sent_at=sent,
        )
        html, text = out.html, out.text
        assert "Hi Ravi," in html and "Hi Ravi," in text  # noqa: PT018
        assert 'name="color-scheme" content="light dark"' in html
        assert "prefers-color-scheme: dark" in html
        assert "🔥 Top 3 things to know today" in html
        assert "⭐ Trending Repos" in html and "📄 Research Papers" in html  # noqa: PT018
        assert "+2.3K ★ this week" in html and "12.3K stars" in html  # noqa: PT018
        assert "Ada, Alan, Grace et al." in html
        assert "<script>" not in html and "&lt;script&gt;" in html  # noqa: PT018
        assert "Takeaway:" in html and "Why it matters:" in html  # noqa: PT018
        assert "Nothing notable from our sources" in html  # empty sections still shown
        assert "https://x.test/unsubscribe?t=1" in html and "Unsubscribe:" in text  # noqa: PT018
        assert "Sent Dec 13, 2026 09:05 UTC" in html
        assert "TEST RUN" not in html
        assert "== TRENDING REPOS ==" in text

    def test_test_mode_banner(self) -> None:
        out = render_email(
            sample_digest("testing"),
            Settings(),
            recipient_name="",
            unsubscribe_link="https://x",
            sent_at=datetime.now(UTC),
        )
        assert "TEST RUN" in out.html
        assert "Hi there," in out.html

    @pytest.mark.parametrize(
        ("value", "expected"), [(999, "999"), (12_345, "12.3K"), (2_000_000, "2M"), (1.7e9, "1.7B")]
    )
    def test_compact_number(self, value: float, expected: str) -> None:
        assert compact_number(value) == expected


# --------------------------------------------------------------------------- #
# Senders and tokens
# --------------------------------------------------------------------------- #

MESSAGE = OutgoingEmail(
    to_email="ravi@example.com",
    to_name="Ravi",
    subject="Hi",
    html="<p>Hi</p>",
    text="Hi",
    headers={"List-Unsubscribe": "<https://u>"},
)


class TestSenders:
    def test_mime_has_text_and_html_parts(self) -> None:
        sender = SmtpSender(
            host="h",
            port=465,
            username="u",
            password="p",
            use_tls=True,
            start_tls=False,
            from_email="bot@example.com",
            from_name="AI Weekly",
        )
        mime = sender.to_mime(MESSAGE)
        assert mime["From"] == "AI Weekly <bot@example.com>"
        assert mime["To"] == "Ravi <ravi@example.com>"
        assert mime["List-Unsubscribe"] == "<https://u>"
        assert [p.get_content_type() for p in mime.iter_parts()] == ["text/plain", "text/html"]

    @respx.mock
    @pytest.mark.parametrize(("status", "permanent"), [(422, True), (429, False), (503, False)])
    async def test_resend_error_classification(self, status: int, permanent: bool) -> None:
        respx.post("https://api.resend.com/emails").mock(return_value=httpx.Response(status))
        async with ResendSender("key", "bot@example.com", "AI Weekly") as sender:
            with pytest.raises(SendError) as info:
                await sender.send(MESSAGE)
        assert info.value.permanent is permanent

    @respx.mock
    async def test_sendgrid_payload(self) -> None:
        route = respx.post("https://api.sendgrid.com/v3/mail/send").mock(
            return_value=httpx.Response(202)
        )
        async with SendGridSender("key", "bot@example.com", "AI Weekly") as sender:
            await sender.send(MESSAGE)
        body = json.loads(route.calls.last.request.content)
        assert body["personalizations"][0]["to"][0]["email"] == "ravi@example.com"
        assert route.calls.last.request.headers["Authorization"] == "Bearer key"

    def test_build_sender_requires_credentials(self) -> None:
        with pytest.raises(SendError, match="SMTP_USERNAME"):
            build_sender(Settings(email_from="bot@example.com"))
        with pytest.raises(SendError, match="RESEND_API_KEY"):
            build_sender(Settings(email_provider=EmailProvider.RESEND, email_from="b@e.com"))
        sender = build_sender(
            Settings(smtp_username="bot@example.com", smtp_password=SecretStr("pw"))
        )
        assert isinstance(sender, SmtpSender)
        assert sender.from_email == "bot@example.com"


class TestUnsubscribe:
    def test_token_roundtrip(self) -> None:
        token = make_token("Ravi@Example.com", "secret")
        assert verify_token("ravi@example.com", token, "secret")
        assert not verify_token("other@example.com", token, "secret")
        assert not verify_token("ravi@example.com", token, "other-secret")

    def test_url(self) -> None:
        url = unsubscribe_url("https://n.example/", "ravi@example.com", "s")
        assert url.startswith("https://n.example/unsubscribe?email=ravi%40example.com&token=")


def test_test_recipients_parsing() -> None:
    settings = Settings(test_recipients="Ravi K <Ravi@Example.com>, priya@example.com, junk")
    assert settings.test_recipient_list == [
        ("Ravi K", "ravi@example.com"),
        ("Priya", "priya@example.com"),
    ]
    assert Settings().app_mode is AppMode.TESTING


class TestMovementClaims:
    """A baseline leaderboard item has no previous rank, so 'up from 0' is invented."""

    @staticmethod
    def _digest(movement: str, summary: str) -> Digest:
        item = DigestItem(
            id=f"bench-{movement}",
            category=Category.BENCHMARKS,
            title="Org/Model is #1 on Hugging Face Trending Models",
            url="https://huggingface.co/Org/Model",
            source="Hugging Face Trending Models",
            source_text="Org/Model is a text-generation model.",
            metrics={"rank": 1.0, "score": 6115.0},
            extra={"movement": movement},
            summary=summary,
            why_it_matters="Evaluators can try the most-liked open model this week.",
            llm_summarized=True,
        )
        return Digest(
            run_key="test",
            mode="testing",
            window_start=datetime(2026, 12, 1, tzinfo=UTC),
            window_end=datetime(2026, 12, 8, tzinfo=UTC),
            generated_at=datetime(2026, 12, 8, tzinfo=UTC),
            model="fake",
            sections={Category.BENCHMARKS: [item]},
        )

    @pytest.mark.parametrize(
        "summary",
        [
            "Org/Model is #1 with a score of 6,115, up from 0.",
            "Org/Model climbed to #1 this week.",
            "Org/Model jumped to the top spot.",
        ],
    )
    def test_baseline_movement_language_is_flagged(self, summary: str) -> None:
        digest = self._digest("baseline", summary)
        _, _, feedback = check_digest(digest, "", ())
        assert any("rank change" in p for p in feedback["bench-baseline"])

    def test_plain_rank_statement_passes(self) -> None:
        digest = self._digest("baseline", "Org/Model is #1 with a trending score of 6,115.")
        _, _, feedback = check_digest(digest, "", ())
        assert "bench-baseline" not in feedback

    def test_real_movement_may_say_climbed(self) -> None:
        digest = self._digest("up", "Org/Model climbed to #1 this week.")
        _, _, feedback = check_digest(digest, "", ())
        assert "bench-up" not in feedback


class TestWhyItMattersCopies:
    """Small models copy one sentence onto many items; QC sends those back."""

    @staticmethod
    def _digest(whys: list[str]) -> Digest:
        items = [
            DigestItem(
                id=f"s{n}",
                category=Category.STARTUPS,
                title=f"Startup {n} raises a seed round",
                url=f"https://startups.example.com/{n}",
                source="TechCrunch",
                source_text=f"Startup {n} builds tools for AI agents.",
                summary=f"Startup {n} builds tools for AI agents.",
                why_it_matters=why,
                llm_summarized=True,
            )
            for n, why in enumerate(whys)
        ]
        return Digest(
            run_key="test",
            mode="testing",
            window_start=datetime(2026, 12, 1, tzinfo=UTC),
            window_end=datetime(2026, 12, 8, tzinfo=UTC),
            generated_at=datetime(2026, 12, 8, tzinfo=UTC),
            model="fake",
            sections={Category.STARTUPS: items},
        )

    def test_repeated_sentence_is_flagged_on_the_later_item(self) -> None:
        copy = "Startups selling to banks now face a well-funded rival with OpenAI engineers."
        digest = self._digest([copy, "Support teams can route calls to agents.", copy])
        _, _, feedback = check_digest(digest, "", ())
        assert "s0" not in feedback
        assert "s1" not in feedback
        assert any("repeats another item" in p for p in feedback["s2"])

    def test_template_placeholder_is_flagged(self) -> None:
        digest = self._digest(["<who> can now <capability this item adds>."])
        _, _, feedback = check_digest(digest, "", ())
        assert any("placeholder" in p for p in feedback["s0"])


class TestNonAnswers:
    @pytest.mark.parametrize(
        "why",
        [
            "No relevant information provided for practitioners.",
            "The impact is not mentioned in the text.",
            "N/A",
        ],
    )
    def test_non_answer_is_flagged(self, why: str) -> None:
        digest = TestWhyItMattersCopies._digest([why])
        _, _, feedback = check_digest(digest, "", ())
        assert any("non-answer" in p for p in feedback["s0"])

    def test_concrete_line_passes(self) -> None:
        digest = TestWhyItMattersCopies._digest(["Support teams can route calls to agents."])
        _, _, feedback = check_digest(digest, "", ())
        assert "s0" not in feedback


class TestProductionHelpers:
    def test_parse_addresses_dedupes_and_accepts_separators(self) -> None:
        from app.config import parse_addresses

        value = "Ravi Kumar <Ravi@X.com>; priya@x.com\nravi@x.com, junk"
        assert parse_addresses(value) == [("Ravi Kumar", "ravi@x.com"), ("Priya", "priya@x.com")]

    def test_mailto_unsubscribe_by_default_when_sender_known(self) -> None:
        from app.email.unsubscribe import unsubscribe_link, unsubscribe_prefixes

        settings = Settings(email_from="news@example.com", unsubscribe_secret=SecretStr("k"))
        link = unsubscribe_link(settings, "Reader@Example.com")
        assert link.startswith("mailto:news@example.com?subject=Unsubscribe%20reader%40example.com")
        assert make_token("reader@example.com", "k") in link
        assert link.startswith(unsubscribe_prefixes(settings))

    def test_link_unsubscribe_when_configured_or_no_sender(self) -> None:
        from app.config import UnsubscribeMethod
        from app.email.unsubscribe import unsubscribe_link

        hosted = Settings(
            email_from="news@example.com",
            unsubscribe_method=UnsubscribeMethod.LINK,
            public_base_url="https://news.example.com",
        )
        assert unsubscribe_link(hosted, "a@b.com").startswith(
            "https://news.example.com/unsubscribe?email=a%40b.com&token="
        )
        assert unsubscribe_link(Settings(), "a@b.com").startswith("http://localhost:8000/")


def test_logs_never_contain_full_email_addresses() -> None:
    from app.logging_config import mask_emails

    event = {
        "event": "send_failed",
        "to": "ravi.kumar@gmail.com",
        "error": "550 <priya@mail.example.co.in> recipient refused",
        "invalid": ["typo@example.com"],
        "count": 2,
    }
    assert mask_emails(None, "info", event) == {
        "event": "send_failed",
        "to": "r***@gmail.com",
        "error": "550 <p***@mail.example.co.in> recipient refused",
        "invalid": ["t***@example.com"],
        "count": 2,
    }
