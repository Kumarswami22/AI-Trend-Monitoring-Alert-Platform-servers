"""Tests for collector helpers: URLs, dates, text, keyword and funding extraction."""

from __future__ import annotations

import time
from datetime import UTC, datetime

import pytest

from app.collectors.utils import (
    canonical_key,
    clean_url,
    extract_startup_info,
    html_to_text,
    is_ai_related,
    parse_datetime,
    parse_human_date,
    truncate,
    url_id,
)


class TestUrls:
    def test_clean_url_strips_tracking_and_fragment(self) -> None:
        url = "HTTPS://Example.COM/post?id=7&utm_source=rss&utm_medium=x&fbclid=abc#comments"
        assert clean_url(url) == "https://example.com/post?id=7"

    def test_clean_url_keeps_meaningful_params(self) -> None:
        assert clean_url("https://news.ycombinator.com/item?id=123") == (
            "https://news.ycombinator.com/item?id=123"
        )

    @pytest.mark.parametrize(
        "url",
        [
            "https://arxiv.org/abs/2612.05429",
            "https://arxiv.org/abs/2612.05429v3",
            "http://export.arxiv.org/abs/2612.05429v1",
            "https://arxiv.org/pdf/2612.05429v2",
            "https://huggingface.co/papers/2612.05429",
        ],
    )
    def test_arxiv_variants_share_a_key(self, url: str) -> None:
        assert canonical_key(url) == "arxiv:2612.05429"

    def test_github_repo_key_ignores_case_and_subpaths(self) -> None:
        assert canonical_key("https://github.com/Org/Repo") == "github:org/repo"
        assert canonical_key("https://www.github.com/org/repo/tree/main/") == "github:org/repo"

    def test_www_trailing_slash_and_scheme_ignored(self) -> None:
        a = url_id("http://www.example.com/a/b/?utm_campaign=z")
        b = url_id("https://example.com/a/b")
        assert a == b

    def test_huggingface_models_are_not_mistaken_for_papers(self) -> None:
        assert canonical_key("https://huggingface.co/Qwen/Qwen4-35B") == (
            "huggingface.co/Qwen/Qwen4-35B"
        )


class TestDates:
    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            ("2026-12-08T12:46:42Z", datetime(2026, 12, 8, 12, 46, 42, tzinfo=UTC)),
            ("2026-12-08T18:16:42+05:30", datetime(2026, 12, 8, 12, 46, 42, tzinfo=UTC)),
            (1_796_000_000, datetime.fromtimestamp(1_796_000_000, tz=UTC)),
            (
                time.strptime("2026-12-08 10:00", "%Y-%m-%d %H:%M"),
                datetime(2026, 12, 8, 10, tzinfo=UTC),
            ),
        ],
    )
    def test_parse_datetime(self, value: object, expected: datetime) -> None:
        assert parse_datetime(value) == expected

    @pytest.mark.parametrize("value", [None, "", "not a date", object()])
    def test_parse_datetime_failures_return_none(self, value: object) -> None:
        assert parse_datetime(value) is None

    @pytest.mark.parametrize(
        "text", ["Dec 4, 2026", "December 4, 2026", "Dec  4, 2026", "4 Dec 2026", "2026-12-04"]
    )
    def test_parse_human_date(self, text: str) -> None:
        assert parse_human_date(text) == datetime(2026, 12, 4, tzinfo=UTC)

    def test_parse_human_date_sept(self) -> None:
        assert parse_human_date("Sept 9, 2026") == datetime(2026, 9, 9, tzinfo=UTC)


class TestText:
    def test_html_to_text(self) -> None:
        assert html_to_text("<p>Hello&nbsp;<b>world</b> &amp; co</p>\n") == "Hello world & co"
        assert html_to_text(None) == ""

    def test_truncate_on_word_boundary(self) -> None:
        assert truncate("one two three four", 12) == "one two…"
        assert truncate("short", 12) == "short"


class TestAiKeywords:
    @pytest.mark.parametrize(
        "text",
        [
            "OpenAI releases GPT-6",
            "New LLM benchmark",
            "Fine-tuning Llama on a laptop",
            "An AI-powered spreadsheet",
            "Show HN: Agentic code review",
            "Diffusion models for video",
            "Machine learning in production",
        ],
    )
    def test_matches_ai_topics(self, text: str) -> None:
        assert is_ai_related(text)

    @pytest.mark.parametrize(
        "text",
        [
            "Rewriting our HTML templates",
            "Fast PDF viewer fully rendering on the GPU",
            "Post-quantum cryptography migration guide",
            "Said the waiter",  # "ai" inside a word
            "Email marketing tips",
        ],
    )
    def test_ignores_non_ai(self, text: str) -> None:
        assert not is_ai_related(text)

    def test_any_text_can_match(self) -> None:
        assert is_ai_related("Generic title", None, "uses a transformer")


class TestStartupExtraction:
    def test_funding_headline(self) -> None:
        info = extract_startup_info("Concept raises $18M to teach AI agents to be good coworkers")
        assert info.company == "Concept"
        assert info.funding == "$18M"
        assert info.funding_amount == 18_000_000
        assert info.is_funding

    def test_descriptor_before_company_and_round(self) -> None:
        info = extract_startup_info("AI-native food startup Bites raises $6 million in seed round")
        assert info.company == "Bites"
        assert info.funding == "$6M"
        assert info.funding_round == "Seed"

    def test_multiword_company_and_billions(self) -> None:
        info = extract_startup_info("Mistral AI raises €1.7 billion in Series C led by ASML")
        assert info.company == "Mistral AI"
        assert info.funding == "€1.7B"
        assert info.funding_amount == pytest.approx(1.7e9)
        assert info.funding_round == "Series C"

    @pytest.mark.parametrize(
        ("title", "company"),
        [
            ("Show HN: Weavon, 99.93% Pandoc in 9.3 MB of Rust", "Weavon"),
            ("Show HN: Pryzmera – Fast PDF viewer", "Pryzmera"),
            ("Show HN: Frostbyte - A lightweight Linear alternative", "Frostbyte"),
            ("Launch HN: Acme (YC W27): AI for invoices", "Acme (YC W27)"),
        ],
    )
    def test_show_hn_names(self, title: str, company: str) -> None:
        assert extract_startup_info(title).company == company

    def test_launch_is_not_funding(self) -> None:
        info = extract_startup_info("Canva launches Cora, a new AI assistant")
        assert info.company == "Canva"
        assert not info.is_funding
        assert info.funding is None

    def test_money_without_funding_context_is_ignored(self) -> None:
        info = extract_startup_info("Nvidia's $40B quarter beats estimates")
        assert info.funding is None
        assert not info.is_funding

    def test_amount_from_body(self) -> None:
        info = extract_startup_info("Acme emerges from stealth", "The company raised $12M in seed.")
        assert info.company == "Acme"
        assert info.funding == "$12M"
        assert info.as_extra()["funding_round"] == "Seed"
