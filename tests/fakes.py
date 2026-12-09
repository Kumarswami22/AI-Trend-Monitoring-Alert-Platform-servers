"""Test doubles: scripted LLM, recording email sender, fixed-item collectors."""

from __future__ import annotations

import re
from collections.abc import Callable
from datetime import timedelta
from typing import Any

from app.agents.digest import EditorOutput, EditorPick, ItemSummary, SectionSummaries
from app.collectors.base import Category, CollectedItem, Collector, CollectorContext, SourceMap
from app.email.sender import EmailSender, OutgoingEmail, SendError
from app.llm.base import LLMClient, LLMError, T
from tests.conftest import IN_WINDOW

SummarizeFn = Callable[[str, int, int], SectionSummaries]


def item_labels(prompt: str) -> list[str]:
    """Item ids ("1", "2", ...) present in a prompt."""
    return re.findall(r'<item id="(\d+)">', prompt)


def distinct_why(label: str, call_no: int) -> str:
    """A why_it_matters line unique per item (QC rejects sentences copied across items)."""
    return f"Unlocks capability {chr(96 + call_no)}{label}."


def default_summaries(prompt: str, n: int, call_no: int) -> SectionSummaries:
    """Clean, grounded-looking summaries (no URLs, no unsupported numbers)."""
    return SectionSummaries(
        items=[
            ItemSummary(
                id=label,
                summary=f"Summary for entry {label} based on the source.",
                why_it_matters=distinct_why(label, call_no),
            )
            for label in item_labels(prompt)
        ]
    )


def default_editor(prompt: str) -> EditorOutput:
    """Picks the first three items (which may share a section: code must diversify)."""
    return EditorOutput(
        intro="A week of new models, tools and funding.",
        top3=[
            EditorPick(id=str(n), headline=f"Headline {n}", blurb="It matters.") for n in (1, 2, 3)
        ],
    )


class FakeLLM(LLMClient):
    """Scripted LLM that records every call."""

    model_name = "fake-llm:1b"

    def __init__(
        self,
        summarize: SummarizeFn = default_summaries,
        editor: Callable[[str], EditorOutput] = default_editor,
        *,
        fail: bool = False,
    ) -> None:
        self.summarize = summarize
        self.editor = editor
        self.fail = fail
        self.calls: list[tuple[str, str]] = []

    async def generate(
        self, *, system: str, prompt: str, schema: type[T], temperature: float | None = None
    ) -> T:
        self.calls.append((schema.__name__, prompt))
        if self.fail:
            raise LLMError("model offline")
        if schema is SectionSummaries:
            n = sum(1 for name, _ in self.calls if name == "SectionSummaries")
            return self.summarize(prompt, len(item_labels(prompt)), n)  # type: ignore[return-value]
        if schema is EditorOutput:
            return self.editor(prompt)  # type: ignore[return-value]
        raise AssertionError(f"unexpected schema {schema}")

    def count(self, schema_name: str) -> int:
        """Number of calls made for a schema."""
        return sum(1 for name, _ in self.calls if name == schema_name)


class FakeSender(EmailSender):
    """Records messages; ``fail`` maps addresses to the error to raise for them."""

    def __init__(self, fail: dict[str, SendError] | None = None) -> None:
        super().__init__("bot@example.com", "AI Weekly")
        self.fail = dict(fail or {})
        self.sent: list[OutgoingEmail] = []
        self.opened = 0

    async def open(self) -> None:
        self.opened += 1

    async def send(self, message: OutgoingEmail) -> None:
        if message.to_email in self.fail:
            raise self.fail[message.to_email]
        self.sent.append(message)

    @property
    def recipients(self) -> list[str]:
        """Addresses delivered to, in order."""
        return [m.to_email for m in self.sent]


class StaticCollector(Collector):
    """Returns a fixed list of items for one section."""

    def __init__(self, category: Category, items: list[CollectedItem]) -> None:
        self.category = category  # type: ignore[misc]
        self.name = f"static-{category.value}"  # type: ignore[misc]
        self._items = items

    def sources(self, ctx: CollectorContext) -> SourceMap:
        async def fetch() -> list[CollectedItem]:
            return list(self._items)

        return {"static": fetch()}


def make_items(category: Category, count: int = 3, **extra: Any) -> list[CollectedItem]:
    """Distinct, in-window items with real-looking source text."""
    topics = ["robotics", "compilers", "speech", "vision", "retrieval", "search", "memory"]
    return [
        CollectedItem(
            category=category,
            source=f"{category.value}-source-{n % 2}",
            title=f"{category.value.title()} release about {topics[n]} number {n}",
            url=f"https://{category.value}.example.com/{n}",
            summary=(
                f"The {topics[n]} project ships version {n + 2} of its AI model. "
                f"It reports 87% accuracy on the {topics[n]} benchmark. More details inside."
            ),
            published_at=IN_WINDOW - timedelta(hours=n),
            metrics={"points": float(100 - n), "stars_gained": float(500 - n)},
            **extra,
        )
        for n in range(count)
    ]


def static_collectors(
    categories: tuple[Category, ...] | None = None, count: int = 3
) -> dict[Category, Collector]:
    """One :class:`StaticCollector` per section (empty for sections not listed)."""
    wanted = set(categories) if categories is not None else set(Category)
    return {
        cat: StaticCollector(cat, make_items(cat, count) if cat in wanted else [])
        for cat in Category
    }
