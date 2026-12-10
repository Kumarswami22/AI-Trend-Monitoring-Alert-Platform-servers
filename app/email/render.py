"""Render a :class:`~app.agents.digest.Digest` into a personalised email."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from jinja2 import Environment, PackageLoader, StrictUndefined, select_autoescape

from app.agents.digest import (
    SECTION_EMOJI,
    SECTION_ORDER,
    SECTION_TITLES,
    Digest,
)
from app.collectors.base import Category
from app.config import AppMode, Settings

SUBJECT_MAX = 150


@dataclass(frozen=True, slots=True)
class RenderedEmail:
    """A ready-to-send email body pair."""

    subject: str
    html: str
    text: str


def compact_number(value: float | int | None) -> str:
    """``12345 -> '12.3K'``, ``1_700_000_000 -> '1.7B'``."""
    if value is None:
        return ""
    n = float(value)
    for limit, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(n) >= limit:
            return f"{n / limit:.1f}".rstrip("0").rstrip(".") + suffix
    return f"{n:,.0f}"


def short_date(value: datetime | None) -> str:
    """``Dec 9, 2026``."""
    return f"{value:%b} {value.day}, {value.year}" if value else ""


def author_list(authors: list[str], limit: int = 3) -> str:
    """``A, B, C et al.``."""
    shown = ", ".join(authors[:limit])
    return f"{shown} et al." if len(authors) > limit else shown


_env = Environment(
    loader=PackageLoader("app.email", "templates"),
    autoescape=select_autoescape(enabled_extensions=("html", "html.j2"), default=False),
    undefined=StrictUndefined,
    trim_blocks=True,
    lstrip_blocks=True,
)
_env.filters.update(compact=compact_number, short_date=short_date, authors=author_list)


def build_subject(digest: Digest, settings: Settings) -> str:
    """``AI Daily: <headline> | Dec 10, 2026`` or ``AI Weekly: <headline> | Week of <date>``.

    ``[TEST]``-prefixed in testing mode.
    """
    if settings.is_daily:
        headline = digest.subject_headline.strip() or "Today in AI"
        when = short_date(digest.window_end)
    else:
        headline = digest.subject_headline.strip() or "This week in AI"
        when = f"Week of {short_date(digest.window_end)}"
    subject = f"{settings.newsletter_name}: {headline} | {when}"
    if digest.mode == AppMode.TESTING:
        subject = f"[TEST] {subject}"
    if len(subject) > SUBJECT_MAX:
        subject = subject[: SUBJECT_MAX - 1].rsplit(" ", 1)[0] + "…"
    return subject


def render_email(
    digest: Digest,
    settings: Settings,
    *,
    recipient_name: str,
    unsubscribe_link: str,
    sent_at: datetime,
) -> RenderedEmail:
    """Render subject, HTML and plain-text bodies for one recipient."""
    picks = [(p, digest.item(p.item_id)) for p in digest.top_picks]
    subject = build_subject(digest, settings)
    context = {
        "app_name": settings.newsletter_name,
        "period_phrase": settings.period_phrase,
        "digest": digest,
        "subject": subject,
        "name": recipient_name.split()[0] if recipient_name.strip() else "there",
        "picks": [(p, item) for p, item in picks if item is not None],
        "sections": [
            {
                "category": cat,
                "title": SECTION_TITLES[cat],
                "emoji": SECTION_EMOJI[cat],
                "items": digest.sections.get(cat, []),
            }
            for cat in SECTION_ORDER
        ],
        "Category": Category,
        "unsubscribe_link": unsubscribe_link,
        "sent_at": sent_at,
        "is_test": digest.mode == AppMode.TESTING,
    }
    html = _env.get_template("newsletter.html.j2").render(**context)
    text = _env.get_template("newsletter.txt.j2").render(**context)
    return RenderedEmail(subject=subject, html=html, text=text)
