"""``render_email``, ``quality_check`` and ``apply_fallback`` nodes.

QC outcome routing (see :func:`route_after_qc`):

* ``pass``: everything valid, go to delivery;
* ``retry``: LLM prose problems; re-run the summarizer/editor on flagged items
  only, with the problems fed back into the prompt (up to ``QC_MAX_RETRIES``);
* ``fallback``: retries exhausted; replace the offending prose with source
  excerpts (cannot hallucinate) and check again;
* ``fail``: structural problems no retry can fix (too few sections, bad links).
"""

from __future__ import annotations

import re
from typing import Any

import structlog
from bs4 import BeautifulSoup

from app.agents.digest import SECTION_ORDER, Digest, DigestItem
from app.agents.guards import find_urls, unsupported_numbers
from app.agents.nodes.summarize import EDITOR_KEY, apply_extractive, fallback_intro
from app.agents.ranking import lexical_similarity
from app.agents.state import Deps, GraphState
from app.email.render import render_email
from app.email.unsubscribe import unsubscribe_url

log = structlog.get_logger(__name__)

MIN_SECTIONS_WITH_CONTENT = 3
PREVIEW_EMAIL = "preview@example.com"
#: why_it_matters openers that signal filler instead of a concrete consequence.
GENERIC_OPENERS = (
    "practitioners should",
    "this is important",
    "it is worth noting",
    "it is important",
    "teams can now use this",
)
#: Model output that admits it has nothing to say instead of saying something.
_NON_ANSWER = re.compile(
    r"\bno (?:relevant |specific |further |additional )?(?:information|details|data)\b"
    r"|\bnot (?:provided|mentioned|specified|stated)\b|\bcannot (?:be )?determined?\b"
    r"|\bn/a\b",
    re.IGNORECASE,
)
#: why_it_matters lines this similar to another item's are treated as copies.
DUPLICATE_WHY_SIMILARITY = 0.7
#: Movement language that is only true when a previous ranking exists.
_MOVEMENT_CLAIM = re.compile(
    r"\b(?:up|down) from\b|\b(?:climb|rose|risen|jump|fell|fallen|drop|slip|surg)\w*"
    r"|\bmoved (?:up|down)\b|\brank(?:ing)? change\b",
    re.IGNORECASE,
)


def make_render_email(deps: Deps) -> Any:
    """Render a generic preview (personalisation happens at send time)."""

    async def render(state: GraphState) -> dict[str, Any]:
        settings = deps.settings
        rendered = render_email(
            state["digest"],
            settings,
            recipient_name="there",
            unsubscribe_link=unsubscribe_url(
                settings.public_base_url,
                PREVIEW_EMAIL,
                settings.unsubscribe_secret.get_secret_value(),
            ),
            sent_at=deps.clock(),
        )
        return {"rendered": rendered}

    return render


def _prose_problems(text: str, item: DigestItem, year: int) -> list[str]:
    problems: list[str] = []
    if urls := find_urls(text):
        problems.append(f"it contains a link ({urls[0]}); never write links")
    if numbers := unsupported_numbers(
        text, item.evidence, item.metrics.values(), current_year=year
    ):
        problems.append(
            f"it states {', '.join(numbers[:3])}, which does not appear in the item; "
            "only use numbers written in the item"
        )
    return problems


def check_digest(
    digest: Digest, html: str, allowed_extra_prefixes: tuple[str, ...]
) -> tuple[list[str], list[str], dict[str, list[str]]]:
    """Validate a digest + its rendered HTML.

    Returns:
        ``(fatal, issues, feedback)``. ``feedback`` maps item ids (or
        ``"editor"``) to problems the LLM should fix on a retry.
    """
    fatal: list[str] = []
    issues: list[str] = []
    feedback: dict[str, list[str]] = {}
    year = digest.window_end.year

    filled = [c for c in SECTION_ORDER if digest.sections.get(c)]
    if len(filled) < MIN_SECTIONS_WITH_CONTENT:
        fatal.append(
            f"only {len(filled)} section(s) have content; need {MIN_SECTIONS_WITH_CONTENT}"
        )
    for missing in set(SECTION_ORDER) - set(filled):
        issues.append(f"section '{missing.value}' is empty (no items collected)")

    for item in digest.items():
        if not item.llm_summarized:
            continue
        for field_name, text in (
            ("summary", item.summary),
            ("why_it_matters", item.why_it_matters),
        ):
            for problem in _prose_problems(text, item, year):
                feedback.setdefault(item.id, []).append(f"the {field_name} {problem}")
        if item.why_it_matters.lower().startswith(GENERIC_OPENERS):
            feedback.setdefault(item.id, []).append(
                "the why_it_matters is generic; name a concrete consequence specific to this item"
            )
        for field_name, text in (
            ("summary", item.summary),
            ("why_it_matters", item.why_it_matters),
        ):
            if match := _NON_ANSWER.search(text):
                feedback.setdefault(item.id, []).append(
                    f"the {field_name} is a non-answer ('{match.group(0)}'); say what the item "
                    "is from its title and text, and the most direct consequence of that"
                )
        if item.extra.get("movement") in ("baseline", "new"):
            claims = {
                m.group(0)
                for text in (item.summary, item.why_it_matters)
                for m in _MOVEMENT_CLAIM.finditer(text)
            }
            if claims:
                feedback.setdefault(item.id, []).append(
                    f"it describes a rank change ({', '.join(sorted(claims))}) but there is no "
                    "previous ranking; only state the current rank"
                )

    seen_why: list[str] = []
    for item in digest.items():
        if not item.llm_summarized or not item.why_it_matters:
            continue
        why = item.why_it_matters
        if "<" in why or "[" in why:
            feedback.setdefault(item.id, []).append(
                "the why_it_matters contains a template placeholder; write a real sentence"
            )
        elif any(lexical_similarity(why, other) >= DUPLICATE_WHY_SIMILARITY for other in seen_why):
            feedback.setdefault(item.id, []).append(
                "the why_it_matters repeats another item's sentence; write one specific to "
                "this item, using its own title and text"
            )
        seen_why.append(why)

    # Editor prose: the intro may draw on any item; picks only on their own item.
    everything = DigestItem(
        id="all",
        category=SECTION_ORDER[0],
        title="",
        url="https://x.invalid",
        source="",
        source_text=" ".join(i.evidence + " " + i.summary for i in digest.items()),
    )
    for problem in _prose_problems(digest.intro, everything, year):
        feedback.setdefault(EDITOR_KEY, []).append(f"the intro {problem}")
    for pick in digest.top_picks:
        picked = digest.item(pick.item_id)
        if picked is None:
            fatal.append(f"top pick refers to unknown item {pick.item_id}")
            continue
        grounded = picked.model_copy(update={"source_text": f"{picked.evidence} {picked.summary}"})
        for problem in _prose_problems(f"{pick.headline} {pick.blurb}", grounded, year):
            feedback.setdefault(EDITOR_KEY, []).append(
                f"the top-3 entry '{pick.headline[:50]}' {problem}"
            )

    # Every link in the email must come from collected data (or be our own footer link).
    allowed = digest.allowed_links()
    for anchor in BeautifulSoup(html, "html.parser").find_all("a"):
        href = str(anchor.get("href", ""))
        if href in allowed or href.startswith(allowed_extra_prefixes):
            continue
        fatal.append(f"link not from collected data: {href[:120]}")

    for key, problems in feedback.items():
        issues.extend(f"{key}: {p}" for p in problems)
    return fatal, issues, feedback


def make_quality_check(deps: Deps) -> Any:
    """Build the QC node."""

    async def quality_check(state: GraphState) -> dict[str, Any]:
        prefixes = (f"{deps.settings.public_base_url.rstrip('/')}/unsubscribe?",)
        fatal, issues, feedback = check_digest(state["digest"], state["rendered"].html, prefixes)
        attempts = state.get("qc_attempts", 0) + 1
        passed = not fatal and not feedback
        log.info(
            "quality_check",
            attempt=attempts,
            passed=passed,
            fatal=fatal,
            issues=issues[:10],
        )
        return {
            "qc_passed": passed,
            "qc_fatal": fatal,
            "qc_issues": issues,
            "qc_feedback": feedback,
            "qc_attempts": attempts,
        }

    return quality_check


def route_after_qc(state: GraphState, max_retries: int) -> str:
    """Pick the next step after QC."""
    if state.get("qc_fatal"):
        return "fail"
    if state.get("qc_passed"):
        return "pass"
    if state.get("fallback_applied"):
        return "fail"  # deterministic content still failing: give up
    if state.get("qc_attempts", 0) <= max_retries:
        return "retry"
    return "fallback"


def make_apply_fallback(deps: Deps) -> Any:
    """Replace prose that kept failing QC with source excerpts."""

    async def apply_fallback(state: GraphState) -> dict[str, Any]:
        digest: Digest = state["digest"].model_copy(deep=True)
        feedback = state.get("qc_feedback") or {}
        for item in digest.items():
            if item.id in feedback:
                apply_extractive(item)
        if EDITOR_KEY in feedback:
            digest.intro = fallback_intro(digest)
            for pick in digest.top_picks:
                picked = digest.item(pick.item_id)
                if picked is not None:
                    pick.headline, pick.blurb = picked.title, ""
            first = digest.item(digest.top_picks[0].item_id) if digest.top_picks else None
            digest.subject_headline = first.title if first else ""
        log.warning(
            "qc_fallback_applied",
            items=[k for k in feedback if k != EDITOR_KEY],
            editor=EDITOR_KEY in feedback,
        )
        return {"digest": digest, "fallback_applied": True, "qc_feedback": {}}

    return apply_fallback
