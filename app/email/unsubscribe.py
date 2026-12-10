"""Stateless, HMAC-signed unsubscribe tokens.

``token = base64url(HMAC-SHA256(UNSUBSCRIBE_SECRET, email))[:32]``: no DB
table needed, unforgeable without the secret, and stable per address.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
from urllib.parse import quote, urlencode

from app.config import Settings, UnsubscribeMethod


def make_token(email: str, secret: str) -> str:
    """Token proving the holder received mail at ``email``."""
    digest = hmac.new(secret.encode(), email.strip().lower().encode(), hashlib.sha256).digest()
    return base64.urlsafe_b64encode(digest).decode().rstrip("=")[:32]


def verify_token(email: str, token: str, secret: str) -> bool:
    """Constant-time check of an unsubscribe token."""
    return hmac.compare_digest(make_token(email, secret), token.strip())


def unsubscribe_url(base_url: str, email: str, secret: str) -> str:
    """Link placed in the email footer."""
    query = urlencode({"email": email.strip().lower(), "token": make_token(email, secret)})
    return f"{base_url.rstrip('/')}/unsubscribe?{query}"


def unsubscribe_mailto(sender: str, email: str, secret: str) -> str:
    """``mailto:`` link that asks the sender to remove ``email`` (token included for checks)."""
    canonical = email.strip().lower()
    body = (
        f"Please unsubscribe {canonical} from this newsletter.\n\n"
        f"Token: {make_token(canonical, secret)}"
    )
    query = urlencode({"subject": f"Unsubscribe {canonical}", "body": body}, quote_via=quote)
    return f"mailto:{sender}?{query}"


def unsubscribe_link(settings: Settings, email: str) -> str:
    """Footer and ``List-Unsubscribe`` target for ``email``.

    ``mailto`` (default) works without hosting anything: the reader emails the
    sender, who removes them (from ``SUBSCRIBERS``, or ``ai-trend-monitor
    unsubscribe --email .. --token ..``). ``link`` points at a page you host.
    """
    secret = settings.unsubscribe_secret.get_secret_value()
    if settings.unsubscribe_method is UnsubscribeMethod.MAILTO and settings.email_from:
        return unsubscribe_mailto(settings.email_from, email, secret)
    return unsubscribe_url(settings.public_base_url, email, secret)


def unsubscribe_prefixes(settings: Settings) -> tuple[str, ...]:
    """Link prefixes the quality check accepts besides collected-data URLs."""
    prefixes = [f"{settings.public_base_url.rstrip('/')}/unsubscribe?"]
    if settings.email_from:
        prefixes.append(f"mailto:{settings.email_from}?")
    return tuple(prefixes)
