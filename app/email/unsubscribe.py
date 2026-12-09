"""Stateless, HMAC-signed unsubscribe tokens.

``token = base64url(HMAC-SHA256(UNSUBSCRIBE_SECRET, email))[:32]``: no DB
table needed, unforgeable without the secret, and stable per address.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
from urllib.parse import urlencode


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
