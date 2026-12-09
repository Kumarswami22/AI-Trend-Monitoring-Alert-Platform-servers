"""Async HTTP client with retries, per-host rate limiting and a per-run cache.

All collectors share one :class:`HttpClient` per run, so rate limits are
enforced across collectors (e.g. the papers and benchmarks collectors both hit
Hugging Face), and identical GETs are served from an in-memory cache.
"""

from __future__ import annotations

import asyncio
import email.utils
import json
from collections.abc import Mapping
from datetime import UTC, datetime
from types import TracebackType
from typing import Any
from urllib.parse import urlsplit

import httpx
import structlog
from aiolimiter import AsyncLimiter
from tenacity import (
    AsyncRetrying,
    RetryCallState,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

log = structlog.get_logger(__name__)

# host -> (max requests, per seconds). Keeps us well within public API limits.
DEFAULT_RATE_LIMITS: dict[str, tuple[float, float]] = {
    "export.arxiv.org": (1, 3),  # arXiv asks for <= 1 request / 3 s
    "api.github.com": (9, 60),  # search API: 10/min unauthenticated
    "github.com": (1, 1),
    "hn.algolia.com": (5, 1),
    "oauth.reddit.com": (1, 1),
    "www.reddit.com": (1, 1),
    "huggingface.co": (5, 1),
}
DEFAULT_HOST_RATE: tuple[float, float] = (4, 1)
RETRYABLE_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504})
MAX_RETRY_AFTER_SECONDS = 30.0


class HttpError(Exception):
    """A request failed permanently (non-retryable status or retries exhausted)."""

    def __init__(self, message: str, *, status_code: int | None = None, url: str = "") -> None:
        super().__init__(message)
        self.status_code = status_code
        self.url = url


class RetryableStatusError(HttpError):
    """A transient HTTP status (429/5xx); retried, then surfaced if it persists."""

    def __init__(self, response: httpx.Response) -> None:
        super().__init__(
            f"HTTP {response.status_code} from {response.request.url}",
            status_code=response.status_code,
            url=str(response.request.url),
        )
        self.retry_after = _parse_retry_after(response.headers.get("Retry-After"))


def _parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        parsed = email.utils.parsedate_to_datetime(value)
        if parsed is None:
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        return max(0.0, (parsed - datetime.now(UTC)).total_seconds())


class HttpClient:
    """Thin resilience layer over :class:`httpx.AsyncClient`.

    Args:
        timeout: Per-request timeout in seconds.
        user_agent: Sent on every request (identify the bot honestly).
        max_attempts: Total attempts for retryable failures.
        backoff_initial: First exponential-backoff delay; set 0 in tests.
        rate_limits: Per-host ``(max_rate, period_seconds)`` overrides.
        default_rate: Limit for hosts not listed in ``rate_limits``.
        transport: Optional httpx transport (used by tests).
    """

    def __init__(
        self,
        *,
        timeout: float = 20.0,
        user_agent: str = "ai-trend-monitor/0.1",
        max_attempts: int = 3,
        backoff_initial: float = 1.0,
        rate_limits: Mapping[str, tuple[float, float]] | None = None,
        default_rate: tuple[float, float] = DEFAULT_HOST_RATE,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._client = httpx.AsyncClient(
            timeout=timeout,
            headers={"User-Agent": user_agent},
            follow_redirects=True,
            transport=transport,
        )
        self._max_attempts = max_attempts
        self._backoff_initial = backoff_initial
        self._rate_limits = {**DEFAULT_RATE_LIMITS, **(rate_limits or {})}
        self._default_rate = default_rate
        self._limiters: dict[str, AsyncLimiter] = {}
        self._cache: dict[str, str] = {}
        self._cache_locks: dict[str, asyncio.Lock] = {}

    # ------------------------------------------------------------ lifecycle
    async def __aenter__(self) -> HttpClient:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Close the underlying connection pool."""
        await self._client.aclose()

    # -------------------------------------------------------------- public
    async def request(
        self,
        method: str,
        url: str,
        *,
        params: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        data: Mapping[str, str] | None = None,
        auth: tuple[str, str] | None = None,
    ) -> httpx.Response:
        """Send a request with rate limiting and retries.

        Raises:
            HttpError: On a non-retryable status (e.g. 403/404) or once
                retries are exhausted.
        """
        retrying = AsyncRetrying(
            stop=stop_after_attempt(self._max_attempts),
            wait=self._wait,
            retry=retry_if_exception_type((httpx.TransportError, RetryableStatusError)),
            reraise=True,
        )
        try:
            async for attempt in retrying:
                with attempt:
                    await self._limiter_for(url).acquire()
                    response = await self._client.request(
                        method, url, params=params, headers=headers, data=data, auth=auth
                    )
                    if response.status_code in RETRYABLE_STATUS:
                        raise RetryableStatusError(response)
                    if response.is_error:
                        raise HttpError(
                            f"HTTP {response.status_code} from {response.request.url}",
                            status_code=response.status_code,
                            url=str(response.request.url),
                        )
                    return response
        except httpx.TransportError as exc:
            raise HttpError(f"{type(exc).__name__} for {url}: {exc}", url=url) from exc
        raise AssertionError("unreachable")  # pragma: no cover

    async def get_text(
        self,
        url: str,
        *,
        params: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        use_cache: bool = True,
    ) -> str:
        """GET ``url`` and return the body text (cached per client instance)."""
        key = str(httpx.URL(url, params=params))
        if not use_cache:
            return (await self.request("GET", url, params=params, headers=headers)).text
        lock = self._cache_locks.setdefault(key, asyncio.Lock())
        async with lock:  # concurrent identical GETs share one request
            if key not in self._cache:
                response = await self.request("GET", url, params=params, headers=headers)
                self._cache[key] = response.text
            return self._cache[key]

    async def get_json(
        self,
        url: str,
        *,
        params: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        use_cache: bool = True,
    ) -> Any:
        """GET ``url`` and decode JSON."""
        text = await self.get_text(url, params=params, headers=headers, use_cache=use_cache)
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise HttpError(f"Invalid JSON from {url}: {exc}", url=url) from exc

    # ------------------------------------------------------------- helpers
    def _limiter_for(self, url: str) -> AsyncLimiter:
        host = urlsplit(url).netloc.lower()
        if host not in self._limiters:
            rate, period = self._rate_limits.get(host, self._default_rate)
            self._limiters[host] = AsyncLimiter(rate, period)
        return self._limiters[host]

    def _wait(self, state: RetryCallState) -> float:
        exc = state.outcome.exception() if state.outcome else None
        if isinstance(exc, RetryableStatusError) and exc.retry_after is not None:
            delay = min(exc.retry_after, MAX_RETRY_AFTER_SECONDS)
        else:
            delay = wait_exponential_jitter(multiplier=self._backoff_initial, max=20)(state)
        if self._backoff_initial == 0:
            delay = 0.0
        log.debug("http_retry", attempt=state.attempt_number, delay=round(delay, 2), error=str(exc))
        return delay
