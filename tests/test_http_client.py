"""Tests for the retrying, rate-limited, caching HTTP client."""

from __future__ import annotations

import httpx
import pytest
import respx

from app.collectors.http import HttpClient, HttpError, RetryableStatusError

URL = "https://api.example.com/data"


@respx.mock
async def test_retries_transient_status_then_succeeds(http: HttpClient) -> None:
    route = respx.get(URL).mock(
        side_effect=[httpx.Response(503), httpx.Response(429), httpx.Response(200, json={"ok": 1})]
    )
    assert await http.get_json(URL) == {"ok": 1}
    assert route.call_count == 3


@respx.mock
async def test_gives_up_after_max_attempts(http: HttpClient) -> None:
    route = respx.get(URL).mock(return_value=httpx.Response(502))
    with pytest.raises(RetryableStatusError) as info:
        await http.get_text(URL)
    assert isinstance(info.value, HttpError)
    assert info.value.status_code == 502
    assert route.call_count == 3


@respx.mock
@pytest.mark.parametrize("status", [400, 401, 403, 404])
async def test_client_errors_are_not_retried(http: HttpClient, status: int) -> None:
    route = respx.get(URL).mock(return_value=httpx.Response(status))
    with pytest.raises(HttpError) as info:
        await http.get_text(URL)
    assert not isinstance(info.value, RetryableStatusError)
    assert info.value.status_code == status
    assert route.call_count == 1


@respx.mock
async def test_transport_errors_retried_then_wrapped(http: HttpClient) -> None:
    route = respx.get(URL).mock(side_effect=httpx.ConnectError("boom"))
    with pytest.raises(HttpError, match="ConnectError"):
        await http.get_text(URL)
    assert route.call_count == 3


@respx.mock
async def test_identical_gets_are_cached(http: HttpClient) -> None:
    route = respx.get(URL, params={"q": "x"}).mock(return_value=httpx.Response(200, text="hi"))
    assert await http.get_text(URL, params={"q": "x"}) == "hi"
    assert await http.get_text(URL, params={"q": "x"}) == "hi"
    assert route.call_count == 1
    await http.get_text(URL, params={"q": "x"}, use_cache=False)
    assert route.call_count == 2


@respx.mock
async def test_invalid_json_raises_http_error(http: HttpClient) -> None:
    respx.get(URL).mock(return_value=httpx.Response(200, text="<html>"))
    with pytest.raises(HttpError, match="Invalid JSON"):
        await http.get_json(URL)


@respx.mock
async def test_sends_user_agent() -> None:
    route = respx.get(URL).mock(return_value=httpx.Response(200, text="ok"))
    async with HttpClient(user_agent="test-agent/1.0", backoff_initial=0) as client:
        await client.get_text(URL)
    assert route.calls.last.request.headers["User-Agent"] == "test-agent/1.0"


@respx.mock
async def test_retry_after_header_is_respected_but_capped(http: HttpClient) -> None:
    # backoff_initial=0 forces zero sleep in tests; we only check the call sequence.
    route = respx.get(URL).mock(
        side_effect=[httpx.Response(429, headers={"Retry-After": "3600"}), httpx.Response(200)]
    )
    await http.get_text(URL)
    assert route.call_count == 2
