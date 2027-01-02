"""Shared HTTP plumbing for literature providers: retry, rate spacing, circuit breaker."""

from __future__ import annotations

import asyncio
import logging
import random
import time
from collections.abc import Awaitable, Callable
from typing import Any

import httpx

logger = logging.getLogger(__name__)

Sleep = Callable[[float], Awaitable[None]]
MAX_WAIT_SEC = 60.0
LONG_RETRY_AFTER_SEC = 300.0
_RETRYABLE_STATUS = frozenset({500, 502, 503, 504})
#: What a rate-limit error adds when the source was asked without an API key.
NO_KEY = "no API key configured"


class ProviderError(Exception):
    """A provider request failed after bounded retries."""


class CircuitBreaker:
    """Three-state breaker (closed, open, half-open) that stops hammering a limited API."""

    def __init__(
        self,
        name: str,
        *,
        threshold: int = 3,
        cooldown_sec: float = 120.0,
        max_cooldown: float = 600.0,
    ) -> None:
        self.name = name
        self._threshold = threshold
        self._initial_cooldown = cooldown_sec
        self._cooldown = cooldown_sec
        self._max_cooldown = max_cooldown
        self._state = "closed"
        self._failures = 0
        self._opened_at = 0.0

    @property
    def state(self) -> str:
        return self._state

    @property
    def blocks(self) -> bool:
        """Open and still cooling down: a request now would fail at once. Unlike :meth:`allow` it
        never moves the breaker to half-open."""
        return self._state == "open" and time.monotonic() - self._opened_at < self._cooldown

    def allow(self) -> bool:
        if self._state == "closed":
            return True
        if self._state == "open":
            if time.monotonic() - self._opened_at >= self._cooldown:
                self._state = "half_open"
                return True
            return False
        return True

    def on_success(self) -> None:
        self._failures = 0
        if self._state != "closed":
            logger.info("%s circuit breaker closed", self.name)
            self._state = "closed"
            self._cooldown = self._initial_cooldown

    def on_failure(self) -> bool:
        """Record one throttled query; returns True if the breaker is now open."""
        self._failures += 1
        if self._state == "half_open":
            self._cooldown = min(self._cooldown * 2, self._max_cooldown)
            self._trip()
            return True
        if self._failures >= self._threshold:
            self._trip()
            return True
        return False

    def open_for(self, seconds: float) -> None:
        """Open at once for ``seconds``, as the server asked (a quota that resets much later)."""
        self._cooldown = max(self._cooldown, seconds)
        self._trip()

    def _trip(self) -> None:
        self._state = "open"
        self._opened_at = time.monotonic()
        logger.warning("%s circuit breaker open for %.0fs", self.name, self._cooldown)


class RateSpacer:
    """Enforces a minimum interval between consecutive requests of one provider."""

    def __init__(self, min_interval: float, sleep: Sleep = asyncio.sleep) -> None:
        self._interval = min_interval
        self._sleep = sleep
        self._last = 0.0
        self._lock = asyncio.Lock()

    async def wait(self) -> None:
        async with self._lock:
            elapsed = time.monotonic() - self._last
            if elapsed < self._interval:
                await self._sleep(self._interval - elapsed)
            self._last = time.monotonic()


def _retry_after(response: httpx.Response, attempt: int) -> float:
    """How long the server asks to wait: the longer of ``Retry-After`` and when its quota resets
    (``X-RateLimit-Reset``, seconds from now or a Unix time), else a doubling backoff."""
    waits = []
    for name in ("Retry-After", "X-RateLimit-Reset"):
        try:
            value = float(response.headers.get(name) or "")
        except ValueError:
            continue
        # a reset given as a Unix time, not as seconds from now
        waits.append(max(0.0, value - time.time()) if value > 1e9 else value)
    return max(waits) if waits else float(2 ** (attempt + 1))


async def request_with_retry(
    client: httpx.AsyncClient,
    method: str,
    url: str,
    *,
    provider: str,
    params: dict[str, Any] | None = None,
    json: Any = None,
    headers: dict[str, str] | None = None,
    max_retries: int = 3,
    timeout: float = 30.0,  # noqa: ASYNC109 - forwarded to httpx, not an asyncio timeout
    breaker: CircuitBreaker | None = None,
    spacer: RateSpacer | None = None,
    sleep: Sleep = asyncio.sleep,
    keyed: bool = True,
) -> httpx.Response:
    """Send a request with bounded retries on 429/5xx/transport errors. ``keyed`` is False when
    the source runs without an API key, and a 429 then says so: the quota is the shared one.

    Raises :class:`ProviderError` when retries are exhausted or the error is not retryable.
    API keys must never be placed in ``url`` so error messages stay free of secrets.
    """
    last_error = "no attempt made"
    throttled = False  # the breaker counts a query once, however many attempts it takes
    for attempt in range(max(1, max_retries)):
        if breaker is not None and not breaker.allow():
            raise ProviderError(f"{provider}: circuit breaker open")
        if spacer is not None:
            await spacer.wait()
        try:
            response = await client.request(
                method, url, params=params, json=json, headers=headers, timeout=timeout
            )
        except httpx.TimeoutException:
            last_error = f"timeout after {timeout:.0f}s"
        except httpx.TransportError as exc:
            last_error = f"transport error: {type(exc).__name__}"
        else:
            status = response.status_code
            if status < 400:
                if breaker is not None:
                    breaker.on_success()
                return response
            if status == 429:
                last_error = "HTTP 429 (rate limited" + ("" if keyed else f"; {NO_KEY}") + ")"
                wait = _retry_after(response, attempt)
                if wait > LONG_RETRY_AFTER_SEC:
                    # Every later request would get the same answer until then: stop asking.
                    if breaker is not None:
                        breaker.open_for(wait)
                    raise ProviderError(
                        f"{provider}: {last_error}; its quota resets in {wait / 3600:.1f} h, "
                        "so it is not asked again before then"
                    )
                if breaker is not None and not throttled and breaker.on_failure():
                    raise ProviderError(f"{provider}: {last_error}; circuit breaker opened")
                throttled = True
                if attempt < max_retries - 1:
                    await sleep(min(wait, MAX_WAIT_SEC) + random.uniform(0, 0.2 * wait))
                continue
            if status in _RETRYABLE_STATUS:
                last_error = f"HTTP {status}"
            else:
                key = "x-api-key" in (headers or {}) or "api_key" in (params or {})
                refused = key and status in (401, 403)
                raise ProviderError(
                    f"{provider}: HTTP {status}" + (" (it refused the API key)" if refused else "")
                )
        if attempt < max_retries - 1:
            wait = min(2.0**attempt, MAX_WAIT_SEC)
            await sleep(wait + random.uniform(0, wait * 0.2))
    raise ProviderError(f"{provider}: {last_error} after {max_retries} attempts")
