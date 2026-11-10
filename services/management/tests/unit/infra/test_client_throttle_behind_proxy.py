from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

from management.core.config import Settings
from management.core.middleware import RequestProtectionMiddleware

PROXY = "10.0.0.2"
START_PATH = "/api/v1/auth/email/start"
LIMIT = 2


async def _stub_app(scope, receive, send):
    await send({"type": "http.response.start", "status": 200, "headers": []})
    await send({"type": "http.response.body", "body": b""})


def _settings() -> Settings:
    return Settings(
        auth_session_rate_limit=LIMIT,
        auth_session_rate_window_seconds=60,
        _env_file=None,
    )


def _stack(*, trusted: str | None):
    app = RequestProtectionMiddleware(_stub_app, settings=_settings())
    return ProxyHeadersMiddleware(app, trusted_hosts=trusted) if trusted else app


async def _post(app, peer: str, forwarded: str | None = None) -> int:
    headers = [(b"content-length", b"0")]
    if forwarded is not None:
        headers.append((b"x-forwarded-for", forwarded.encode()))
    scope = {
        "type": "http",
        "method": "POST",
        "path": START_PATH,
        "headers": headers,
        "client": (peer, 40000),
        "scheme": "http",
    }
    status: list[int] = []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        if message["type"] == "http.response.start":
            status.append(message["status"])

    await app(scope, receive, send)
    return status[0]


async def _exhaust(app, peer: str, forwarded: str | None = None) -> None:
    for _ in range(LIMIT):
        assert await _post(app, peer, forwarded) == 200


async def test_email_start_throttle_gives_each_forwarded_client_a_bucket():
    app = _stack(trusted=PROXY)
    await _exhaust(app, PROXY, "203.0.113.1")
    assert await _post(app, PROXY, "203.0.113.1") == 429
    assert await _post(app, PROXY, "203.0.113.2") == 200


async def test_email_start_throttle_ignores_forged_header_from_untrusted_peer():
    app = _stack(trusted=PROXY)
    await _exhaust(app, "198.51.100.9", "203.0.113.1")
    statuses = [await _post(app, "198.51.100.9", f"203.0.113.{n}") for n in range(2, 12)]
    assert statuses == [429] * 10


async def test_email_start_throttle_uses_rightmost_untrusted_entry_through_proxy():
    app = _stack(trusted=PROXY)
    await _exhaust(app, PROXY, "forged-a, 203.0.113.1")
    # A different forged left entry does not give the same real client a new bucket.
    assert await _post(app, PROXY, "forged-b, 203.0.113.1") == 429
    assert await _post(app, PROXY, "forged-b, 203.0.113.2") == 200


async def test_email_start_throttle_without_proxy_middleware_shares_one_bucket():
    app = _stack(trusted=None)
    await _exhaust(app, PROXY, "203.0.113.1")
    assert await _post(app, PROXY, "203.0.113.2") == 429
