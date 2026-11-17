import httpx
import pytest

from management.connections.connectors.base import ConnectorError
from management.connections.connectors.http_source import PinnedHttp
from management.connections.connectors.network_guard import ResolvedHost

HOST = ResolvedHost(hostname="metrics.example.com", ip="203.0.113.7", port=9090)
BAD_REQUEST = ConnectorError("query_failed", "The server rejected the request")
TOKEN = "s3cret-token"


def pinned(handler, resolved: ResolvedHost = HOST, **options: object) -> PinnedHttp:
    return PinnedHttp(
        resolved,
        **{
            "scheme": "https",
            "connect_timeout": 1,
            "query_timeout": 1,
            "transport": httpx.MockTransport(handler),
        }
        | options,
    )


async def ask(http: PinnedHttp, max_bytes: int = 1000) -> dict:
    return await http.get_json(
        "/api/v1/labels", {"match[]": "up"}, max_bytes=max_bytes, bad_request=BAD_REQUEST
    )


async def test_the_request_goes_to_the_checked_ip_under_the_name_the_user_gave() -> None:
    seen: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"status": "success"})

    http = pinned(answer, base_path="/prometheus/", authorization=f"Bearer {TOKEN}")
    assert await ask(http) == {"status": "success"}

    (request,) = seen
    # The address is the IP: nothing is left for the client to look up.
    assert request.url.host == "203.0.113.7"
    assert request.url.port == 9090
    assert request.url.path == "/prometheus/api/v1/labels"
    assert request.url.params["match[]"] == "up"
    assert request.headers["host"] == "metrics.example.com:9090"
    assert request.headers["authorization"] == f"Bearer {TOKEN}"
    assert request.headers["accept-encoding"] == "identity"


async def test_a_redirect_is_refused_and_never_followed() -> None:
    asked: list[str] = []

    def answer(request: httpx.Request) -> httpx.Response:
        asked.append(str(request.url))
        return httpx.Response(302, headers={"Location": "http://169.254.169.254/latest/"})

    with pytest.raises(ConnectorError) as failed:
        await ask(pinned(answer, authorization=f"Bearer {TOKEN}"))
    assert failed.value.reason == "unreachable"
    assert "redirect" in failed.value.message
    assert "169.254" not in failed.value.message
    assert len(asked) == 1


async def test_reading_stops_once_the_answer_is_larger_than_allowed() -> None:
    sent = 0

    async def endless():
        nonlocal sent
        while True:
            sent += 1
            yield b"x" * 100

    with pytest.raises(ConnectorError) as failed:
        await ask(pinned(lambda request: httpx.Response(200, content=endless())), max_bytes=250)
    assert failed.value.reason == "source_too_large"
    # Three pieces pass the limit; the rest of the answer is never asked for.
    assert sent == 3
