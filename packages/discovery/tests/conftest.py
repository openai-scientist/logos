import json
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest

FIXTURES = Path(__file__).parent / "fixtures"


def fixture_text(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


def fixture_json(name: str):
    return json.loads(fixture_text(name))


Route = httpx.Response | Callable[[httpx.Request], httpx.Response]


@pytest.fixture
def make_client():
    """A client whose answers are a table of ``url -> response``; the query string is ignored.

    A request outside the table fails the test, so no test reaches the network.
    """
    clients: list[httpx.Client] = []

    def build(routes: dict[str, Route]) -> tuple[httpx.Client, list[httpx.Request]]:
        seen: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            key = str(request.url.copy_with(query=None))
            if key not in routes:
                raise AssertionError(f"unexpected request: {request.method} {request.url}")
            route = routes[key]
            return route(request) if callable(route) else route

        client = httpx.Client(transport=httpx.MockTransport(handler))
        clients.append(client)
        return client, seen

    yield build
    for client in clients:
        client.close()


def json_response(name: str, status: int = 200) -> httpx.Response:
    return httpx.Response(status, json=fixture_json(name))
