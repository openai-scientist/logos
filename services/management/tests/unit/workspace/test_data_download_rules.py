"""A public dataset is downloaded over HTTPS, from an allowed host with a public address, up to a
size: anything else is refused and its bytes are dropped."""

import httpx
import pytest

from management.workspace.data import fetch

PUBLIC_IP = "93.184.216.34"


@pytest.mark.parametrize(
    ("url", "routes", "address", "reason"),
    [
        ("https://evil.example.com/a.csv", {}, PUBLIC_IP, "not in the allowed list"),
        ("http://www.openml.org/a.csv", {}, PUBLIC_IP, "only https"),
        ("https://www.openml.org/a.csv", {}, "10.0.0.7", "not public"),
        (
            "https://www.openml.org/a.csv",
            {"https://www.openml.org/a.csv": httpx.Response(
                302, headers={"location": "https://archive.ics.uci.edu/a.csv"})},
            PUBLIC_IP,
            "redirect to another host",
        ),
        (
            "https://www.openml.org/a.csv",
            {"https://www.openml.org/a.csv": httpx.Response(200, content=b"x" * 2048)},
            PUBLIC_IP,
            "larger than the limit",
        ),
    ],
)  # fmt: skip
async def test_a_download_outside_the_rules_is_refused_and_nothing_is_kept(
    url, routes, address, reason
):
    asked: list[str] = []

    def handle(request: httpx.Request) -> httpx.Response:
        asked.append(str(request.url))
        for prefix, response in routes.items():
            if str(request.url).startswith(prefix):
                return response
        return httpx.Response(200, content=b"a,b\n1,2\n")

    async def resolve(host: str, port: int) -> list[str]:
        return [address]

    getter = fetch.Fetcher(max_bytes=1024, transport=httpx.MockTransport(handle), resolver=resolve)
    with pytest.raises(fetch.FetchRefused, match=reason):
        await getter.get(url)
    # refused before a request, or after one whose bytes were dropped
    assert len(asked) <= 1
