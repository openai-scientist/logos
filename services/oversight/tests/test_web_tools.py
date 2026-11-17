"""The literature and dataset lookups: what they send, and how they survive a flaky public API."""

from types import SimpleNamespace

import httpx
from logos_contract import OversightSettings

from logos_oversight.tools import Session, read_tools
from tests.helpers import job_meter


def _tool(name: str, handler, **settings) -> object:
    req = SimpleNamespace(settings=OversightSettings(**settings))
    s = Session(req=req, ws=None, meter=job_meter(), transport=httpx.MockTransport(handler))
    return next(t for t in read_tools(s) if t.name == name).fn


async def test_literature_search_sends_no_api_key():
    seen = []

    def handler(request):
        seen.append(request.url.params)
        return httpx.Response(200, json={"results": []})

    await _tool("search_literature", handler)({"query": "label smoothing"})
    assert "api_key" not in seen[0]
