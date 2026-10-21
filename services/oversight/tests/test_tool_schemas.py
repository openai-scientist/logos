"""Every PI and Critic tool schema passes the shared client's request check (live: a charter failed
because one schema was refused, and the fakes never build a request)."""

from types import SimpleNamespace

import httpx
from logos_contract import OversightSettings
from logos_engine.llm import check_tools

from logos_oversight.tools import Session, critic_tools, pi_tools
from tests.helpers import job_meter


def test_every_tool_schema_passes_the_client_check():
    req = SimpleNamespace(settings=OversightSettings(), kind="stage_review", allowed=[], gate=None)
    s = Session(req=req, ws=None, meter=job_meter(), transport=httpx.MockTransport(lambda r: None))
    tools = [*pi_tools(s), *critic_tools(s)]
    assert tools
    check_tools(
        [
            {"type": "function", "function": {"name": t.name, "parameters": t.parameters}}
            for t in tools
        ]
    )
