"""The researcher moves through the phases in order, and goes back with a recorded reason."""

import pytest

from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import (
    phases_url,
    records,
    workspace,
)
from tests.integration.workspace.test_workspace_prepare import (
    _prepared,
)


@pytest.fixture(autouse=True)
def _no_sandbox(harness: Harness):
    """No code of the agent runs here: a turn opens no container."""
    harness.app.state.workspace_sandbox = lambda: None


async def _progress(client, base: str) -> dict:
    response = await client.get(phases_url(base))
    assert response.status_code == 200, response.text
    return response.json()["data"]


def _current(progress: dict) -> dict:
    (now,) = [p for p in progress["phases"] if p["current"]]
    return now


async def test_the_researcher_moves_in_order_and_goes_back_with_a_recorded_reason(harness: Harness):
    async with harness.client() as client:
        s, ws, base = await _prepared(harness, client)
        skip = await client.post(
            phases_url(base), json={"to": "handoff", "summary": "Skip."}, headers=s.headers
        )
        assert skip.status_code == 422 and "cannot be left open" in skip.text
        forward = await client.post(
            phases_url(base), json={"to": "understand", "summary": "Read."}, headers=s.headers
        )
        assert forward.status_code == 201, forward.text
        back = await client.post(
            phases_url(base),
            json={"to": "intake", "summary": "Back.", "reason": "the seal must change"},
            headers=s.headers,
        )
        assert back.status_code == 201, back.text
        rows = await records(harness, ws["id"])
        now = _current(await _progress(client, base))
        empty = await workspace(client, s, name="No data yet")
        unchosen = _current(await _progress(client, f"{s.base}/{empty['id']}/data"))
    entered = [r.payload for r in rows if r.kind == "phase.entered"]
    assert [(e["phase"], e["reason"]) for e in entered] == [
        ("understand", None),
        ("intake", "the seal must change"),
    ]
    assert entered[-1]["by"] == str(rows[-1].actor_user_id)
    assert now["key"] == "intake"
    assert unchosen["key"] == "choose"  # a Workspace with no data yet is choosing it
    assert not [r for r in rows if r.kind == "phase.entered" and r.actor_kind == "agent"]
