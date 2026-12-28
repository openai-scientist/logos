"""A walk carries itself (``walk``): the researcher answers cards and never writes "go on"."""

from types import SimpleNamespace

import pytest
from agents.testing import assistant_message, function_call

from management.workspace.phases import going_on
from management.workspace.walk import GOES_ON, IN_A_PHASE

from .helpers import agent_session, records, settle, study, turn, workspace


def _said(text):
    return [assistant_message(text)]


def _works(n):
    return [function_call("summarize", {"group": "a"}, call_id=f"w{n}")]


@pytest.fixture
async def walk(harness):
    harness.app.state.walks_carry_on = True
    async with harness.client() as client:
        s = await study(harness, client)
        ws = await workspace(client, s, kind="question", name="Q")
        harness.app.state.workspace_toolkits["question"] = harness.app.state.workspace_toolkits[
            "data"
        ]

        async def go(*steps):
            s.model.extend(steps)
            sess = await agent_session(client, s, ws["id"])
            await turn(harness, client, s, ws["id"], sess["id"])
            return await records(harness, ws["id"]), s

        go.client = client
        yield go


def _count(rows):
    return sum(r.kind == GOES_ON for r in rows)


async def test_a_study_that_does_not_leave_its_phase_waits_and_stops_spending(walk):
    steps = []
    for n in range(IN_A_PHASE + 1):
        steps += [_works(n), _said("Counted."), _said("Counted.")]
    rows, s = await walk(*steps)
    assert _count(rows) == IN_A_PHASE
    assert rows[-1].kind != "turn.started"


async def test_an_answered_card_is_the_researchers_act_and_the_walk_goes_on(harness, walk):
    """The answer is recorded under the assistant's name, whose turn waited for it."""
    steps = []
    for n in range(IN_A_PHASE):
        steps += [_works(n), _said("Counted."), _said("Counted.")]
    card = function_call("drop_rows", {"dataset": "d1", "rule": "age<0"}, call_id="q1")
    rows, s = await walk(*steps, [card])
    assert _count(rows) == IN_A_PHASE and rows[-1].kind != "walk.goes_on"
    asked = next(r for r in reversed(rows) if r.kind == "turn.started").payload["session_id"]
    s.model.extend([_said("Dropped."), _said("Dropped."), _said("No more."), _said("No more.")])
    answered = await walk.client.post(
        f"{s.base}/{rows[0].workspace_id}/sessions/{asked}/approvals", headers=s.headers,
        json={"decisions": [{"call_id": "q1", "approve": True}]},
    )  # fmt: skip
    assert answered.status_code == 202, answered.text
    await settle(harness)
    assert _count(await records(harness, str(rows[0].workspace_id))) > IN_A_PHASE


@pytest.mark.parametrize(("key", "left", "goes_on"), [
    ("literature", None, False), ("literature", "ask to hand on", True),
    ("handoff", None, False), ("handoff", "ask to hand on", True),
])  # fmt: skip
async def test_a_study_handed_on_has_nothing_left_in_any_phase(key, left, goes_on):
    """A frozen run handed on from its literature phase, was sent on by itself twice, and asked
    the researcher to hand on again what they had just approved: they left."""

    async def phase():
        return SimpleNamespace(key=key)

    async def handing_on():
        return left

    assert bool(await going_on(phase, "handoff", handing_on)()) is goes_on
