"""A walk carries itself (``walk``): the researcher answers cards and never writes "go on"."""

import pytest
from agents.testing import assistant_message, function_call

from management.workspace.walk import GOES_ON, IN_A_PHASE

from .helpers import agent_session, records, study, turn, workspace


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

        yield go


def _count(rows):
    return sum(r.kind == GOES_ON for r in rows)


async def test_a_turn_that_ends_with_work_left_is_followed_by_another(walk):
    rows, s = await walk(
        _said("The average is 3."), _said("That is all."),  # told once inside its turn
        _works(1), _said("Counted."), _said("Done."),
        _said("Nothing more."), _said("Nothing more."),
    )  # fmt: skip
    texts = [r.payload["text"] for r in rows if r.kind == "turn.started"]
    assert "ask_researcher, with options they can tap" in texts[1]
    # the second did something, so a third was started; that one did nothing: the walk rests
    assert _count(rows) == 2 and len(texts) == 3


async def test_a_study_that_does_not_leave_its_phase_waits_and_stops_spending(walk):
    steps = []
    for n in range(IN_A_PHASE + 1):
        steps += [_works(n), _said("Counted."), _said("Counted.")]
    rows, s = await walk(*steps)
    assert _count(rows) == IN_A_PHASE
    assert rows[-1].kind != "turn.started"


async def test_a_card_that_waits_is_the_researchers(walk):
    call = function_call("drop_rows", {"dataset": "d1", "rule": "age<0"}, call_id="q1")
    rows, _ = await walk([call])
    assert [r.payload["status"] for r in rows if r.kind == "turn.finished"] == ["waiting_approval"]
    assert _count(rows) == 0
