"""A walk carries itself (``walk``): the researcher answers cards and never writes "go on"."""

from types import SimpleNamespace

import pytest
from agents.testing import assistant_message, function_call

from management.workspace.phases import going_on
from management.workspace.walk import GOES_ON, IN_A_PHASE, _moved_out, _stays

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


def _entered(rows):
    return [(r.payload["phase"], r.payload["by"]) for r in rows if r.kind == "phase.entered"]


async def test_a_study_that_does_not_leave_its_phase_is_moved_on_by_the_platform(walk):
    """One run did one more analysis after another in a phase it owed nothing more, was sent on
    three times and then stood still, with no report and no word to anybody (7380)."""
    steps = []
    for n in range(IN_A_PHASE + 1):
        steps += [_works(n), _said("Counted."), _said("Counted.")]
    rows, s = await walk(*steps, _said("Nothing here."), _said("Nothing here."))
    assert _entered(rows) == [("question", "platform")]
    # and the next turn is started in the new phase
    assert _count(rows) == IN_A_PHASE + 1


async def test_a_phase_whose_integrity_condition_is_open_is_never_left_for_the_assistant(
    walk, monkeypatch
):
    from management.workspace import phases

    real = phases.progress

    async def held(*args):
        found = await real(*args)
        for c in found["phases"][0]["exit"]:
            c |= {"minimum": True, "met": False, "integrity": True}
        return found

    monkeypatch.setattr(phases, "progress", held)
    steps = []
    for n in range(IN_A_PHASE + 1):
        steps += [_works(n), _said("Counted."), _said("Counted.")]
    rows, s = await walk(*steps)
    assert _count(rows) == IN_A_PHASE and not _entered(rows)


def test_a_study_is_moved_out_of_one_phase_once():
    """The assistant may go back: moved out again each time, the two would never end."""

    def rows(*said):
        return [SimpleNamespace(kind=k, payload=p) for k, p in reversed(said)]

    out = ("phase.entered", {"from_phase": "diagnose", "phase": "treat", "by": "platform"})
    back = ("phase.entered", {"from_phase": "treat", "phase": "diagnose", "by": "agent:assistant"})
    stays = [(GOES_ON, {})] * IN_A_PHASE
    again = rows(*stays, out, back, *stays)
    assert _stays(again) and _moved_out(again, "diagnose")
    assert _stays(rows(back, *stays)) and not _moved_out(rows(back, *stays), "diagnose")
    assert not _stays(rows(*stays, out))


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
