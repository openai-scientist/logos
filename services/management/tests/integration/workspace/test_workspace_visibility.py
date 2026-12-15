"""What a turn after an unfinished one is told (from the Study Record), what pauses a turn (the
project's budget), and what the data sandbox's tool says may be printed."""

from uuid import UUID

from logos_data.params import Params

from management.workspace.data.sandbox import disclosure
from management.workspace.record import append_record, study_writes
from management.workspace.turns import continuation
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import study, workspace


async def _events(harness, workspace_id: str, *events: dict) -> None:
    async with study_writes(harness.app.state) as db:
        for event in events:
            await append_record(
                db,
                UUID(workspace_id),
                kind=event["type"],
                payload=event,
                actor_kind="agent",
                actor_user_id=None,
            )


def _turn(turn_id: str, status: str | None) -> list[dict]:
    """A turn with one call that ran and one that did not end; no end when ``status`` is None."""
    events = [
        {"type": "turn.started", "turn_id": turn_id, "text": f"clean {turn_id}"},
        {"type": "tool.started", "turn_id": turn_id, "call_id": "a", "title": "Count rows",
         "why": "To size the data."},
        {"type": "tool.finished", "turn_id": turn_id, "call_id": "a", "status": "ran"},
        {"type": "tool.started", "turn_id": turn_id, "call_id": "b", "title": "Read ages",
         "why": "To check them."},
    ]  # fmt: skip
    if status is not None:
        events.append({"type": "turn.finished", "turn_id": turn_id, "status": status})
    return events


async def test_continue_gets_a_summary_after_an_incomplete_or_interrupted_turn(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client, steps=[])
        ws = await workspace(client, s)
    state, wid = harness.app.state, UUID(ws["id"])
    assert await continuation(state, wid, "continue") == "continue"  # nothing before

    await _events(harness, ws["id"], *_turn("t1", "incomplete"))
    told = await continuation(state, wid, "continue")
    assert "ended incomplete" in told and "clean t1" in told
    assert "Count rows (To size the data.): ran" in told
    assert "Read ages (To check them.): started, not finished" in told
    assert told.endswith("The researcher now says: continue")

    await _events(harness, ws["id"], *_turn("t2", "done"))
    assert await continuation(state, wid, "next") == "next"

    await _events(harness, ws["id"], *_turn("t3", None))  # its process died
    assert "ended interrupted" in await continuation(state, wid, "continue")
    # a turn still running in this process is not an interrupted one
    assert await continuation(state, wid, "go", frozenset({"t3"})) == "go"


def test_what_code_may_print_is_the_guardrail_with_the_data_cores_min_cell():
    policy = disclosure(5)
    assert policy.min_cell == Params().min_cell
    assert f"min_cell = {Params().min_cell}" in policy.policy()
