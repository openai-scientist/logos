"""A goal correction belongs only to the reviewed Data run."""

from uuid import UUID

import pytest
from agents.testing import assistant_message, function_call

from management.workspace.models import StudyRecord
from management.workspace.record import append_record, study_writes
from management.workspace.run_scope import requested_run
from management.workspace.runs import goal_review
from management.workspace.walk import GOES_ON
from tests.integration.workspace.helpers import agent_session, records, settle, turn
from tests.integration.workspace.test_workspace_run_contract import _done, _fresh, _runs


@pytest.mark.parametrize("action", ["update", "stop"])
async def test_goal_review(harness, action):
    async with harness.client() as client:
        study, workspace, _, version = await _fresh(harness, client)
        base = _runs(study, workspace)
        made = await client.post(
            base,
            headers=study.headers,
            json={
                "title": "Review",
                "purpose": "Forecast rentals",
                "aim": "explore",
                "inputs": [{"dataset_version_id": version}],
            },
        )
        assert made.status_code == 201
        await _done(harness)
        run = made.json()["data"]["id"]
        url = f"{base}/{run}"
        wid = UUID(workspace["id"])
        token = requested_run.set((wid, run))
        try:
            async with study_writes(harness.app.state, wid) as db:
                events = [
                    ("turn.started", {}),
                    ("data.goal_review", {"reason": "Wrong goal", "suggestion": "Study y"}),
                    ("turn.finished", {"status": "done"}),
                ]
                for kind, fields in events:
                    await append_record(
                        db,
                        wid,
                        kind=kind,
                        actor_kind="agent",
                        actor_user_id=None,
                        payload={"role": "assistant", "turn_id": "review", **fields},
                    )
        finally:
            requested_run.reset(token)
        review = (await client.get(url)).json()["data"]["goal_review"]
        decision = {"action": action, "seq": review["seq"]}
        if action == "update":
            decision["purpose"] = "Study y"
        stale = await client.post(
            f"{url}/goal-review", headers=study.headers, json={**decision, "seq": review["seq"] - 1}
        )
        assert stale.status_code == 409
        response = await client.post(f"{url}/goal-review", headers=study.headers, json=decision)
        assert response.status_code == 200, response.text
        detail = (await client.get(url)).json()["data"]
        assert not detail.get("goal_review")
        assert detail["status"] == ("stopped" if action == "stop" else "running")
        assert detail["purpose"] == ("Forecast rentals" if action == "stop" else "Study y")
        assert detail["datasets"] == made.json()["data"]["datasets"]


async def test_a_goal_put_before_the_researcher_waits_and_their_answer_goes_on(harness):
    """Live (0101-184708): the platform started another turn by itself, which took the card away;
    the assistant then waited for an answer nobody could give."""
    async with harness.client() as client:
        study, workspace, _, version = await _fresh(harness, client)
        base = _runs(study, workspace)
        harness.app.state.walks_carry_on = True
        study.model.extend([
            [function_call("data_review_goal", {"reason": "The table is simulated",
                                                "suggestion": "Study y"}, call_id="goal")],
            *[[assistant_message("I wait for your choice.")]] * 2,
        ])  # fmt: skip
        made = await client.post(
            base, headers=study.headers,
            json={"title": "Review", "purpose": "Choose for real clients", "aim": "explore",
                  "inputs": [{"dataset_version_id": version}]},
        )  # fmt: skip
        assert made.status_code == 201, made.text
        await _done(harness)
        session = await agent_session(client, study, workspace["id"])
        await turn(harness, client, study, workspace["id"], session["id"])
        await settle(harness)
        url = f"{base}/{made.json()['data']['id']}"
        review = (await client.get(url)).json()["data"]["goal_review"]
        assert review["suggestion"] == "Study y"
        assert GOES_ON not in [r.kind for r in await records(harness, workspace["id"])]
        study.model.extend([[assistant_message("On it.")]] * 8)
        response = await client.post(
            f"{url}/goal-review",
            headers=study.headers,
            json={"action": "update", "seq": review["seq"], "purpose": "Study y"},
        )
        assert response.status_code == 200, response.text
        await settle(harness)
        assert GOES_ON in [r.kind for r in await records(harness, workspace["id"])]


def test_legacy_goal_review_uses_the_last_assistant_turn_only():
    def event(seq, kind, **fields):
        payload = {"role": "assistant", "turn_id": "old", **fields}
        return StudyRecord(seq=seq, kind=kind, payload=payload)

    records = [
        event(1, "turn.started"),
        event(
            2,
            "message.done",
            text=(
                "The workspace still contains the previous dataset. "
                "Please upload or connect the intended data."
            ),
        ),
        event(3, "turn.finished", status="done"),
    ]
    assert goal_review(records)["seq"] == 2
    assert goal_review(records[:-1]) is None
    assert goal_review([*records, event(4, "run.goal_updated")]) is None
    assert goal_review([*records, event(4, "turn.started")]) is None
    records[1].payload["text"] = "Please upload or connect documentation."
    assert goal_review(records) is None
