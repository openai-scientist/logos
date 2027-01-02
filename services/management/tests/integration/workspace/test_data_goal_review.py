"""A goal correction belongs only to the reviewed Data run."""

from uuid import UUID

import pytest

from management.workspace.models import StudyRecord
from management.workspace.record import append_record, study_writes
from management.workspace.run_scope import requested_run
from management.workspace.runs import goal_review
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
