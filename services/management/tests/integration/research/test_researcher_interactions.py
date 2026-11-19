from uuid import UUID

import pytest
from sqlalchemy import select

from management.research.engines.client import EngineRejected, EngineUnavailable
from management.research.models import StageDecision, StageRun
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import add_member
from tests.helpers.research import open_pipeline_api


@pytest.fixture
async def interaction(tmp_path):
    async with open_pipeline_api(tmp_path) as state:
        yield state


def base(state):
    return (
        f"/api/v1/projects/{state[3]['id']}/runs/{state[4]['id']}/stages/"
        f"{state[4]['current_stage']['stage_run_id']}"
    )


async def stage(state):
    async with state[0].factory() as db:
        return await db.get(StageRun, UUID(state[4]["current_stage"]["stage_run_id"]))


async def question(state):
    row = await stage(state)
    return await state[5]["hypothesis"].open_question_gate(
        row.engine_run_id, step_key="scope", options=["a", "b"], default="a"
    )


async def answer(state, gate, payload):
    return await state[1].post(
        base(state) + f"/gates/{gate.gate_id}",
        json=payload,
        headers=mutation_headers(state[2]["csrf_token"]),
    )


async def test_light_answers_question_gate(interaction):
    gate = await question(interaction)
    response = await answer(interaction, gate, {"action": "answer", "option_id": "b"})
    assert response.status_code == 200, response.text
    assert (await stage(interaction)).open_gate is None
    async with interaction[0].factory() as db:
        decision = (await db.scalars(select(StageDecision))).one()
        assert decision.action == "answer_gate" and decision.payload["option_id"] == "b"
        # the answer keeps the decision it answered, so the project record can say what was decided
        assert decision.payload["question"] == gate.prompt.splitlines()[0]


async def test_the_runs_open_gate_carries_the_data_of_its_question(interaction):
    """What a question carries as data reaches the client on the run's open gate, as stored."""
    data = {"records": [{"id": "adjustment_set:H1#1", "kind": "adjustment_set", "value": ["a"]}]}
    row = await stage(interaction)
    gate = await interaction[5]["hypothesis"].open_question_gate(
        row.engine_run_id, step_key="scope", options=["a", "b"], default="a", data=data
    )
    url = f"/api/v1/projects/{interaction[3]['id']}/runs/{interaction[4]['id']}"
    run = (await interaction[1].get(url)).json()["data"]
    open_gate = run["current_stage"]["open_gate"]
    assert (open_gate["gate_id"], open_gate["data"]) == (gate.gate_id, data)
    assert (await stage(interaction)).open_gate["data"] == data


async def test_invalid_option_422(interaction):
    gate = await question(interaction)
    interaction[5]["hypothesis"].set_unreachable(True)
    response = await answer(interaction, gate, {"action": "answer", "option_id": "other"})
    assert response.status_code == 422, response.text
    assert response.json()["error"]["code"] == "GATE_OPTION_INVALID"
    async with interaction[0].factory() as db:
        assert (await db.scalars(select(StageDecision))).all() == []


async def test_pending_gate_retry_keeps_original_decision_maker(interaction, monkeypatch):
    harness, client, manager, project, _, fakes = interaction
    row = await stage(interaction)
    gate = await fakes["hypothesis"].open_review_gate(row.engine_run_id)
    engine = harness.app.state.engines.get("hypothesis")
    original = engine.answer_gate
    first = True

    async def lose_ack(*args, **kwargs):
        nonlocal first
        result = await original(*args, **kwargs)
        if first:
            first = False
            raise EngineUnavailable("Lost acknowledgement after the engine applied the answer")
        return result

    monkeypatch.setattr(engine, "answer_gate", lose_ack)
    payload = {"action": "comment", "findings": [finding(gate.artifact_ids[0])]}
    assert (await answer(interaction, gate, payload)).status_code == 503
    async with harness.client() as researcher_client:
        researcher = await login(
            harness, researcher_client, uid="researcher", email="researcher@example.com"
        )
        await add_member(client, manager, project["id"], "researcher@example.com", "researcher")
        retried = await researcher_client.post(
            base(interaction) + f"/gates/{gate.gate_id}",
            json=payload,
            headers=mutation_headers(researcher["csrf_token"]),
        )
    assert retried.status_code == 200, retried.text
    async with harness.factory() as db:
        decision = (await db.scalars(select(StageDecision))).one()
        assert decision.status == "applied"
        assert decision.decided_by_user_id == UUID(manager["user"]["id"])


async def test_a_resent_answer_the_engine_already_applied_stays_applied(interaction, monkeypatch):
    harness, *_, fakes = interaction
    row = await stage(interaction)
    gate = await fakes["hypothesis"].open_review_gate(row.engine_run_id)
    engine = harness.app.state.engines.get("hypothesis")
    original = engine.answer_gate
    calls = 0

    async def applied_then_refused(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            await original(*args, **kwargs)  # the engine applies it; the reply is lost
            raise EngineUnavailable("Lost acknowledgement after the engine applied the answer")
        raise EngineRejected(409, "GATE_NOT_OPEN", "the gate is closed")

    monkeypatch.setattr(engine, "answer_gate", applied_then_refused)
    payload = {"action": "comment", "findings": [finding(gate.artifact_ids[0])]}
    assert (await answer(interaction, gate, payload)).status_code == 503
    retried = await answer(interaction, gate, payload)
    assert retried.status_code == 200, retried.text
    async with harness.factory() as db:
        decision = (await db.scalars(select(StageDecision))).one()
        assert decision.status == "applied"


def finding(artifact_id):
    return {
        "finding_id": "researcher-1",
        "anchor": {"artifact_id": artifact_id, "locator": "H1"},
        "severity": "major",
        "issue": "Clarify the baseline",
        "author": "reviewer",
    }


async def test_comment_forwards_findings_to_engine(interaction):
    row = await stage(interaction)
    gate = await interaction[5]["hypothesis"].open_review_gate(row.engine_run_id)
    response = await answer(
        interaction, gate, {"action": "comment", "findings": [finding(gate.artifact_ids[0])]}
    )
    assert response.status_code == 200, response.text
    async with interaction[0].factory() as db:
        decision = (await db.scalars(select(StageDecision))).one()
        assert decision.payload["findings"][0]["author"] == "researcher"
        assert decision.decided_by_user_id == UUID(interaction[2]["user"]["id"])
    assert (await stage(interaction)).phase == "revising"
    retried = await answer(
        interaction, gate, {"action": "comment", "findings": [finding(gate.artifact_ids[0])]}
    )
    assert retried.status_code == 200


async def test_engine_rejection_reason_reaches_the_client(interaction, monkeypatch):
    harness, *_, fakes = interaction
    row = await stage(interaction)
    gate = await fakes["hypothesis"].open_review_gate(row.engine_run_id)

    async def reject(*args, **kwargs):
        raise EngineRejected(422, "VALIDATION_ERROR", "token_allowance_exhausted")

    monkeypatch.setattr(harness.app.state.engines.get("hypothesis"), "answer_gate", reject)
    payload = {"action": "comment", "findings": [finding(gate.artifact_ids[0])]}
    response = await answer(interaction, gate, payload)
    assert response.status_code == 422
    assert "token_allowance_exhausted" in response.json()["message"]


async def test_review_history_lists_rounds(interaction):
    row = await stage(interaction)
    fake = interaction[5]["hypothesis"]
    gate = await fake.open_review_gate(row.engine_run_id)
    fake.scripted()
    body = finding(gate.artifact_ids[0]) | {"author": "researcher"}
    assert (
        await answer(interaction, gate, {"action": "comment", "findings": [body]})
    ).status_code == 200
    await fake._upload(
        row.engine_run_id,
        "review.findings/v1",
        b'{"round":2,"reviewed_artifact_id":"a2","findings":[],"passed":true}',
        review_round=2,
    )
    response = await interaction[1].get(base(interaction) + "/reviews")
    assert response.status_code == 200, response.text
    rounds = response.json()["data"]
    assert [item["review_round"] for item in rounds] == [1, 2]
    assert [a["schema_id"] for a in rounds[0]["artifacts"]] == ["review.findings/v1"]
    # Round 2 holds the researcher's comment and the engine's new report.
    assert [a["schema_id"] for a in rounds[1]["artifacts"]] == ["review.findings/v1"] * 2
    ids = {a["artifact_id"] for item in rounds for a in item["artifacts"]}
    assert len(ids) == 3
