"""Without the PI: a stage that completes without what the next stage needs is said so at the
completion, with the cause its engine gave, and a send-back of it to itself goes on from where it
stopped (revise) with that cause in the note."""

import pytest
from logos_contract.artifacts import Signal, SignalKind, SignalRefs
from sqlalchemy import select

from management.research.models import RunArtifact, RunEvent, StageDecision
from tests.fakes.engines import engine_overrides, install_fake_engines, seed_models
from tests.helpers.harness import open_harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS, create_project

SET = "hypothesis.set/v1"
CAUSE = "hypothesis.set/v1 was not made. Hypotheses is not met: 0 hypotheses; propose at least 2."


def _engine_signal() -> dict:
    return Signal(
        kind=SignalKind.stage_gap,
        layer="L2",
        severity="major",
        stage="hypothesis",
        refs=SignalRefs(object="next_stage_input"),
        info_tier="I0",
        detail=CAUSE,
    ).model_dump(mode="json")


@pytest.fixture
async def api(tmp_path):
    async with open_harness(tmp_path, **engine_overrides()) as harness:
        fakes = install_fake_engines(harness)
        for fake in fakes.values():
            fake.scripted()
        async with harness.client() as client:
            session = await login(harness, client, uid="owner", email="owner@example.com")
            project = await create_project(client, session)
            await seed_models(harness, session["user"]["id"])
            yield harness, client, session, project, fakes


def _require(harness, fakes, schemas) -> None:
    """The next engine declares these inputs as required (the client caches capabilities)."""
    fakes["experiment_design"].capabilities.required_input_schemas = schemas
    harness.app.state.engines.get("experiment_design")._capabilities = None


async def _completed_hypothesis(client, session, project):
    """A light run whose hypothesis stage is approved and left COMPLETED; returns its stage URL."""
    headers = mutation_headers(session["csrf_token"])
    created = await client.post(
        f"{PROJECTS}/{project['id']}/runs",
        json={
            "problem": "Compare two retrieval methods",
            "intent": {"kind": "compare", "text": "Choose a retrieval method to use"},
            "domains": ["ml"],
            "interaction_mode": "light",
        },
        headers=headers,
    )
    assert created.status_code == 201, created.text
    run_url = f"{PROJECTS}/{project['id']}/runs/{created.json()['data']['id']}"
    stage = (await client.get(run_url)).json()["data"]["current_stage"]
    base = f"{run_url}/stages/{stage['stage_run_id']}"
    gate = stage["open_gate"]["gate_id"]
    answer = {"action": "approve"}
    approved = await client.post(f"{base}/gates/{gate}", json=answer, headers=headers)
    assert approved.status_code == 200, approved.text
    return base, headers


async def _told(harness) -> list[dict]:
    async with harness.factory() as db:
        rows = await db.scalars(select(RunEvent).where(RunEvent.type == "attention.required"))
        return [r.payload for r in rows if r.payload.get("reason") == "next_stage_input_missing"]


async def _handoff_signals(harness) -> list[dict]:
    async with harness.factory() as db:
        rows = list(await db.scalars(select(RunArtifact).where(RunArtifact.is_primary)))
    return [
        s
        for row in rows
        for s in (row.artifact_metadata or {}).get("signals") or []
        if s["refs"].get("object") == "next_stage_input"
    ]


async def test_the_researcher_is_told_at_the_completion_with_the_engines_cause(api):
    harness, client, session, project, fakes = api
    _require(harness, fakes, [SET])
    fakes["hypothesis"].primary_metadata = {"signals": [_engine_signal()]}
    await _completed_hypothesis(client, session, project)
    (told,) = await _told(harness)
    assert told["missing"] == [SET] and f"Why: {CAUSE}" in told["text"]
    assert "goes on from where it stopped" in told["text"]
    (signal,) = await _handoff_signals(harness)  # the engine's and the Platform's are one
    assert signal["detail"] == told["text"]


async def test_with_the_input_present_the_completion_is_ordinary(api):
    # positive control: the same flow with nothing missing tells nothing about an input
    harness, client, session, project, fakes = api
    await _completed_hypothesis(client, session, project)
    assert await _told(harness) == [] and await _handoff_signals(harness) == []


async def test_a_send_back_for_a_missing_input_revises_with_the_cause(api):
    harness, client, session, project, fakes = api
    _require(harness, fakes, [SET])
    fakes["hypothesis"].primary_metadata = {"signals": [_engine_signal()]}
    base, headers = await _completed_hypothesis(client, session, project)
    first = next(iter(fakes["hypothesis"].states))
    sent = await client.post(
        f"{base}/send-back",
        json={"target_stage_key": "hypothesis", "note": "propose two"},
        headers=headers,
    )
    assert sent.status_code == 200, sent.text
    inputs = fakes["hypothesis"].requests[1].inputs
    assert inputs.revision is True and inputs.prior_engine_run_id == first
    (feedback,) = inputs.feedback
    assert CAUSE in feedback.note and feedback.note.endswith("propose two")
    async with harness.factory() as db:
        decision = await db.scalar(select(StageDecision).where(StageDecision.action == "send_back"))
    assert decision.payload["mode"] == "revise" and decision.payload["note"] == "propose two"


async def test_an_engine_that_cannot_revise_is_redone_as_before(api):
    # control: the revise needs an engine that revises; the message then says so
    harness, client, session, project, fakes = api
    _require(harness, fakes, [SET])
    fakes["hypothesis"].capabilities.revises = False
    harness.app.state.engines.get("hypothesis")._capabilities = None
    base, headers = await _completed_hypothesis(client, session, project)
    (told,) = await _told(harness)
    assert "so it can finish what is missing" in told["text"]
    sent = await client.post(
        f"{base}/send-back",
        json={"target_stage_key": "hypothesis", "note": "propose two"},
        headers=headers,
    )
    assert sent.status_code == 200, sent.text
    assert fakes["hypothesis"].requests[1].inputs.revision is False


async def test_without_a_missing_input_a_note_alone_still_redoes(api):
    # control: the default changes only for a stage that lacks what the next one needs
    harness, client, session, project, fakes = api
    base, headers = await _completed_hypothesis(client, session, project)
    sent = await client.post(
        f"{base}/send-back",
        json={"target_stage_key": "hypothesis", "note": "propose two"},
        headers=headers,
    )
    assert sent.status_code == 200, sent.text
    assert fakes["hypothesis"].requests[1].inputs.revision is False
