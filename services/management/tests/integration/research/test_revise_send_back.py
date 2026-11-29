import pytest
from sqlalchemy import select

from management.research.models import RunEvent, StageDecision, StageRun
from tests.fakes.engines import engine_overrides, install_fake_engines, seed_models
from tests.helpers.harness import open_harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS, create_project

FINDINGS = [
    {"locator": "item:H1/claim", "issue": "The claim is too broad", "suggestion": "Narrow it"},
    {"locator": "item:H2", "issue": "No baseline", "severity": "blocking", "category": "baseline"},
]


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


def csrf(session):
    return mutation_headers(session["csrf_token"])


def run_url(project, run, tail=""):
    return f"{PROJECTS}/{project['id']}/runs/{run['id']}{tail}"


async def current(client, project, run):
    return (await client.get(run_url(project, run))).json()["data"]["current_stage"]


async def completed_experiment_design(client, session, project):
    """Hypothesis accepted, experiment plan approved and left COMPLETED."""
    created = await client.post(
        f"{PROJECTS}/{project['id']}/runs",
        json={
            "problem": "Compare two retrieval methods",
            "intent": {"kind": "compare", "text": "Choose a retrieval method to use"},
            "domains": ["ml"],
            "interaction_mode": "light",
        },
        headers=csrf(session),
    )
    assert created.status_code == 201, created.text
    run = created.json()["data"]
    for _ in range(2):
        stage = await current(client, project, run)
        base = run_url(project, run, f"/stages/{stage['stage_run_id']}")
        gate = stage["open_gate"]["gate_id"]
        approved = await client.post(
            f"{base}/gates/{gate}", json={"action": "approve"}, headers=csrf(session)
        )
        assert approved.status_code == 200, approved.text
        if stage["stage_key"] == "hypothesis":
            body = {"selection": {"hypothesis_ids": ["H1"]}}
            accepted = await client.post(f"{base}/accept", json=body, headers=csrf(session))
            assert accepted.status_code == 200, accepted.text
    return run, base


async def published_id(harness, stage_key):
    async with harness.factory() as db:
        row = await db.scalar(select(StageRun).where(StageRun.stage_key == stage_key))
        return row.config_snapshot["published_artifact_id"]


async def test_revise_sends_findings_anchored_to_the_published_artifact(api):
    harness, client, session, project, fakes = api
    run, base = await completed_experiment_design(client, session, project)
    first_engine_run = next(iter(fakes["hypothesis"].states))
    anchor = await published_id(harness, "hypothesis")

    response = await client.post(
        f"{base}/send-back",
        json={"target_stage_key": "hypothesis", "mode": "revise", "findings": FINDINGS},
        headers=csrf(session),
    )
    assert response.status_code == 200, response.text

    inputs = fakes["hypothesis"].requests[1].inputs
    assert inputs.revision is True
    assert inputs.prior_engine_run_id == first_engine_run
    (feedback,) = inputs.feedback
    assert [f.finding_id for f in feedback.findings] == ["R1", "R2"]
    assert {f.anchor.artifact_id for f in feedback.findings} == {anchor}
    assert [f.anchor.locator for f in feedback.findings] == ["item:H1/claim", "item:H2"]
    assert {f.author for f in feedback.findings} == {"researcher"}
    assert [f.severity for f in feedback.findings] == ["major", "blocking"]
    assert feedback.findings[1].category == "baseline"
    assert feedback.findings[0].suggestion == "Narrow it"

    async with harness.factory() as db:
        decision = await db.scalar(select(StageDecision).where(StageDecision.action == "send_back"))
        assert decision.payload["mode"] == "revise"
        assert [f["finding_id"] for f in decision.payload["findings"]] == ["R1", "R2"]
        started = await db.scalar(select(RunEvent).where(RunEvent.type == "iteration.started"))
        assert started.payload["mode"] == "revise"
        assert [f["finding_id"] for f in started.payload["findings"]] == ["R1", "R2"]


async def test_revise_without_findings_and_without_a_note_is_refused(api):
    harness, client, session, project, fakes = api
    run, base = await completed_experiment_design(client, session, project)
    response = await client.post(
        f"{base}/send-back",
        json={"target_stage_key": "hypothesis", "mode": "revise", "note": "  "},
        headers=csrf(session),
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "REVISION_EMPTY"
    assert (await current(client, project, run))["status"] == "COMPLETED"
    assert len(fakes["hypothesis"].requests) == 1


async def test_a_finding_needs_a_locator_and_an_issue(api):
    _, client, session, project, _ = api
    _, base = await completed_experiment_design(client, session, project)
    response = await client.post(
        f"{base}/send-back",
        json={"target_stage_key": "hypothesis", "findings": [{"locator": "", "issue": "x"}]},
        headers=csrf(session),
    )
    assert response.status_code == 422


@pytest.mark.parametrize("how", ["required_schema", "engine_signal"])
async def test_a_stop_offers_redo_once_going_on_ended_the_same_way(api, how):
    harness, client, session, project, fakes = api
    if how == "required_schema":
        # The next stage needs an object the hypothesis stage never makes.
        needs = ["hypothesis.hypotheses/v2", "hypothesis.extra/v1"]
        fakes["experiment_design"].capabilities = fakes[
            "experiment_design"
        ].capabilities.model_copy(update={"input_schemas": needs, "required_input_schemas": needs})
    else:
        # The next engine requires nothing more, but the hypothesis engine says it made no
        # hand-off its contract declares: the same stop, from the engine's own signal.
        fakes["hypothesis"].primary_metadata = {
            "signals": [
                {
                    "kind": "stage_gap",
                    "refs": {"object": "next_stage_input"},
                    "detail": "hypothesis.extra/v1 was not made. The set is not met: no reason.",
                }
            ]
        }
    created = await client.post(
        f"{PROJECTS}/{project['id']}/runs",
        json={
            "problem": "Compare two retrieval methods",
            "intent": {"kind": "compare", "text": "Choose a retrieval method to use"},
            "domains": ["ml"],
            "interaction_mode": "light",
        },
        headers=csrf(session),
    )
    run = created.json()["data"]

    async def stop_and_send_back():
        stage = await current(client, project, run)
        base = run_url(project, run, f"/stages/{stage['stage_run_id']}")
        gate = stage["open_gate"]["gate_id"]
        approved = await client.post(
            f"{base}/gates/{gate}", json={"action": "approve"}, headers=csrf(session)
        )
        assert approved.status_code == 200, approved.text
        events = (await client.get(run_url(project, run, "/events"))).json()["data"]
        stop = [e["payload"] for e in events if e["type"] == "attention.required"][-1]
        assert stop["reason"] == "next_stage_input_missing"
        sent = await client.post(
            f"{base}/send-back",
            json={"target_stage_key": "hypothesis", "note": "Make what the next stage needs"},
            headers=csrf(session),
        )
        assert sent.status_code == 200, sent.text
        return stop["repair"]

    first = await stop_and_send_back()
    second = await stop_and_send_back()

    assert (first, second) == ("revise", "redo")
    async with harness.factory() as db:
        modes = [
            d.payload["mode"]
            for d in await db.scalars(
                select(StageDecision)
                .join(StageRun, StageRun.id == StageDecision.stage_run_id)
                .where(StageDecision.action == "send_back")
                .order_by(StageRun.iteration)
            )
        ]
    assert modes == ["revise", "redo"]
