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


async def test_redo_with_only_a_note_sends_no_findings_and_no_revision(api):
    harness, client, session, project, fakes = api
    _, base = await completed_experiment_design(client, session, project)
    response = await client.post(
        f"{base}/send-back",
        json={"target_stage_key": "hypothesis", "note": "Too broad"},
        headers=csrf(session),
    )
    assert response.status_code == 200, response.text
    inputs = fakes["hypothesis"].requests[1].inputs
    assert inputs.revision is False
    assert inputs.prior_engine_run_id is None  # this engine does not reuse a prior run
    assert [(f.note, f.findings) for f in inputs.feedback] == [("Too broad", [])]
    async with harness.factory() as db:
        decision = await db.scalar(select(StageDecision).where(StageDecision.action == "send_back"))
        assert decision.payload["mode"] == "redo" and "findings" not in decision.payload


async def test_a_redo_after_a_revision_does_not_keep_the_revision(api):
    _, client, session, project, fakes = api
    run, base = await completed_experiment_design(client, session, project)
    revised = await client.post(
        f"{base}/send-back",
        json={"target_stage_key": "hypothesis", "findings": FINDINGS},
        headers=csrf(session),
    )
    assert revised.status_code == 200, revised.text
    stage = await current(client, project, run)
    assert stage["stage_key"] == "hypothesis" and stage["status"] == "RUNNING"
    stage_base = run_url(project, run, f"/stages/{stage['stage_run_id']}")
    approved = await client.post(
        f"{stage_base}/gates/{stage['open_gate']['gate_id']}",
        json={"action": "approve"},
        headers=csrf(session),
    )
    assert approved.status_code == 200, approved.text
    again = await client.post(
        f"{stage_base}/send-back",
        json={"target_stage_key": "hypothesis", "note": "Start over"},
        headers=csrf(session),
    )
    assert again.status_code == 200, again.text
    inputs = fakes["hypothesis"].requests[2].inputs
    assert inputs.revision is False
    assert [f.findings for f in inputs.feedback] == [[]]


@pytest.mark.parametrize(
    ("body", "mode", "has_findings"),
    [
        ({"findings": FINDINGS}, "revise", True),
        ({"note": "Too broad"}, "redo", False),
    ],
)
async def test_mode_defaults_to_revise_with_findings_and_redo_without(
    api, body, mode, has_findings
):
    harness, client, session, project, fakes = api
    _, base = await completed_experiment_design(client, session, project)
    response = await client.post(
        f"{base}/send-back",
        json={"target_stage_key": "hypothesis"} | body,
        headers=csrf(session),
    )
    assert response.status_code == 200, response.text
    inputs = fakes["hypothesis"].requests[1].inputs
    assert inputs.revision is (mode == "revise")
    assert bool(inputs.feedback[0].findings) is has_findings
    async with harness.factory() as db:
        decision = await db.scalar(select(StageDecision).where(StageDecision.action == "send_back"))
        assert decision.payload["mode"] == mode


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


async def test_revise_needs_a_published_artifact_to_revise(api):
    harness, client, session, project, fakes = api
    run, base = await completed_experiment_design(client, session, project)
    async with harness.factory() as db:
        row = await db.scalar(select(StageRun).where(StageRun.stage_key == "hypothesis"))
        row.config_snapshot = {
            k: v for k, v in row.config_snapshot.items() if k != "published_artifact_id"
        }
        await db.commit()
    response = await client.post(
        f"{base}/send-back",
        json={"target_stage_key": "hypothesis", "mode": "revise", "findings": FINDINGS},
        headers=csrf(session),
    )
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "REVISION_NOT_POSSIBLE"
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


async def test_a_rerun_of_a_failed_revision_starts_again_from_the_revised_run(api):
    # Live run 2026-10-21: a rerun named the failed revision as its prior run, which holds no
    # accepted artifact, so the revision could never succeed again.
    harness, client, session, project, fakes = api
    run, base = await completed_experiment_design(client, session, project)
    first_engine_run = next(iter(fakes["hypothesis"].states))
    sent = await client.post(
        f"{base}/send-back",
        json={"target_stage_key": "hypothesis", "findings": FINDINGS},
        headers=csrf(session),
    )
    assert sent.status_code == 200, sent.text
    async with harness.factory() as db:
        revision = (
            await db.scalars(
                select(StageRun)
                .where(StageRun.stage_key == "hypothesis")
                .order_by(StageRun.created_at.desc())
            )
        ).first()
    await fakes["hypothesis"].fail(revision.engine_run_id, "PLAN_PROVENANCE", "Plan differs")

    rerun = await client.post(
        run_url(project, run, f"/stages/{revision.id}/rerun"), json={}, headers=csrf(session)
    )
    assert rerun.status_code == 200, rerun.text
    inputs = fakes["hypothesis"].requests[-1].inputs
    assert inputs.revision is True
    assert inputs.prior_engine_run_id == first_engine_run
    assert [f.finding_id for f in inputs.feedback[0].findings] == ["R1", "R2"]


async def test_revise_is_refused_for_an_engine_without_a_revise_step(api):
    # Review 2026-10-21: the dataset engine has no revise entry; the findings were dropped.
    harness, client, session, project, fakes = api
    fakes["hypothesis"].capabilities = fakes["hypothesis"].capabilities.model_copy(
        update={"revises": False}
    )  # before the run: the Platform caches the capabilities
    run, base = await completed_experiment_design(client, session, project)
    response = await client.post(
        f"{base}/send-back",
        json={"target_stage_key": "hypothesis", "findings": FINDINGS},
        headers=csrf(session),
    )
    assert response.status_code == 409, response.text
    assert response.json()["error"]["code"] == "REVISION_NOT_SUPPORTED"


async def test_a_redo_with_findings_is_refused(api):
    # Review 2026-10-21: a redo dropped the findings and still answered 200.
    harness, client, session, project, fakes = api
    run, base = await completed_experiment_design(client, session, project)
    response = await client.post(
        f"{base}/send-back",
        json={"target_stage_key": "hypothesis", "mode": "redo", "findings": FINDINGS},
        headers=csrf(session),
    )
    assert response.status_code == 422, response.text
    assert response.json()["error"]["code"] == "FINDINGS_NEED_REVISE"
