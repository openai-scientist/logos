from uuid import UUID, uuid4

import pytest
from logos_contract import EVIDENCE_RECORDS
from sqlalchemy import select

from management.research.models import ResearchRun, RunArtifact, StageRun
from management.research.pi.context import outcome_options
from tests.fakes.engines import engine_overrides, install_fake_engines, seed_models
from tests.helpers.harness import open_harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS, create_project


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


def headers(session):
    return mutation_headers(session["csrf_token"])


async def experiment_design_completed(client, session, project):
    """Hypothesis accepted, experiment plan approved and left COMPLETED."""
    created = await client.post(
        f"{PROJECTS}/{project['id']}/runs",
        json={
            "problem": "Compare two retrieval methods",
            "intent": {"kind": "compare", "text": "Choose a retrieval method to use"},
            "domains": ["ml"],
            "interaction_mode": "light",
        },
        headers=headers(session),
    )
    assert created.status_code == 201, created.text
    run = created.json()["data"]
    run_url = f"{PROJECTS}/{project['id']}/runs/{run['id']}"
    for stage_key in ("hypothesis", "experiment_design"):
        stage = (await client.get(run_url)).json()["data"]["current_stage"]
        assert stage["stage_key"] == stage_key
        base = f"{run_url}/stages/{stage['stage_run_id']}"
        gate = stage["open_gate"]["gate_id"]
        approved = await client.post(
            f"{base}/gates/{gate}", json={"action": "approve"}, headers=headers(session)
        )
        assert approved.status_code == 200, approved.text
        if stage_key == "hypothesis":
            body = {"selection": {"hypothesis_ids": ["H1"]}}
            accepted = await client.post(f"{base}/accept", json=body, headers=headers(session))
            assert accepted.status_code == 200, accepted.text
    return run, stage, base


async def publish_records(harness, base):
    """Give the completed experiment design stage an `evidence.records/v1` artifact."""
    stage_run_id = UUID(base.rsplit("/", 1)[1])
    async with harness.factory() as db:
        stage_run = await db.get(StageRun, stage_run_id)
        db.add(
            RunArtifact(
                run_id=stage_run.research_run_id,
                kind="other",
                stage_run_id=stage_run_id,
                schema_id=EVIDENCE_RECORDS,
                version=1,
                is_primary=False,
                filename="records.json",
                content_type="application/json",
                storage_key=f"test/{uuid4()}",
                size_bytes=2,
                sha256="0" * 64,
            )
        )
        await db.commit()


async def round_of(harness, run):
    async with harness.factory() as db:
        return (await db.get(ResearchRun, UUID(run["id"]))).round


async def pi_targets(harness, run, base):
    """The stages the PI is offered to send the completed stage back to."""
    async with harness.factory() as db:
        stage_run = await db.get(StageRun, UUID(base.rsplit("/", 1)[1]))
        row = await db.get(ResearchRun, UUID(run["id"]))
        return (await outcome_options(db, harness.app.state, row, stage_run))[0]


async def send_back(client, session, base, target):
    return await client.post(
        f"{base}/send-back",
        json={"target_stage_key": target, "note": "again", "artifact_ids": []},
        headers=headers(session),
    )


async def test_the_last_round_refuses_a_send_back_with_max_rounds_reached(api):
    harness, client, session, project, _ = api
    await harness.set_platform(max_rounds=1)
    run, _, base = await experiment_design_completed(client, session, project)
    await publish_records(harness, base)

    response = await send_back(client, session, base, "hypothesis")

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "MAX_ROUNDS_REACHED"
    assert await round_of(harness, run) == 1


async def test_a_new_evidence_round_is_held_by_max_rounds_not_by_max_iterations(api, tmp_path):
    harness, client, session, project, _ = api
    await harness.set_platform(max_iterations=1, max_rounds=3)
    run, _, base = await experiment_design_completed(client, session, project)
    await publish_records(harness, base)
    # the records the stage published, readable where the run's storage keeps them
    async with harness.factory() as db:
        keys = [
            a.storage_key
            for a in (await db.scalars(select(RunArtifact))).all()
            if a.schema_id == EVIDENCE_RECORDS
        ]
    for key in keys:
        held = tmp_path / "storage" / key
        held.parent.mkdir(parents=True, exist_ok=True)
        held.write_text("{}")

    assert "hypothesis" in await pi_targets(harness, run, base)
    response = await send_back(client, session, base, "hypothesis")

    assert response.status_code == 200, response.text
    assert await round_of(harness, run) == 2


async def test_a_send_back_that_starts_no_round_is_held_by_max_iterations(api):
    harness, client, session, project, _ = api
    await harness.set_platform(max_iterations=1, max_rounds=3)
    run, _, base = await experiment_design_completed(client, session, project)

    assert "hypothesis" not in await pi_targets(harness, run, base)
    response = await send_back(client, session, base, "hypothesis")

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "MAX_ITERATIONS_REACHED"
