from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from logos_contract import EVIDENCE_RECORDS

from management.research.models import ResearchRun, RunArtifact, StageRun
from management.research.pi.context import allowed_actions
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


async def send_back(client, session, base, target):
    return await client.post(
        f"{base}/send-back",
        json={"target_stage_key": target, "note": "again", "artifact_ids": []},
        headers=headers(session),
    )


async def test_a_send_back_from_a_stage_with_records_starts_a_new_round(api):
    harness, client, session, project, _ = api
    run, _, base = await experiment_design_completed(client, session, project)
    await publish_records(harness, base)
    assert await round_of(harness, run) == 1

    response = await send_back(client, session, base, "hypothesis")

    assert response.status_code == 200, response.text
    assert await round_of(harness, run) == 2


async def test_a_send_back_from_a_stage_without_records_keeps_the_round(api):
    harness, client, session, project, _ = api
    run, _, base = await experiment_design_completed(client, session, project)

    response = await send_back(client, session, base, "hypothesis")

    assert response.status_code == 200, response.text
    assert await round_of(harness, run) == 1


async def test_a_rerun_keeps_the_round(api):
    harness, client, session, project, _ = api
    run, _, base = await experiment_design_completed(client, session, project)
    await publish_records(harness, base)

    response = await send_back(client, session, base, "experiment_design")

    assert response.status_code == 200, response.text
    assert await round_of(harness, run) == 1


async def test_the_last_round_refuses_a_send_back_with_max_rounds_reached(api):
    harness, client, session, project, _ = api
    await harness.set_platform(max_rounds=1)
    run, _, base = await experiment_design_completed(client, session, project)
    await publish_records(harness, base)

    response = await send_back(client, session, base, "hypothesis")

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "MAX_ROUNDS_REACHED"
    assert await round_of(harness, run) == 1


def _allowed(*, has_records, round_, max_rounds=3):
    config = SimpleNamespace(stage_key="experiment_design", loop_back_to=["hypothesis"])
    app_state = SimpleNamespace(settings=SimpleNamespace(pipelines={"p": [config]}))
    run = SimpleNamespace(pipeline_key="p", iteration=1, interaction_mode="light", round=round_)
    stage_run = SimpleNamespace(stage_key="experiment_design", config_snapshot={})
    return {
        a.action: a.targets
        for a in allowed_actions(
            app_state,
            run,
            "stage_outcome",
            stage_run,
            max_iterations=3,
            max_rounds=max_rounds,
            has_records=has_records,
        )
    }


def test_the_pi_gets_no_loop_back_at_the_last_round():
    last = _allowed(has_records=True, round_=3)
    assert last["send_back"] == ["experiment_design"]  # the stage itself stays for a rerun
    assert "hypothesis" in _allowed(has_records=True, round_=2)["send_back"]
    assert "hypothesis" in _allowed(has_records=False, round_=3)["send_back"]


async def test_the_engine_request_carries_the_round(api):
    harness, client, session, project, fakes = api
    run, _, base = await experiment_design_completed(client, session, project)
    await publish_records(harness, base)
    assert {r.round for r in fakes["hypothesis"].requests} == {1}

    response = await send_back(client, session, base, "hypothesis")

    assert response.status_code == 200, response.text
    assert [r.round for r in fakes["hypothesis"].requests] == [1, 2]
