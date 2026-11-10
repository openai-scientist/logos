"""A stage that failed on its input files is started again once with the files read again from
what the run holds; when they cannot be found it ends with a code that says what to do."""

from uuid import UUID

import pytest
from sqlalchemy import select

from management.research.models import RunArtifact, RunEvent, StageRun
from management.research.orchestrator import start_scheduled_stages
from tests.helpers.identity import mutation_headers
from tests.helpers.projects import PROJECTS
from tests.helpers.research import make_scheduled_stages_due, open_pipeline_api

MISSING_INPUT = (
    "step work failed: StepError: The run needs the hypothesis set as an input "
    "(hypothesis.hypotheses/v2). Run the hypothesis stage first."
)
DOWNLOAD_404 = "input artifact download failed: HTTP 404"


@pytest.fixture
async def at_design(tmp_path):
    """A run whose hypothesis stage is accepted and whose experiment design stage is running."""
    async with open_pipeline_api(tmp_path) as (harness, client, session, project, run, fakes):
        first = (await stages(harness, run))[-1]
        await fakes["hypothesis"].open_review_gate(first.engine_run_id)
        data = (await client.get(f"{PROJECTS}/{project['id']}/runs/{run['id']}")).json()["data"]
        current = data["current_stage"]
        url = f"{PROJECTS}/{project['id']}/runs/{run['id']}/stages/{current['stage_run_id']}"
        headers = mutation_headers(session["csrf_token"])
        gate = current["open_gate"]["gate_id"]
        approved = await client.post(
            f"{url}/gates/{gate}", json={"action": "approve"}, headers=headers
        )
        assert approved.status_code == 200, approved.text
        accepted = await client.post(
            f"{url}/accept", json={"selection": {"hypothesis_ids": ["H1"]}}, headers=headers
        )
        assert accepted.status_code == 200, accepted.text
        assert (await stages(harness, run))[-1].stage_key == "experiment_design"
        yield harness, client, project, run, fakes


async def stages(harness, run):
    async with harness.factory() as db:
        return list(
            await db.scalars(
                select(StageRun)
                .where(StageRun.research_run_id == UUID(run["id"]))
                .order_by(StageRun.created_at)
            )
        )


async def events(harness, run, event_type):
    async with harness.factory() as db:
        return list(
            await db.scalars(
                select(RunEvent).where(
                    RunEvent.run_id == UUID(run["id"]), RunEvent.type == event_type
                )
            )
        )


async def fail_design(harness, fakes, run, code, message, *, snapshot_without_refs=False):
    """Fail the running experiment design stage. With `snapshot_without_refs` its stored inputs
    hold a stale list of files, as a stage started before the accepted stage made its object."""
    latest = (await stages(harness, run))[-1]
    if snapshot_without_refs:
        async with harness.factory() as db:
            row = await db.get(StageRun, latest.id)
            row.config_snapshot = {
                **row.config_snapshot,
                "inputs": {**row.config_snapshot["inputs"], "artifacts": []},
            }
            await db.commit()
    await fakes["experiment_design"].fail(latest.engine_run_id, code, message)
    return latest


async def run_status(client, project, run):
    data = (await client.get(f"{PROJECTS}/{project['id']}/runs/{run['id']}")).json()["data"]
    return data["status"], data["recovery"]


async def start_due(harness, run):
    await make_scheduled_stages_due(harness, run["id"])
    await start_scheduled_stages(harness.app.state)


def hypothesis_refs(request):
    return [
        ref for ref in request.inputs.artifacts if ref.schema_id.startswith("hypothesis.hypotheses")
    ]


async def test_a_missing_input_heals_by_reading_the_files_again(at_design):
    harness, client, project, run, fakes = at_design
    design = fakes["experiment_design"]
    assert hypothesis_refs(design.requests[0])

    await fail_design(
        harness, fakes, run, "INVALID_PARAMS", MISSING_INPUT, snapshot_without_refs=True
    )

    assert len(await events(harness, run, "stage.healing")) == 1
    assert (await run_status(client, project, run))[0] == "running"
    await start_due(harness, run)
    assert len(design.requests) == 2
    assert hypothesis_refs(design.requests[1])  # the file the stored inputs lacked


async def test_without_healing_the_same_missing_input_fails_the_run(at_design):
    harness, client, project, run, fakes = at_design
    harness.app.state.settings.stage_max_heals = 0  # positive control: the rebuild is off

    await fail_design(
        harness, fakes, run, "INVALID_PARAMS", MISSING_INPUT, snapshot_without_refs=True
    )

    assert await events(harness, run, "stage.healing") == []
    assert len(fakes["experiment_design"].requests) == 1
    assert (await run_status(client, project, run))[0] == "failed"


async def test_a_missing_input_that_cannot_be_found_ends_with_a_clear_code(at_design):
    harness, client, project, run, fakes = at_design
    async with harness.factory() as db:
        accepted = (await stages(harness, run))[0]
        row = await db.get(StageRun, accepted.id)
        row.config_snapshot = {
            k: v for k, v in row.config_snapshot.items() if k != "published_artifact_id"
        }
        await db.commit()

    latest = await fail_design(
        harness, fakes, run, "INVALID_PARAMS", MISSING_INPUT, snapshot_without_refs=True
    )

    assert await events(harness, run, "stage.healing") == []
    assert len(await events(harness, run, "stage.heal_exhausted")) == 1
    async with harness.factory() as db:
        failure = (await db.get(StageRun, latest.id)).failure
    assert failure["code"] == "STAGE_INPUT_MISSING"
    assert "hypothesis set" in failure["message"] and "hypothesis stage" in failure["message"]
    status, recovery = await run_status(client, project, run)
    assert status == "failed" and recovery["reason"] == failure["message"]


async def test_a_404_on_a_stale_file_heals_and_a_second_404_ends_the_stage(at_design):
    harness, client, project, run, fakes = at_design
    design = fakes["experiment_design"]

    await fail_design(
        harness, fakes, run, "PLATFORM_ERROR", DOWNLOAD_404, snapshot_without_refs=True
    )
    assert len(await events(harness, run, "stage.healing")) == 1
    await start_due(harness, run)
    assert hypothesis_refs(design.requests[1])

    second = await fail_design(harness, fakes, run, "PLATFORM_ERROR", DOWNLOAD_404)

    assert len(await events(harness, run, "stage.healing")) == 1  # not retried again
    async with harness.factory() as db:
        assert (await db.get(StageRun, second.id)).failure["code"] == "INPUT_ARTIFACT_MISSING"
    assert (await run_status(client, project, run))[0] == "failed"


async def test_without_healing_the_same_404_fails_the_run(at_design):
    harness, client, project, run, fakes = at_design
    harness.app.state.settings.stage_max_heals = 0  # positive control: the rebuild is off

    await fail_design(
        harness, fakes, run, "PLATFORM_ERROR", DOWNLOAD_404, snapshot_without_refs=True
    )

    assert await events(harness, run, "stage.healing") == []
    assert (await run_status(client, project, run))[0] == "failed"


async def test_a_404_on_a_file_that_is_gone_ends_with_a_clear_code(at_design):
    harness, client, project, run, fakes = at_design
    async with harness.factory() as db:
        for artifact in await db.scalars(select(RunArtifact)):
            artifact.storage_key = "missing/" + artifact.storage_key
        await db.commit()

    latest = await fail_design(harness, fakes, run, "PLATFORM_ERROR", DOWNLOAD_404)

    assert await events(harness, run, "stage.healing") == []
    assert len(await events(harness, run, "stage.heal_exhausted")) == 1
    async with harness.factory() as db:
        failure = (await db.get(StageRun, latest.id)).failure
    assert failure["code"] == "INPUT_ARTIFACT_MISSING"
    assert "Send that stage back" in failure["message"]
    assert (await run_status(client, project, run))[0] == "failed"
