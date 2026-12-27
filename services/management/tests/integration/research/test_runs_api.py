import pytest
from httpx import AsyncClient

from tests.helpers.datasets import upload_dataset
from tests.helpers.harness import Harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS, add_member, create_project
from tests.helpers.research import (
    MAX_BUDGET,
    RUN_BUDGET,
    ready_project,
    report,
    seed_artifact,
    start_run,
)


async def project_status(client: AsyncClient, project_id: str) -> str:
    return (await client.get(f"{PROJECTS}/{project_id}")).json()["data"]["status"]


@pytest.mark.asyncio
async def test_run_goes_from_start_through_review_to_results(harness: Harness) -> None:
    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="owner@example.com")
        project, version = await ready_project(client, session)
        runs = f"{PROJECTS}/{project['id']}/runs"

        started = await start_run(client, session, project["id"], version["id"])
        assert started.status_code == 201, started.text
        run = started.json()["data"]
        assert run["status"] == "running"
        assert run["token_budget"] == RUN_BUDGET and run["tokens_used"] == 0
        assert run["pipeline_key"] == "default"
        assert run["current_stage"]["engine_key"] == "hypothesis"
        assert await project_status(client, project["id"]) == "researching"

        await report(client, run["id"], status="awaiting_review", tokens_used=420)
        assert await project_status(client, project["id"]) == "needs_review"
        await report(client, run["id"], status="awaiting_review", tokens_used=400)
        current = (await client.get(f"{runs}/{run['id']}")).json()["data"]
        assert current["status"] == "awaiting_review"
        assert current["tokens_used"] == 420  # the reported tokens never go down

        await report(client, run["id"], status="completed", tokens_used=3_100)
        done = (await client.get(f"{runs}/{run['id']}")).json()["data"]
        assert done["status"] == "completed"
        assert done["tokens_used"] == 3_100
        assert done["finished_at"] is not None
        assert await project_status(client, project["id"]) == "data_ready"

        audit = await client.get("/api/v1/audit", params={"project_id": project["id"]})
        actions = [item["action"] for item in audit.json()["data"]]
        assert "run.created" in set(actions)

        # With no run in progress the project can start another.
        assert (await start_run(client, session, project["id"], version["id"])).status_code == 201


@pytest.mark.asyncio
async def test_run_inputs_are_checked_and_a_server_without_engines_answers_503(
    harness: Harness,
) -> None:
    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="owner@example.com")
        project = await create_project(client, session)
        version = (await upload_dataset(client, session, project["id"])).json()["data"][
            "latest_version"
        ]

        short = await client.post(
            f"{PROJECTS}/{project['id']}/runs",
            json={"topic": "Short", "domains": ["education"]},
            headers=mutation_headers(session["csrf_token"]),
        )
        assert short.status_code == 422
        no_domains = await start_run(client, session, project["id"], version["id"], domains=[])
        assert no_domains.status_code == 422
        assert no_domains.json()["error"]["code"] == "VALIDATION_ERROR"

        over = await start_run(
            client, session, project["id"], version["id"], token_budget=MAX_BUDGET + 1
        )
        assert over.status_code == 422
        assert over.json()["error"]["code"] == "BUDGET_OUT_OF_RANGE"
        assert (await client.get(f"{PROJECTS}/{project['id']}/runs")).json()["data"] == []
        zero = await start_run(client, session, project["id"], version["id"], token_budget=0)
        assert zero.status_code == 422

        harness.app.state.settings.engines = {}
        unconfigured = await start_run(client, session, project["id"], version["id"])
        assert unconfigured.status_code == 503
        assert unconfigured.json()["error"]["code"] == "ENGINE_NOT_CONFIGURED"
        assert (await client.get(f"{PROJECTS}/{project['id']}/runs")).json()["data"] == []


@pytest.mark.asyncio
async def test_result_files_download_as_attachments_only(harness: Harness) -> None:
    async with harness.client() as client, harness.client() as outsider_client:
        session = await login(harness, client, uid="owner", email="owner@example.com")
        await login(harness, outsider_client, uid="outsider", email="outsider@example.com")
        project, version = await ready_project(client, session)
        run = (await start_run(client, session, project["id"], version["id"])).json()["data"]
        base = f"{PROJECTS}/{project['id']}/runs/{run['id']}/artifacts"

        await seed_artifact(
            harness, run["id"], filename="report.html", body=b"<script>alert(1)</script>"
        )

        listed = (await client.get(base)).json()["data"]
        assert [item["filename"] for item in listed] == ["report.html"]
        download = await client.get(f"{base}/{listed[0]['id']}/download")
        assert download.status_code == 200
        assert download.headers["content-disposition"].startswith("attachment;")
        assert download.headers["x-content-type-options"] == "nosniff"

        assert (await outsider_client.get(base)).status_code == 404
        assert (await outsider_client.get(f"{base}/{listed[0]['id']}/download")).status_code == 404


@pytest.mark.asyncio
async def test_run_permissions_and_project_completion(harness: Harness) -> None:
    async with (
        harness.client() as manager_client,
        harness.client() as researcher_client,
        harness.client() as reviewer_client,
        harness.client() as outsider_client,
    ):
        manager = await login(harness, manager_client, uid="manager", email="manager@example.com")
        researcher = await login(
            harness, researcher_client, uid="researcher", email="researcher@example.com"
        )
        reviewer = await login(
            harness, reviewer_client, uid="reviewer", email="reviewer@example.com"
        )
        await login(harness, outsider_client, uid="outsider", email="outsider@example.com")
        project, version = await ready_project(manager_client, manager)
        await add_member(
            manager_client, manager, project["id"], "researcher@example.com", "researcher"
        )
        await add_member(manager_client, manager, project["id"], "reviewer@example.com", "reviewer")
        runs = f"{PROJECTS}/{project['id']}/runs"

        denied = await start_run(reviewer_client, reviewer, project["id"], version["id"])
        assert denied.status_code == 403
        started = await start_run(researcher_client, researcher, project["id"], version["id"])
        assert started.status_code == 201, started.text
        run = started.json()["data"]

        assert (await reviewer_client.get(runs)).status_code == 200
        assert (await outsider_client.get(runs)).status_code == 404
        assert (await outsider_client.get(f"{runs}/{run['id']}")).status_code == 404

        await report(manager_client, run["id"], status="awaiting_review")
        second = await start_run(researcher_client, researcher, project["id"], version["id"])
        assert second.status_code == 409
        assert second.json()["error"]["code"] == "RUN_ACTIVE"

        complete = f"{PROJECTS}/{project['id']}/complete"
        busy = await manager_client.post(complete, headers=mutation_headers(manager["csrf_token"]))
        assert busy.status_code == 409
        assert busy.json()["error"]["code"] == "RUN_ACTIVE"

        await report(manager_client, run["id"], status="failed", message="cap reached")
        not_manager = await researcher_client.post(
            complete, headers=mutation_headers(researcher["csrf_token"])
        )
        assert not_manager.status_code == 403
        done = await manager_client.post(complete, headers=mutation_headers(manager["csrf_token"]))
        assert done.status_code == 200, done.text
        assert done.json()["data"]["status"] == "completed"

        blocked = await start_run(manager_client, manager, project["id"], version["id"])
        assert blocked.status_code == 409
        assert blocked.json()["error"]["code"] == "PROJECT_COMPLETED"

        reopened = await manager_client.post(
            f"{PROJECTS}/{project['id']}/reopen", headers=mutation_headers(manager["csrf_token"])
        )
        assert reopened.json()["data"]["status"] == "data_ready"


@pytest.mark.asyncio
async def test_a_project_manager_can_abandon_a_run_that_cannot_finish(harness: Harness) -> None:
    async with harness.client() as manager_client, harness.client() as researcher_client:
        manager = await login(harness, manager_client, uid="manager", email="manager@example.com")
        researcher = await login(
            harness, researcher_client, uid="researcher", email="researcher@example.com"
        )
        project, version = await ready_project(manager_client, manager)
        await add_member(
            manager_client, manager, project["id"], "researcher@example.com", "researcher"
        )
        run = (await start_run(manager_client, manager, project["id"], version["id"])).json()[
            "data"
        ]
        runs = f"{PROJECTS}/{project['id']}/runs"

        not_manager = await researcher_client.post(
            f"{runs}/{run['id']}/abandon", headers=mutation_headers(researcher["csrf_token"])
        )
        assert not_manager.status_code == 403
        abandoned = await manager_client.post(
            f"{runs}/{run['id']}/abandon", headers=mutation_headers(manager["csrf_token"])
        )
        assert abandoned.status_code == 200, abandoned.text
        assert abandoned.json()["data"]["status"] == "failed"
        assert abandoned.json()["data"]["failure_message"] == "Abandoned by a project manager"
        assert await project_status(manager_client, project["id"]) == "data_ready"

        again = await manager_client.post(
            f"{runs}/{run['id']}/abandon", headers=mutation_headers(manager["csrf_token"])
        )
        assert again.json()["error"]["code"] == "RUN_FINISHED"
        audit = await manager_client.get(
            "/api/v1/audit", params={"project_id": project["id"], "action": "run.abandoned"}
        )
        assert audit.json()["meta"]["pagination"]["total"] == 1
        next_run = await start_run(manager_client, manager, project["id"], version["id"])
        assert next_run.status_code == 201


@pytest.mark.asyncio
async def test_a_writing_workspace_run_is_not_listed_with_the_research_runs(
    harness: Harness,
) -> None:
    """A manuscript run a Writing workspace started is shown by the workspace, not by this list;
    it stays readable by its id."""
    from management.research.models import WORKSPACE_PACKAGE_ORIGIN

    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="owner@example.com")
        project, version = await ready_project(client, session)
        runs = f"{PROJECTS}/{project['id']}/runs"
        run = (await start_run(client, session, project["id"], version["id"])).json()["data"]
        assert [r["id"] for r in (await client.get(runs)).json()["data"]] == [run["id"]]

        await seed_artifact(harness, run["id"], metadata={"origin": WORKSPACE_PACKAGE_ORIGIN})
        assert (await client.get(runs)).json()["data"] == []
        assert (await client.get(f"{runs}/{run['id']}")).status_code == 200


@pytest.mark.asyncio
async def test_a_writing_workspace_runs_notices_open_the_workspace(harness: Harness) -> None:
    """A notice of a run a Writing Workspace started names that Workspace, so it opens there."""
    from uuid import UUID, uuid4

    from management.notifications.service import _writing_workspace
    from management.research.models import WORKSPACE_PACKAGE_ORIGIN

    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="owner@example.com")
        project, version = await ready_project(client, session)
        run = (await start_run(client, session, project["id"], version["id"])).json()["data"]
        async with harness.factory() as db:
            assert await _writing_workspace(db, UUID(run["id"])) is None
        workspace = uuid4()
        await seed_artifact(
            harness, run["id"],
            metadata={"origin": WORKSPACE_PACKAGE_ORIGIN, "workspace_id": str(workspace)},
        )  # fmt: skip
        async with harness.factory() as db:
            assert await _writing_workspace(db, UUID(run["id"])) == workspace
