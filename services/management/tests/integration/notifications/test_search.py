from uuid import UUID

from sqlalchemy import update

from management.datasets.models import DatasetClassification
from management.projects.models import ProjectMembership
from tests.helpers.harness import Harness
from tests.helpers.identity import login
from tests.helpers.projects import add_member
from tests.helpers.research import assign_review, ready_project, start_run

SEARCH = "/api/v1/search?q=exam"


async def test_search_finds_only_what_the_caller_may_read_now_and_counts_nothing_else(
    harness: Harness,
) -> None:
    async with (
        harness.client() as pm_client,
        harness.client() as res_client,
        harness.client() as rv_client,
        harness.client() as out_client,
    ):
        pm = await login(harness, pm_client, uid="pm", email="pm@example.com")
        await login(harness, res_client, uid="res", email="res@example.com")
        rv = await login(harness, rv_client, uid="rv", email="rv@example.com")
        await login(harness, out_client, uid="out", email="out@example.com")
        project, version = await ready_project(pm_client, pm)
        pid = project["id"]
        await add_member(pm_client, pm, pid, "res@example.com", "researcher")
        await add_member(pm_client, pm, pid, "rv@example.com", "reviewer")
        run = (await start_run(pm_client, pm, pid, version["id"])).json()["data"]

        async def found(client):
            body = (await client.get(SEARCH)).json()
            return sorted(hit["kind"] for hit in body["data"]), body["meta"]["pagination"]["total"]

        assert await found(res_client) == (["dataset", "run"], 2)  # positive control
        assert await found(out_client) == ([], 0)  # same tenant, not a member
        assert await found(rv_client) == ([], 0)  # a reviewer finds no dataset, no unassigned run
        await assign_review(pm_client, pm, pid, run["id"], rv["user"]["id"])
        assert await found(rv_client) == (["run"], 1)

        async with harness.factory() as db:
            dataset_id = UUID(version["dataset_id"])
            db.add(
                DatasetClassification(
                    dataset_id=dataset_id, project_id=UUID(pid), level="confidential",
                    created_by_user_id=UUID(pm["user"]["id"]),
                )
            )  # fmt: skip
            await db.execute(
                update(ProjectMembership)
                .where(ProjectMembership.user_id == UUID(rv["user"]["id"]))
                .values(status="revoked")
            )
            await db.commit()
        assert await found(res_client) == (["run"], 1)  # the confidential table is left out
        assert await found(rv_client) == ([], 0)  # removed: nothing, not even a count
