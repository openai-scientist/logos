from datetime import UTC, datetime, timedelta
from uuid import UUID

from sqlalchemy import update

from management.authority.models import ApprovalRequest
from management.datasets.governance import may_use
from tests.helpers.datasets import ready_project
from tests.helpers.harness import Harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS, add_member


async def test_a_confidential_dataset_is_used_only_under_an_approved_grant_in_force(
    harness: Harness,
) -> None:
    async with harness.client() as pm_client, harness.client() as res_client:
        pm = await login(harness, pm_client, uid="pm", email="pm@example.com")
        res = await login(harness, res_client, uid="res", email="res@example.com")
        project, version = await ready_project(pm_client, pm)
        await add_member(pm_client, pm, project["id"], "res@example.com", "researcher")
        base = f"{PROJECTS}/{project['id']}"
        dataset_id = version["dataset_id"]
        res_headers = mutation_headers(res["csrf_token"])
        pm_headers = mutation_headers(pm["csrf_token"])
        classification = f"{base}/datasets/{dataset_id}/classification"

        async def usable() -> bool:
            async with harness.factory() as db:
                return await may_use(db, UUID(project["id"]), UUID(dataset_id))

        assert await usable()  # internal data needs no grant
        raised = await res_client.post(
            classification, json={"level": "confidential"}, headers=res_headers
        )
        assert raised.json()["data"]["level"] == "confidential"
        assert not await usable()

        later = (datetime.now(UTC) + timedelta(days=30)).isoformat()
        asked = await res_client.post(
            f"{base}/data-use-grants",
            json={"dataset_id": dataset_id, "purpose": "exam study", "expires_at": later},
            headers=res_headers,
        )
        grant = asked.json()["data"]
        assert grant["state"] == "requested"

        # A request marked approved with no receipt to prove it puts nothing in force.
        async def mark(state):
            async with harness.factory() as db:
                await db.execute(
                    update(ApprovalRequest)
                    .where(ApprovalRequest.id == UUID(grant["approval_request_id"]))
                    .values(state=state)
                )
                await db.commit()

        await mark("approved")
        assert not await usable()
        grants = (await res_client.get(f"{base}/data-use-grants")).json()["data"]
        assert [g["state"] for g in grants] == ["unverified"]
        await mark("requested")
        vote = await pm_client.post(
            f"{base}/approvals/{grant['approval_request_id']}/votes",
            json={"outcome": "approve", "subject_digest": grant["digest"], "version": 1},
            headers=pm_headers,
        )
        assert vote.status_code == 200, vote.text
        assert await usable()

        revoke = await pm_client.post(
            f"{base}/data-use-grants/{grant['id']}/revoke", headers=pm_headers
        )
        assert revoke.json()["data"]["state"] == "revoked"
        assert not await usable()

        lowered = await res_client.post(
            classification, json={"level": "internal"}, headers=res_headers
        )
        assert lowered.json()["data"]["level"] == "confidential"
        assert lowered.json()["data"]["pending_level"] == "internal"


async def test_every_delivery_of_a_dataset_to_a_member_is_audited(harness: Harness) -> None:
    async with harness.client() as client:
        pm = await login(harness, client, uid="pm", email="pm@example.com")
        project, version = await ready_project(client, pm)
        url = (
            f"{PROJECTS}/{project['id']}/datasets/{version['dataset_id']}/versions/{version['id']}"
        )
        for what in ("download", "preview"):
            assert (await client.get(f"{url}/{what}")).status_code == 200
        audit = await client.get(
            "/api/v1/audit", params={"project_id": project["id"], "action": "data.delivered"}
        )
        assert sorted(item["details"]["what"] for item in audit.json()["data"]) == [
            "dataset_file",
            "dataset_preview",
        ]
