from datetime import UTC, datetime, timedelta

from management.research.withdrawals import apply_withdrawals
from tests.helpers.harness import Harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS, add_member, code
from tests.helpers.research import ready_project, report, seed_artifact, start_run
from tests.integration.research.test_releases import _package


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

        raised = await res_client.post(
            classification, json={"level": "confidential"}, headers=res_headers
        )
        assert raised.json()["data"]["level"] == "confidential"
        refused = await start_run(
            res_client, res, project["id"], version["id"], dataset_version_id=version["id"]
        )
        assert code(refused) == (403, "DATA_USE_DENIED")
        run_body = {
            "problem": "Does study time affect exam performance?",
            "intent": {"kind": "test", "text": "Check whether study time explains exam scores"},
            "domains": ["education"],
            "review_mode": "light",
            "dataset_version_id": version["id"],
        }

        async def preview():
            answer = await res_client.post(
                f"{base}/runs/preview", json=run_body, headers=res_headers
            )
            return answer.json()["data"]

        # A preview answers what the start would, and starts nothing.
        blocked = await preview()
        assert (blocked["ready"], blocked["blocked"]["status"], blocked["blocked"]["code"]) == (
            False,
            403,
            "DATA_USE_DENIED",
        )
        assert (await res_client.get(f"{base}/runs")).json()["data"] == []

        later = (datetime.now(UTC) + timedelta(days=30)).isoformat()
        asked = await res_client.post(
            f"{base}/data-use-grants",
            json={"dataset_id": dataset_id, "purpose": "exam study", "expires_at": later},
            headers=res_headers,
        )
        grant = asked.json()["data"]
        assert grant["state"] == "requested"
        # A request marked approved with no receipt to prove it puts nothing in force.
        from uuid import UUID

        from sqlalchemy import update

        from management.authority.models import ApprovalRequest

        async def mark(state):
            async with harness.factory() as db:
                await db.execute(
                    update(ApprovalRequest)
                    .where(ApprovalRequest.id == UUID(grant["approval_request_id"]))
                    .values(state=state)
                )
                await db.commit()

        await mark("approved")
        assert (await preview())["blocked"]["code"] == "DATA_USE_DENIED"
        grants = (await res_client.get(f"{base}/data-use-grants")).json()["data"]
        assert [g["state"] for g in grants] == ["unverified"]
        await mark("requested")
        vote = await pm_client.post(
            f"{base}/approvals/{grant['approval_request_id']}/votes",
            json={"outcome": "approve", "subject_digest": grant["digest"], "version": 1},
            headers=pm_headers,
        )
        assert vote.status_code == 200, vote.text
        ready = await preview()
        assert (ready["ready"], ready["blocked"], ready["run_mode"]) == (True, None, "confirmatory")
        assert (await res_client.get(f"{base}/runs")).json()["data"] == []
        started = await start_run(
            res_client, res, project["id"], version["id"], dataset_version_id=version["id"]
        )
        assert started.status_code == 201, started.text

        revoke = await pm_client.post(
            f"{base}/data-use-grants/{grant['id']}/revoke", headers=pm_headers
        )
        assert revoke.json()["data"]["state"] == "revoked"
        # The run already on an engine is paused, with the reason named, and cannot resume.
        assert await apply_withdrawals(harness.app.state) == 1
        run_url = f"{base}/runs/{started.json()['data']['id']}"
        assert (await res_client.get(run_url)).json()["data"]["status"] == "paused"
        events = (await res_client.get(f"{run_url}/events")).json()["data"]
        told = [e["payload"] for e in events if e["type"] == "attention.required"]
        assert (told[-1]["kind"], told[-1]["reason"]) == ("paused_by_platform", "DATA_USE_DENIED")
        resumed = await res_client.post(f"{run_url}/resume", headers=res_headers)
        assert code(resumed) == (403, "DATA_USE_DENIED")
        again = await start_run(
            res_client, res, project["id"], version["id"], dataset_version_id=version["id"]
        )
        assert code(again) == (403, "DATA_USE_DENIED")

        lowered = await res_client.post(
            classification, json={"level": "internal"}, headers=res_headers
        )
        assert lowered.json()["data"]["level"] == "confidential"
        assert lowered.json()["data"]["pending_level"] == "internal"


async def test_a_classification_raised_under_a_live_run_without_a_grant_pauses_it(
    harness: Harness,
) -> None:
    from management.research.withdrawals import pause_runs_without_data_use

    async with harness.client() as pm_client:
        pm = await login(harness, pm_client, uid="pm", email="pm@example.com")
        project, version = await ready_project(pm_client, pm)
        base = f"{PROJECTS}/{project['id']}"
        started = await start_run(
            pm_client, pm, project["id"], version["id"], dataset_version_id=version["id"]
        )
        assert started.status_code == 201, started.text
        run_url = f"{base}/runs/{started.json()['data']['id']}"
        # Internal data needs no grant: the sweep leaves the run alone.
        assert await pause_runs_without_data_use(harness.app.state) == 0

        raised = await pm_client.post(
            f"{base}/datasets/{version['dataset_id']}/classification",
            json={"level": "confidential"},
            headers=mutation_headers(pm["csrf_token"]),
        )
        assert raised.json()["data"]["level"] == "confidential"
        assert await pause_runs_without_data_use(harness.app.state) == 1
        assert (await pm_client.get(run_url)).json()["data"]["status"] == "paused"
        events = (await pm_client.get(f"{run_url}/events")).json()["data"]
        (pause,) = [
            e["payload"] for e in events if e["payload"].get("kind") == "paused_by_platform"
        ]
        assert pause["reason"] == "DATA_USE_DENIED"


async def test_member_exports_follow_data_use_and_every_delivery_is_audited(
    harness: Harness,
) -> None:
    async with harness.client() as pm_client, harness.client() as res_client:
        pm = await login(harness, pm_client, uid="pm", email="pm@example.com")
        res = await login(harness, res_client, uid="res", email="res@example.com")
        project, version = await ready_project(pm_client, pm)
        await add_member(pm_client, pm, project["id"], "res@example.com", "researcher")
        base = f"{PROJECTS}/{project['id']}"
        headers = mutation_headers(pm["csrf_token"])
        dataset_id = version["dataset_id"]
        later = (datetime.now(UTC) + timedelta(days=30)).isoformat()
        await pm_client.post(
            f"{base}/datasets/{dataset_id}/classification",
            json={"level": "confidential"},
            headers=headers,
        )
        grant = (
            await res_client.post(
                f"{base}/data-use-grants",
                json={"dataset_id": dataset_id, "purpose": "exam study", "expires_at": later},
                headers=mutation_headers(res["csrf_token"]),
            )
        ).json()["data"]
        await pm_client.post(
            f"{base}/approvals/{grant['approval_request_id']}/votes",
            json={"outcome": "approve", "subject_digest": grant["digest"], "version": 1},
            headers=headers,
        )
        run = (
            await start_run(
                pm_client, pm, project["id"], version["id"], dataset_version_id=version["id"]
            )
        ).json()["data"]
        await _package(harness, run["id"])
        artifact = await seed_artifact(harness, run["id"], kind="results")
        await report(pm_client, run["id"], status="completed")
        run_url = f"{base}/runs/{run['id']}"
        exports = [
            f"{run_url}/research-package/export",
            f"{run_url}/artifacts/export",
            f"{run_url}/artifacts/{artifact['id']}/download",
        ]
        version_url = f"{base}/datasets/{dataset_id}/versions/{version['id']}"
        for url in exports + [f"{version_url}/download", f"{version_url}/preview"]:
            assert (await pm_client.get(url)).status_code == 200, url

        audit = await pm_client.get(
            "/api/v1/audit", params={"project_id": project["id"], "action": "data.delivered"}
        )
        delivered = sorted(item["details"]["what"] for item in audit.json()["data"])
        assert delivered == [
            "dataset_file",
            "dataset_preview",
            "research_package",
            "result_file",
            "ro_crate",
        ]

        await pm_client.post(f"{base}/data-use-grants/{grant['id']}/revoke", headers=headers)
        for url in exports:
            assert code(await pm_client.get(url)) == (403, "DATA_USE_DENIED"), url
