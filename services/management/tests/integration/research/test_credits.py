from uuid import UUID, uuid4

from management.research.cost_ledger import Part, record_consultation_usage
from management.research.models import ResearchRun
from tests.helpers.harness import Harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS, add_member, code
from tests.helpers.research import ready_project, start_run


async def test_a_raise_holds_once_approved_and_late_usage_past_the_cap_freezes_the_account(
    harness: Harness,
) -> None:
    async with harness.client() as pm_client, harness.client() as res_client:
        pm = await login(harness, pm_client, uid="pm", email="pm@example.com")
        res = await login(harness, res_client, uid="res", email="res@example.com")
        project, version = await ready_project(pm_client, pm)
        await add_member(pm_client, pm, project["id"], "res@example.com", "researcher")
        run = (await start_run(pm_client, pm, project["id"], version["id"])).json()["data"]
        account = f"{PROJECTS}/{project['id']}/budget-account"
        pm_headers = mutation_headers(pm["csrf_token"])

        asked = await res_client.post(
            f"{account}/allocations",
            json={"amount": 1000},
            headers=mutation_headers(res["csrf_token"]),
        )
        assert asked.json()["data"]["cap"] is None
        request_id = asked.json()["data"]["allocations"][0]["approval_request_id"]
        # Lowering takes effect at once, so only a Project Manager may do it.
        lowered = await res_client.post(
            f"{account}/allocations",
            json={"amount": -1},
            headers=mutation_headers(res["csrf_token"]),
        )
        assert lowered.status_code == 403, lowered.text
        # Nothing is approved yet, so there is no cap to lower.
        no_cap = await pm_client.post(
            f"{account}/allocations", json={"amount": -1}, headers=pm_headers
        )
        assert (no_cap.status_code, no_cap.json()["error"]["reason"]) == (409, "M10.NO_CAP")
        approvals = (await pm_client.get(f"{PROJECTS}/{project['id']}/approvals")).json()["data"]
        digest = next(a["subject_digest"] for a in approvals if a["id"] == request_id)
        vote = await pm_client.post(
            f"{PROJECTS}/{project['id']}/approvals/{request_id}/votes",
            json={"outcome": "approve", "subject_digest": digest, "version": 1},
            headers=pm_headers,
        )
        assert vote.status_code == 200, vote.text
        assert (await pm_client.get(account)).json()["data"]["cap"] == 1000

        async with harness.factory() as db:
            row = await db.get(ResearchRun, UUID(run["id"]))
            await record_consultation_usage(
                db, row, uuid4(), [Part("review", "openai_compatible", "m", 700_000, 800_000)]
            )
            await db.commit()
        # One credit per token by default: 1.5 million credits charged against a cap of 1000.
        data = (await pm_client.get(account)).json()["data"]
        assert (data["state"], data["charged"], data["available"]) == ("frozen", 1_500_000, 0)
        assert data["over_cap"] >= 1_499_000
        assert code(await pm_client.post(f"{account}/reopen", headers=pm_headers)) == (
            409,
            "INVALID_STATE",
        )

        lowered = await pm_client.post(
            f"{account}/allocations", json={"amount": -100}, headers=pm_headers
        )
        assert lowered.json()["data"]["cap"] == 900
        below = await pm_client.post(
            f"{account}/allocations", json={"amount": -901}, headers=pm_headers
        )
        assert (below.status_code, below.json()["error"]["reason"]) == (422, "M10.CAP_BELOW_ZERO")
