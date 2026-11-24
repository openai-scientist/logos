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


async def test_a_budget_exception_raises_the_cap_until_it_ends_and_then_keeps_only_what_was_spent(
    harness: Harness,
) -> None:
    from datetime import UTC, datetime, timedelta

    from management.research.models import BudgetAllocation

    async with harness.client() as pm_client, harness.client() as res_client:
        pm = await login(harness, pm_client, uid="pm", email="pm@example.com")
        res = await login(harness, res_client, uid="res", email="res@example.com")
        project, version = await ready_project(pm_client, pm)
        await add_member(pm_client, pm, project["id"], "res@example.com", "researcher")
        run = (await start_run(pm_client, pm, project["id"], version["id"])).json()["data"]
        account = f"{PROJECTS}/{project['id']}/budget-account"
        res_headers = mutation_headers(res["csrf_token"])
        later = (datetime.now(UTC) + timedelta(days=1)).isoformat()

        async def approve_last():
            approvals = (await pm_client.get(f"{PROJECTS}/{project['id']}/approvals")).json()
            pending = next(a for a in approvals["data"] if a["state"] == "requested")
            voted = await pm_client.post(
                f"{PROJECTS}/{project['id']}/approvals/{pending['id']}/votes",
                json={"outcome": "approve", "subject_digest": pending["subject_digest"],
                      "version": pending["version"]},
                headers=mutation_headers(pm["csrf_token"]),
            )  # fmt: skip
            assert voted.status_code == 200, voted.text
            return pending

        await res_client.post(f"{account}/allocations", json={"amount": 1000}, headers=res_headers)
        await approve_last()
        past = await res_client.post(
            f"{account}/allocations",
            json={"amount": 5000, "expires_at": "2020-01-01T00:00:00Z"},
            headers=res_headers,
        )
        assert code(past) == (422, "VALIDATION_FAILED")
        exception_body = {"amount": 5000, "expires_at": later}
        await res_client.post(f"{account}/allocations", json=exception_body, headers=res_headers)
        exception = await approve_last()
        assert exception["summary"]["expires_at"]  # the receipt covers this end, not another
        assert (await pm_client.get(account)).json()["data"]["cap"] == 6000

        async with harness.factory() as db:
            row = await db.get(ResearchRun, UUID(run["id"]))
            await record_consultation_usage(
                db, row, uuid4(), [Part("review", "openai_compatible", "m", 1000, 2000)]
            )
            await db.commit()
        spent = (await pm_client.get(account)).json()["data"]
        assert (spent["cap"], spent["charged"]) == (6000, 3000)

        async with harness.factory() as db:  # the exception ends now, after that spend
            ended = await db.get(BudgetAllocation, UUID(exception["subject_id"]))
            ended.expires_at = datetime.now(UTC)
            await db.commit()
        data = (await pm_client.get(account)).json()["data"]
        # 1000 lasting + the 2000 spent under the exception; its unused 3000 are gone.
        assert (data["cap"], data["charged"]) == (3000, 3000)
        assert sorted(a["state"] for a in data["allocations"]) == ["expired", "in_force"]

        # A lasting raise approved after the end adds its whole amount: it does not shrink what
        # the ended exception kept.
        await res_client.post(f"{account}/allocations", json={"amount": 100}, headers=res_headers)
        await approve_last()
        assert (await pm_client.get(account)).json()["data"]["cap"] == 3100

        # Running totals reported in small steps cost what their sum costs, rounded up once:
        # 2000 tokens at 10 credits per million is 1 credit, not 1 per report.
        from sqlalchemy import select

        from management.research import credits
        from management.research.cost_ledger import record_stage_usage
        from management.research.models import StageRun
        from management.research.platform_settings import CACHE_KEY, PlatformSettings

        async with harness.factory() as db:
            db.info[CACHE_KEY] = PlatformSettings(credits_per_million_tokens=10)
            row = await db.get(ResearchRun, UUID(run["id"]))
            stage = await db.scalar(select(StageRun).where(StageRun.research_run_id == row.id))
            for seq, total in ((1, 500), (2, 1000)):
                await record_stage_usage(
                    db, row, stage, source_seq=seq, usage={"review": (total, total)}
                )
            assert await credits.charged(db, UUID(project["id"])) == 3000 + 1
