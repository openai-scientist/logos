from tests.helpers.datasets import upload_dataset
from tests.helpers.harness import Harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.monitoring import login_admin
from tests.helpers.projects import PROJECTS, add_member, code, create_project

HOLDS = "/api/v1/admin/legal-holds"
EVENTS = "/api/v1/admin/outbox/events"


async def test_a_held_project_is_not_deleted_until_a_manager_approves_the_release(
    harness: Harness,
) -> None:
    async with harness.client() as admin_client, harness.client() as pm_client:
        admin = await login_admin(harness, admin_client)
        pm = await login(harness, pm_client, uid="pm", email="pm@example.com")
        project = await create_project(pm_client, pm)
        url = f"{PROJECTS}/{project['id']}"
        dataset = (await upload_dataset(pm_client, pm, project["id"])).json()["data"]
        admin_headers = mutation_headers(admin["csrf_token"])
        pm_headers = mutation_headers(pm["csrf_token"])

        placed = await admin_client.post(
            HOLDS, json={"project_id": project["id"], "reason": "audit"}, headers=admin_headers
        )
        hold = placed.json()["data"]
        assert hold["state"] == "active"
        assert code(await pm_client.delete(url, headers=pm_headers)) == (409, "LEGAL_HOLD")
        held_dataset = f"{url}/datasets/{dataset['id']}"
        assert code(await pm_client.delete(held_dataset, headers=pm_headers)) == (409, "LEGAL_HOLD")

        asked = await admin_client.post(f"{HOLDS}/{hold['id']}/release", headers=admin_headers)
        assert asked.json()["data"]["state"] == "release_requested"
        assert code(await pm_client.delete(url, headers=pm_headers)) == (409, "LEGAL_HOLD")

        approvals = (await pm_client.get(f"{url}/approvals")).json()["data"]
        release = next(a for a in approvals if a["subject_id"] == hold["id"])
        vote = await pm_client.post(
            f"{url}/approvals/{release['id']}/votes",
            json={"outcome": "approve", "subject_digest": release["subject_digest"], "version": 1},
            headers=pm_headers,
        )
        assert vote.status_code == 200, vote.text
        assert (await pm_client.delete(url, headers=pm_headers)).status_code == 200


async def test_a_membership_change_and_its_event_are_committed_together(harness: Harness) -> None:
    async with (
        harness.client() as admin_client,
        harness.client() as pm_client,
        harness.client() as r_client,
    ):
        await login_admin(harness, admin_client)
        pm = await login(harness, pm_client, uid="pm", email="pm@example.com")
        await login(harness, r_client, uid="r", email="r@example.com")
        project = await create_project(pm_client, pm)
        before = (await admin_client.get(EVENTS)).json()["data"]

        refused = await pm_client.post(
            f"{PROJECTS}/{project['id']}/members",
            json={"email": "pm@example.com", "role": "researcher"},
            headers=mutation_headers(pm["csrf_token"]),
        )
        assert refused.status_code == 409  # already a member
        assert (await admin_client.get(EVENTS)).json()["data"] == before

        member = await add_member(pm_client, pm, project["id"], "r@example.com", "researcher")
        events = (await admin_client.get(EVENTS, params={"after": before[-1]["seq"]})).json()
        changes = [
            (e["payload"]["status"], e["payload"]["role"])
            for e in events["data"]
            if e["type"] == "MembershipChanged" and e["aggregate_id"] == member["id"]
        ]
        assert changes == [("invited", "researcher"), ("active", "researcher")]

        # A gap in seq may be a transaction still committing: the reader waits at a young gap and
        # passes one older than the wait (a rollback), so no committed event is skipped.
        from datetime import UTC, datetime, timedelta

        from management.db.outbox import GAP_WAIT, DomainEvent, newest_seq

        async def place(seq: int, age: timedelta) -> None:
            async with harness.factory() as db:
                db.add(DomainEvent(seq=seq, type="Test", aggregate_type="t", aggregate_id="x",
                                   occurred_at=datetime.now(UTC) - age))  # fmt: skip
                await db.commit()

        async def seqs_after(after: int) -> list[int]:
            listed = await admin_client.get(EVENTS, params={"after": after})
            return [e["seq"] for e in listed.json()["data"]]

        async with harness.factory() as db:
            last = await newest_seq(db)
        await place(last + 2, GAP_WAIT * 2)
        assert await seqs_after(last) == [last + 2]
        await place(last + 4, timedelta(0))
        assert await seqs_after(last + 2) == []
