from uuid import UUID

from sqlalchemy import select

from management.authority.models import AuthorityReceipt
from management.authority.service import request_approval
from tests.helpers.harness import Harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS, add_member, code, create_project

DIGEST = "a" * 64
OTHER = "b" * 64


async def test_an_approval_needs_another_person_on_the_same_digest_and_leaves_one_receipt(
    harness: Harness,
) -> None:
    async with harness.client() as pm, harness.client() as researcher:
        manager = await login(harness, pm, uid="pm", email="pm@example.com")
        res = await login(harness, researcher, uid="res", email="res@example.com")
        pid = (await create_project(pm, manager))["id"]
        await add_member(pm, manager, pid, "res@example.com", "researcher")
        async with harness.factory() as db:
            request = await request_approval(
                db,
                project_id=UUID(pid),
                kind="resource",
                subject_type="budget_exception",
                subject_id="x1",
                subject_digest=DIGEST,
                requested_by_user_id=UUID(res["user"]["id"]),
                idempotency_key="x1",
            )
            await db.commit()
            url = f"{PROJECTS}/{pid}/approvals/{request.id}/votes"

        def vote(client, session, digest, version=1):
            return client.post(
                url,
                json={"outcome": "approve", "subject_digest": digest, "version": version},
                headers=mutation_headers(session["csrf_token"]),
            )

        self_vote = await vote(researcher, res, DIGEST)
        assert code(self_vote) == (403, "SELF_APPROVAL")
        assert self_vote.json()["error"]["reason"] == "M05.SOD_VIOLATION"
        assert code(await vote(pm, manager, OTHER)) == (409, "RECEIPT_STALE")
        approved = await vote(pm, manager, DIGEST)
        assert approved.status_code == 200, approved.text
        item = approved.json()["data"]
        assert item["state"] == "approved" and item["receipt_id"]
        # A vote after the request closed returns it as it ended and adds no receipt.
        assert (await vote(pm, manager, DIGEST, version=2)).json()["data"]["state"] == "approved"

        verify = f"{PROJECTS}/{pid}/authority-receipts/verify"
        body = {
            "receipt_id": item["receipt_id"],
            "kind": "resource",
            "subject_type": "budget_exception",
            "subject_id": "x1",
            "subject_digest": DIGEST,
        }
        headers = mutation_headers(manager["csrf_token"])
        assert (await pm.post(verify, json=body, headers=headers)).json()["data"] == {
            "match": True,
            "mismatches": [],
        }
        stale = await pm.post(verify, json=body | {"subject_digest": OTHER}, headers=headers)
        assert stale.json()["data"] == {"match": False, "mismatches": ["subject_digest"]}

    async with harness.factory() as db:
        receipts = (await db.scalars(select(AuthorityReceipt))).all()
    assert [(r.kind, r.subject_digest, str(r.decided_by_user_id)) for r in receipts] == [
        ("resource", DIGEST, manager["user"]["id"])
    ]
