from uuid import UUID

import pytest
from sqlalchemy import select

from management.authority.models import AuthorityReceipt
from management.authority.service import request_approval
from management.core.errors import APIError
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

        # The eligible voter is told and finds the request in their inbox; the requester is not.
        async def inbox(client):
            return [
                (i["kind"], (i["approval"] or {}).get("id"))
                for i in (await client.get("/api/v1/inbox")).json()["data"]
            ]

        assert await inbox(pm) == [("vote", str(request.id))]
        assert await inbox(researcher) == []
        notices = (await pm.get("/api/v1/notifications")).json()["data"]
        assert [n["kind"] for n in notices if n["kind"] == "approval_requested"] == [
            "approval_requested"
        ]
        assert (await researcher.get("/api/v1/notifications")).json()["data"] == []

        self_vote = await vote(researcher, res, DIGEST)
        assert code(self_vote) == (403, "SELF_APPROVAL")
        assert self_vote.json()["error"]["reason"] == "SOD_VIOLATION"
        assert code(await vote(pm, manager, OTHER)) == (409, "RECEIPT_STALE")
        approved = await vote(pm, manager, DIGEST)
        assert approved.status_code == 200, approved.text
        item = approved.json()["data"]
        assert item["state"] == "approved" and item["receipt_id"]
        assert await inbox(pm) == []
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

        # Changes asked for: the request waits for its author, who revises and asks again; no
        # later approval can settle it, and a key reused for another digest is refused.
        async with harness.client() as pm2_client:
            pm2 = await login(harness, pm2_client, uid="pm2", email="pm2@example.com")
            await add_member(pm, manager, pid, "pm2@example.com", "project_manager")
            async with harness.factory() as db:
                second = await request_approval(
                    db, project_id=UUID(pid), kind="resource", subject_type="budget_exception",
                    subject_id="x2", subject_digest=DIGEST,
                    requested_by_user_id=UUID(res["user"]["id"]), idempotency_key="x2",
                )  # fmt: skip
                await db.commit()
                with pytest.raises(APIError) as reused:
                    await request_approval(
                        db, project_id=UUID(pid), kind="resource", subject_type="budget_exception",
                        subject_id="x2", subject_digest=OTHER,
                        requested_by_user_id=UUID(res["user"]["id"]), idempotency_key="x2",
                    )  # fmt: skip
            assert reused.value.code == "CONFLICT"
            votes = f"{PROJECTS}/{pid}/approvals/{second.id}/votes"
            changes = await pm.post(
                votes,
                json={"outcome": "request_changes", "subject_digest": DIGEST, "version": 1},
                headers=headers,
            )
            assert changes.json()["data"]["state"] == "changes_requested"
            assert await inbox(researcher) == [("revise", str(second.id))]
            assert await inbox(pm2_client) == []
            late = await pm2_client.post(
                votes,
                json={"outcome": "approve", "subject_digest": DIGEST, "version": 2},
                headers=mutation_headers(pm2["csrf_token"]),
            )
            assert code(late) == (409, "INVALID_STATE")

    async with harness.factory() as db:
        receipts = (await db.scalars(select(AuthorityReceipt))).all()
    assert [(r.kind, r.subject_digest, str(r.decided_by_user_id)) for r in receipts] == [
        ("resource", DIGEST, manager["user"]["id"])
    ]


async def test_a_vote_needs_a_sign_in_or_a_fresh_code_from_the_last_five_minutes(
    harness: Harness,
) -> None:
    from datetime import UTC, datetime, timedelta

    from management.authority.models import ApprovalVote
    from management.identity.models import AuthSession, User
    from tests.helpers.identity import emailed_code, wrong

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
                subject_id="x2",
                subject_digest=DIGEST,
                requested_by_user_id=UUID(res["user"]["id"]),
                idempotency_key="x2",
            )
            sessions = await db.scalars(
                select(AuthSession).join(User).where(User.email_normalized == "pm@example.com")
            )
            for row in sessions:  # the manager signed in ten minutes ago
                row.created_at = datetime.now(UTC) - timedelta(minutes=10)
            await db.commit()
        headers = mutation_headers(manager["csrf_token"])
        url = f"{PROJECTS}/{pid}/approvals/{request.id}/votes"
        body = {"outcome": "approve", "subject_digest": DIGEST, "version": 1}

        stale = await pm.post(url, json=body, headers=headers)
        assert code(stale) == (403, "REAUTH_REQUIRED")
        assert stale.json()["error"]["reason"] == "REAUTH_REQUIRED"
        async with harness.factory() as db:
            assert (await db.scalars(select(ApprovalVote))).all() == []

        assert (await pm.post("/api/v1/auth/reauth/start", headers=headers)).status_code == 200
        sent = emailed_code(harness, "pm@example.com")
        verify = "/api/v1/auth/reauth/verify"
        bad = await pm.post(verify, json={"code": wrong(sent)}, headers=headers)
        assert code(bad) == (400, "OTP_INVALID")
        assert code(await pm.post(url, json=body, headers=headers)) == (403, "REAUTH_REQUIRED")
        good = await pm.post(verify, json={"code": sent}, headers=headers)
        assert good.status_code == 200, good.text
        voted = await pm.post(url, json=body, headers=headers)
        assert voted.status_code == 200 and voted.json()["data"]["state"] == "approved"
