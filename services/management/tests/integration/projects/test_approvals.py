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
        assert self_vote.json()["error"]["reason"] == "M05.SOD_VIOLATION"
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


async def test_an_independent_review_is_voted_only_by_its_assigned_reviewer_without_a_conflict(
    harness: Harness,
) -> None:
    from tests.helpers.research import ready_project, start_run

    async with (
        harness.client() as pm,
        harness.client() as res,
        harness.client() as a,
        harness.client() as b,
    ):
        manager = await login(harness, pm, uid="pm", email="pm@example.com")
        author = await login(harness, res, uid="res", email="res@example.com")
        rev_a = await login(harness, a, uid="ra", email="ra@example.com")
        rev_b = await login(harness, b, uid="rb", email="rb@example.com")
        project, version = await ready_project(pm, manager)
        pid = project["id"]
        await add_member(pm, manager, pid, "res@example.com", "researcher")
        await add_member(pm, manager, pid, "ra@example.com", "reviewer")
        await add_member(pm, manager, pid, "rb@example.com", "reviewer")
        run = (await start_run(res, author, pid, version["id"])).json()["data"]
        url = f"{PROJECTS}/{pid}/runs/{run['id']}/review-assignments"
        pm_headers = mutation_headers(manager["csrf_token"])

        def assign(session):
            return pm.post(
                url, json={"reviewer_user_id": session["user"]["id"]}, headers=pm_headers
            )

        def vote(client, session, request_id, digest):
            return client.post(
                f"{PROJECTS}/{pid}/approvals/{request_id}/votes",
                json={"outcome": "approve", "subject_digest": digest, "version": 1},
                headers=mutation_headers(session["csrf_token"]),
            )

        refused = await assign(author)
        assert code(refused) == (403, "SELF_APPROVAL")
        assert refused.json()["error"]["reason"] == "M05.SOD_VIOLATION"

        first = (await assign(rev_a)).json()["data"]
        mine = (await a.get("/api/v1/review-assignments")).json()["data"]
        assert [(m["id"], m["state"]) for m in mine] == [(first["id"], "assigned")]
        assert (await b.get("/api/v1/review-assignments")).json()["data"] == []
        request_id, digest = first["approval_request_id"], first["subject_digest"]
        assert code(await vote(b, rev_b, request_id, digest)) == (403, "FORBIDDEN")
        assert code(await vote(a, rev_a, request_id, OTHER)) == (409, "RECEIPT_STALE")

        conflict = await a.post(
            f"{url}/{first['id']}/conflict",
            json={"reason": "I co-wrote the study"},
            headers=mutation_headers(rev_a["csrf_token"]),
        )
        assert conflict.json()["data"]["state"] == "withdrawn"
        assert code(await assign(rev_a)) == (403, "FORBIDDEN")

        # A Reviewer sees only the runs they were asked to review.
        run_url = f"{PROJECTS}/{pid}/runs/{run['id']}"
        assert code(await b.get(run_url)) == (404, "NOT_FOUND")
        # A withdrawn reviewer reads the run no more, alone or in the list.
        assert code(await a.get(run_url)) == (404, "NOT_FOUND")
        assert (await a.get(f"{PROJECTS}/{pid}/runs")).json()["data"] == []
        assert (await b.get(f"{PROJECTS}/{pid}/runs")).json()["data"] == []
        assert (await pm.get(run_url)).status_code == 200  # positive control
        from uuid import UUID

        from management.notifications.service import notify_project_members

        async def finished_notice():
            async with harness.factory() as db:
                await notify_project_members(db, UUID(pid), "run_finished", run_id=UUID(run["id"]))
                await db.commit()

        async def run_notices(client):
            listed = (await client.get("/api/v1/notifications")).json()["data"]
            return [n["kind"] for n in listed if n["run_id"] == run["id"]]

        await finished_notice()
        assert await run_notices(b) == []
        assert "run_finished" in await run_notices(pm)  # positive control
        second = (await assign(rev_b)).json()["data"]
        await finished_notice()
        assert "run_finished" in await run_notices(b)
        assert (await b.get(run_url)).status_code == 200
        assert [r["id"] for r in (await b.get(f"{PROJECTS}/{pid}/runs")).json()["data"]] == [
            run["id"]
        ]
        approved = await vote(b, rev_b, second["approval_request_id"], second["subject_digest"])
        assert approved.status_code == 200, approved.text
        assert approved.json()["data"]["state"] == "approved"
        closed = (await b.get("/api/v1/review-assignments")).json()["data"]
        assert [(c["id"], c["state"]) for c in closed] == [(second["id"], "closed")]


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
        assert stale.json()["error"]["reason"] == "M01.REAUTH_REQUIRED"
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
