"""Comments on the report of a study, and the Project Manager's approval of it."""

from uuid import UUID

from sqlalchemy import select

from management.projects.models import Notification, ReportApproval, ReportComment
from management.workspace import studies
from tests.helpers.harness import Harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import add_member, code
from tests.integration.workspace.helpers import open_run, study
from tests.integration.workspace.helpers import workspace as made


async def test_members_talk_about_a_report_and_the_others_are_told(harness: Harness):
    async with (
        harness.client() as client,
        harness.client() as mate,
        harness.client() as stranger,
    ):
        s = await study(harness, client)
        questions = await made(client, s, kind="question", name="Questions")
        of = {"study": await open_run(client, s, questions["id"])}
        url = s.base.removesuffix("/workspaces") + "/research/comments"
        pal = await login(harness, mate, uid="mate", email="mate@example.com")
        theirs = mutation_headers(pal["csrf_token"])
        other = await login(harness, stranger, uid="nobody", email="nobody@example.com")
        await add_member(client, s.session, s.project["id"], "mate@example.com", "researcher")

        written = await mate.post(url, params=of, json={"body": " Why n=40? "}, headers=theirs)
        assert written.status_code == 201, written.text
        comment = written.json()["data"]
        assert comment["body"] == "Why n=40?"
        async with harness.factory() as db:
            told = (
                await db.scalars(select(Notification).where(Notification.kind == "run_commented"))
            ).all()
        assert [(str(n.recipient_user_id), n.subject_id) for n in told] == [
            (s.session["user"]["id"], of["study"])
        ]

        assert code(await client.post(url, params=of, json={"body": " "}, headers=s.headers)) == (
            422,
            "VALIDATION_ERROR",
        )
        wrong = await client.post(url, params={"study": "x"}, json={"body": "a"}, headers=s.headers)
        assert code(wrong) == (404, "NOT_FOUND")
        outside = mutation_headers(other["csrf_token"])
        refused = await stranger.post(url, params=of, json={"body": "a"}, headers=outside)
        assert code(refused) == (404, "NOT_FOUND")
        assert (await stranger.get(url, params=of)).status_code == 404

        one = f"{url}/{comment['id']}"
        assert code(await client.patch(one, json={"body": "mine"}, headers=s.headers)) == (
            403,
            "NOT_YOUR_COMMENT",
        )
        edited = await mate.patch(one, json={"body": "Why n = 40?"}, headers=theirs)
        assert edited.json()["data"]["edited_at"]
        reply = await client.post(url, params=of, json={"body": "See Data"}, headers=s.headers)
        listed = (await client.get(url, params=of)).json()["data"]
        assert [c["body"] for c in listed] == ["Why n = 40?", "See Data"]
        # a Researcher removes only their own; the Project Manager removes any
        assert code(await mate.delete(f"{url}/{reply.json()['data']['id']}", headers=theirs)) == (
            403,
            "NOT_YOUR_COMMENT",
        )
        assert (await client.delete(one, headers=s.headers)).status_code == 200
        assert len((await client.get(url, params=of)).json()["data"]) == 1


async def test_a_manager_approves_a_finished_report_and_it_says_when_it_changed(
    harness: Harness, monkeypatch
):
    def run(status):
        return {"id": "r", "status": status, "finished_at": "2026-12-27"}

    state = {"status": "running"}

    async def studies_of(_db, _project_id):
        line = {"id": "l", "design": None, "execution": run(state["status"])}
        one = {"id": "q", "question": run("completed"), "data": None, "hypothesis": None}
        return {"studies": [{**one, "lines": [line]}], "unused_data": []}

    monkeypatch.setattr(studies, "studies_of", studies_of)
    async with harness.client() as client, harness.client() as mate:
        s = await study(harness, client)
        base = s.base.removesuffix("/workspaces") + "/research"
        of = {"study": "q", "line": "l"}
        pal = await login(harness, mate, uid="mate", email="mate@example.com")
        await add_member(client, s.session, s.project["id"], "mate@example.com", "researcher")

        async def approve(who=client, headers=s.headers, **given):
            return await who.put(f"{base}/approval", params={**of, **given}, headers=headers)

        async def approvals():
            return (await mate.get(f"{base}/approvals")).json()["data"]

        assert code(await approve()) == (409, "REPORT_NOT_FINISHED")
        state["status"] = "completed"
        assert code(await approve(mate, mutation_headers(pal["csrf_token"]))) == (
            403,
            "ROLE_REQUIRED",
        )
        assert code(await approve(line="none")) == (404, "NOT_FOUND")
        assert (await approve()).status_code == 200
        assert (await approve()).status_code == 200  # twice is once
        [standing] = await approvals()
        assert standing["current"] is True

        monkeypatch.setitem(state, "status", "failed")
        assert [a["current"] for a in await approvals()] == [False]
        monkeypatch.setitem(state, "status", "completed")

        activity = await client.get(f"{base.removesuffix('/research')}/activity")
        assert "report.approved" in {i["action"] for i in activity.json()["data"]}
        gone = await client.delete(f"{base}/approval", params=of, headers=s.headers)
        assert gone.status_code == 200
        assert await approvals() == []
        assert code(await client.delete(f"{base}/approval", params=of, headers=s.headers)) == (
            404,
            "NOT_FOUND",
        )
        async with harness.factory() as db:
            kept = (await db.scalars(select(ReportApproval))).all()
        assert len(kept) == 1 and kept[0].withdrawn_at


async def test_deleting_a_project_takes_its_comments(harness: Harness):
    from management.projects.removal import delete_project_rows

    async with harness.client() as client:
        s = await study(harness, client)
        async with harness.factory() as db:
            db.add(
                ReportComment(
                    project_id=UUID(s.project["id"]),
                    study_id="q",
                    author_user_id=UUID(s.session["user"]["id"]),
                    body="hello",
                )
            )
            await db.commit()
            await delete_project_rows(db, UUID(s.project["id"]))
            await db.commit()
            assert await db.scalar(select(ReportComment.id)) is None
