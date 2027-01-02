"""An approval that passes the handoff on at once, without the requester accepting it first."""

from uuid import UUID

from sqlalchemy import select

from management.core.errors import APIError
from management.core.sessions import Principal
from management.identity.models import User
from management.projects.models import Notification
from management.workspace import links, objects, runs_routes
from management.workspace.links_routes import hand_on
from management.workspace.models import Workspace
from management.workspace.question import phase_hooks
from management.workspace.record import study_writes
from tests.helpers.harness import Harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import add_member
from tests.integration.workspace import test_workspace_runs as run_tests
from tests.integration.workspace.helpers import study, workspace
from tests.integration.workspace.test_workspace_multi_outcome import _two_outcome_workspace
from tests.integration.workspace.test_workspace_runs import _published_run


async def _asked(harness, client, mate):
    """A handoff a Researcher asked for, and the manager who decides it."""
    s, data, question, run = await _published_run(harness, client)
    pal = await login(harness, mate, uid="mate", email="mate@example.com")
    await add_member(client, s.session, s.project["id"], "mate@example.com", "researcher")
    project = s.base.removesuffix("/workspaces")
    made = await mate.post(
        f"{project}/links",
        headers=mutation_headers(pal["csrf_token"]),
        json={
            "source_workspace_id": data["id"],
            "target_workspace_id": question["id"],
            "run_id": run["id"],
            "message": "Use it",
            "question_intake": {"mode": "dsw", "documents": []},
        },
    )
    assert made.status_code == 201, made.text
    link = made.json()["data"]
    return s, question, pal, link, f"{project}/links/{link['id']}/decision"


async def _told(harness, kind):
    async with harness.factory() as db:
        rows = await db.scalars(select(Notification).where(Notification.kind == kind))
        return [(str(n.recipient_user_id), n.note) for n in rows]


async def test_an_approval_can_pass_the_handoff_on(harness: Harness, monkeypatch):
    began = []
    monkeypatch.setattr(phase_hooks, "go_on", lambda *given: began.append((given[1], given[3])))
    async with harness.client() as client, harness.client() as mate:
        s, question, pal, link, url = await _asked(harness, client, mate)
        body = {"version": link["version"], "decision": "approve", "pass_on": True}
        decided = await client.post(url, json=body, headers=s.headers)
        assert decided.status_code == 200, decided.text
        said = decided.json()["data"]
        manager = s.session["user"]["id"]
        assert said["status"] == "accepted"
        # the record says who did it, and for whom
        assert (said["response"]["by"], said["response"]["for_requester"]) == (manager, True)
        assert said["requested_by"] == pal["user"]["id"]
        assert await _told(harness, "link_decided") == [
            (pal["user"]["id"], f"approved. {link['target']['workspace_name']} has it now")
        ]
        assert await _told(harness, "link_answered") == []
        # it opens no Run: the researcher starts it, from what arrived
        runs = f"{s.base}/{question['id']}/runs"
        assert (await mate.get(runs)).json()["data"] == []
        began.clear()  # what begins as it arrives finds no Run to work in
        started = await mate.post(
            runs,
            headers=mutation_headers(pal["csrf_token"]),
            json={"title": "Question", "question_link_id": link["id"]},
        )
        assert started.status_code == 201, started.text
        # with a Run to work in, the assistant begins: nobody meets an empty screen
        assert began == [(UUID(question["id"]), phase_hooks.GREET)]


async def test_an_approval_that_cannot_be_passed_on_waits_for_the_requester(
    harness: Harness, monkeypatch
):
    async def refused(*_args, **_kwargs):
        raise APIError(409, "ITEM_SUPERSEDED", "replaced")

    async with harness.client() as client, harness.client() as mate:
        s, _, pal, link, url = await _asked(harness, client, mate)
        monkeypatch.setattr(links, "respond", refused)
        body = {"version": link["version"], "decision": "approve", "pass_on": True}
        decided = await client.post(url, json=body, headers=s.headers)
        assert decided.json()["data"]["status"] == "approved"
        [(person, note)] = await _told(harness, "link_decided")
        assert person == pal["user"]["id"] and "Accept it so" in note


async def test_conditions_are_accepted_by_the_requester_before_they_bind(harness: Harness):
    async with harness.client() as client, harness.client() as mate:
        s, question, pal, link, url = await _asked(harness, client, mate)
        body = {
            "version": link["version"], "decision": "approve", "pass_on": True,
            "conditions": ["  Only rows from 2020 on ", " "],
        }  # fmt: skip
        refused = await client.post(
            url, json={**body, "decision": "reject", "reason": "No"}, headers=s.headers
        )
        assert refused.status_code == 422, refused.text
        decided = (await client.post(url, json=body, headers=s.headers)).json()["data"]
        assert decided["status"] == "approved"
        assert decided["decision"]["conditions"] == ["Only rows from 2020 on"]
        name = link["target"]["workspace_name"]
        assert await _told(harness, "link_decided") == [
            (
                pal["user"]["id"],
                f"approved with conditions: Only rows from 2020 on. Accept it so {name} can use it",
            )
        ]
        inbox = (await mate.get("/api/v1/inbox/platform")).json()["data"]
        assert [i["summary"] for i in inbox if i["kind"] == "handoff"] == [
            "Approved with conditions: read and accept them"
        ]
        headers = mutation_headers(pal["csrf_token"])
        accepted = await mate.post(
            url.replace("/decision", "/response"), json={"accept": True}, headers=headers
        )
        assert accepted.status_code == 200, accepted.text
        started = await mate.post(
            f"{s.base}/{question['id']}/runs", headers=headers,
            json={"title": "Question", "question_link_id": link["id"]},
        )  # fmt: skip
        assert started.json()["data"]["conditions"] == ["Only rows from 2020 on"]


async def _locked_family(harness, design_ws: dict, locker: str, *, alone: bool) -> list[dict]:
    """A handed family of one design, as the lock and the hand-on write it."""
    async with study_writes(harness.app.state, UUID(design_ws["id"])) as db:
        workspace = await db.get(Workspace, UUID(design_ws["id"]))
        lock = await objects.create_object(
            db, workspace, object_kind="design.protocol", status="committed", actor_kind="user",
            actor_user_id=UUID(locker), summary="Locked",
            data={"approved_version": 1, **({"self_approved": True} if alone else {})},
        )  # fmt: skip
        members = [{"design_id": lock.object_id, "version": lock.version}]
        row = await objects.create_object(
            db, workspace, object_kind="design.handed", status="committed", actor_kind="user",
            actor_user_id=UUID(locker), summary="Handed on", data={"members": members},
        )  # fmt: skip
        return [{"object_id": row.object_id, "kind": "design.handed", "version": row.version}]


async def test_a_lock_stands_for_the_approval_of_its_handoff(harness: Harness):
    async with harness.client() as client, harness.client() as mate:
        s = await study(harness, client)
        design_ws = await workspace(client, s, kind="design", name="Design")
        me, project_id = s.session["user"]["id"], UUID(s.project["id"])

        async def approval(items):
            async with harness.factory() as db:
                return await links._approval_of_locks(db, project_id, items)

        by_another = await _locked_family(harness, design_ws, me, alone=False)
        by_its_designer = await _locked_family(harness, design_ws, me, alone=True)
        found = await approval(by_another)
        assert (found["by"], found["self_approved"], found["approved_items"]) == (
            me, False, by_another
        )  # fmt: skip
        assert (await approval(by_its_designer))["self_approved"] is True
        assert await approval([{**by_another[0], "kind": "question.handed"}]) is None
        assert await approval([{**by_another[0], "object_id": "gone"}]) is None

        # with a second manager, a plan its own designer locked is read by someone else first
        await login(harness, mate, uid="mate", email="mate@example.com")
        await add_member(client, s.session, s.project["id"], "mate@example.com", "project_manager")
        assert await approval(by_its_designer) is None
        assert await approval(by_another) is not None


async def _hand_on(harness, user_id, s, data, run):
    async with harness.factory() as db:
        user = await db.get(User, UUID(str(user_id)))
        source = await db.get(Workspace, UUID(data["id"]))
    principal = Principal(user=user, session=None, raw_secret="")
    return await hand_on(harness.app.state, principal, UUID(s.project["id"]), source, run["id"], "")


async def test_the_only_manager_hands_a_run_on_with_the_click_that_completes_it(
    harness: Harness,
):
    async with harness.client() as client:
        s, data, _, first = await _published_run(harness, client)
        me = s.session["user"]["id"]
        made = await _hand_on(harness, me, s, data, first)
        assert (made["status"], made["target"]["kind"]) == ("accepted", "question")
        assert made["decision"]["self_approved"] is True
        # another page that completes the same Run asks for nothing more
        assert (await _hand_on(harness, me, s, data, first))["id"] == made["id"]
        found = (await client.get(f"{s.base.removesuffix('/workspaces')}/links")).json()["data"]
        assert len(found) == 1


async def test_completing_a_run_answers_with_its_handoff(harness: Harness, monkeypatch):
    async def told(_state, _principal, _project, workspace, run_id, note):
        return {"status": "submitted", "of": [workspace.kind, run_id, note]}

    monkeypatch.setattr(runs_routes, "hand_on", told)
    async with harness.client() as client:
        s, ws, _, version = await _two_outcome_workspace(harness, client, "explore")
        run = await run_tests._start(
            client,
            s,
            ws,
            aim="explore",
            outcome="y",
            inputs=[{"dataset_version_id": version, "role": "primary"}],
        )
        url = f"{s.base}/{ws['id']}/runs/{run['id']}/finish"
        done = await client.post(
            url, json={"status": "completed", "hand_on": True}, headers=s.headers
        )
        assert done.status_code == 200, done.text
        answer = done.json()["data"]
        assert answer["status"] == "completed"
        assert answer["handed_on"] == {"status": "submitted", "of": ["data", run["id"], ""]}


async def test_with_another_manager_the_same_click_asks_for_their_approval(harness: Harness):
    async with harness.client() as client, harness.client() as mate:
        s, data, _, run = await _published_run(harness, client)
        pal = await login(harness, mate, uid="mate", email="mate@example.com")
        await add_member(client, s.session, s.project["id"], "mate@example.com", "project_manager")
        # the other manager's page completes it: who published it still asks, and they decide
        made = await _hand_on(harness, pal["user"]["id"], s, data, run)
        assert (made["status"], made["requested_by"]) == ("submitted", s.session["user"]["id"])
        assert [who for who, _ in await _told(harness, "link_requested")] == [pal["user"]["id"]]


async def test_a_run_that_published_nothing_is_not_handed_on(harness: Harness):
    async with harness.client() as client:
        s, data, _, version = await _two_outcome_workspace(harness, client, "explore")
        run = await run_tests._start(
            client,
            s,
            data,
            aim="explore",
            outcome="y",
            inputs=[{"dataset_version_id": version, "role": "primary"}],
        )
        assert await _hand_on(harness, s.session["user"]["id"], s, data, run) is None
