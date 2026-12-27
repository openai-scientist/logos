"""An approval that passes the handoff on at once, without the requester accepting it first."""

from sqlalchemy import select

from management.core.errors import APIError
from management.projects.models import Notification
from management.workspace import links
from tests.helpers.harness import Harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import add_member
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


async def test_an_approval_can_pass_the_handoff_on(harness: Harness):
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
        started = await mate.post(
            runs,
            headers=mutation_headers(pal["csrf_token"]),
            json={"title": "Question", "question_link_id": link["id"]},
        )
        assert started.status_code == 201, started.text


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
