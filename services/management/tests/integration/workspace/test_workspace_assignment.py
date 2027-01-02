"""One project, several datasets, each given by the Project Manager to the member who runs it."""

from httpx import AsyncClient

from tests.helpers.harness import ORIGIN, Harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import add_member, code, remove
from tests.integration.workspace.helpers import records, study, workspace

NOTICES = "/api/v1/notifications"


async def _member(harness, manager, s, browser: AsyncClient, name: str, role="researcher") -> dict:
    email = f"{name}@example.com"
    signed = await login(harness, browser, uid=name, email=email)
    joined = await add_member(manager, s.session, s.project["id"], email, role)
    return {
        "id": signed["user"]["id"],
        "headers": mutation_headers(signed["csrf_token"]),
        "membership": joined["id"],
    }


async def _give(client, s, ws: dict, user_id: str | None, due: str | None = None, headers=None):
    return await client.put(
        f"{s.base}/{ws['id']}/assignee",
        json={"assignee_user_id": user_id, "due": due},
        headers=headers or s.headers,
    )


async def _given(client, s) -> dict[str, tuple]:
    """Who runs the Workspaces the test made; a project opens with one of each kind beside them."""
    listed = (await client.get(s.base)).json()["data"]
    return {
        w["name"]: (w["assignee_user_id"], w["due"])
        for w in listed
        if w["name"] in ("Credit", "Income")
    }


async def test_the_manager_gives_each_dataset_to_a_member_who_is_told(harness: Harness):
    async with (
        harness.client() as client,
        AsyncClient(transport=client._transport, base_url=ORIGIN) as ana,
        AsyncClient(transport=client._transport, base_url=ORIGIN) as bao,
    ):
        s = await study(harness, client)
        first, second = [await workspace(client, s, name=n) for n in ("Credit", "Income")]
        a = await _member(harness, client, s, ana, "ana")
        b = await _member(harness, client, s, bao, "bao")
        given = await _give(client, s, first, a["id"], "2027-01-10")
        assert given.status_code == 200, given.text
        assert given.json()["data"]["assignee_user_id"] == a["id"]
        await _give(client, s, second, b["id"])
        expected = {"Credit": (a["id"], "2027-01-10"), "Income": (b["id"], None)}
        # every member reads who runs what
        assert await _given(client, s) == await _given(ana, s) == expected
        (told,) = [
            n for n in (await ana.get(NOTICES)).json()["data"] if n["kind"] == "workspace_assigned"
        ]
        assert told["workspace_id"] == first["id"] and told["note"] == "Credit, due 2027-01-10"
        # a new due date for the same member is no second notice, and a new member replaces her
        await _give(client, s, first, a["id"], "2027-01-12")
        await _give(client, s, first, b["id"], "2027-01-12")
        assert (await _given(client, s))["Credit"] == (b["id"], "2027-01-12")
        for browser, n in ((ana, 1), (bao, 2)):
            notices = (await browser.get(NOTICES)).json()["data"]
            assert [x["kind"] for x in notices].count("workspace_assigned") == n
        # taken back, it is nobody's; the Workspace's record keeps every assignment
        await _give(client, s, first, None, "2027-01-12")
        assert (await _given(client, s))["Credit"] == (None, None)
        kept = [r for r in await records(harness, first["id"]) if r.kind == "workspace.assigned"]
        assert [r.payload["assignee_user_id"] for r in kept] == [a["id"], a["id"], b["id"], None]


async def test_only_the_manager_gives_and_only_to_a_member_who_contributes(harness: Harness):
    async with (
        harness.client() as client,
        AsyncClient(transport=client._transport, base_url=ORIGIN) as ana,
        AsyncClient(transport=client._transport, base_url=ORIGIN) as rev,
        AsyncClient(transport=client._transport, base_url=ORIGIN) as out,
    ):
        s = await study(harness, client)
        ws = await workspace(client, s, kind="question", name="Credit")
        a = await _member(harness, client, s, ana, "ana")
        r = await _member(harness, client, s, rev, "rev", role="reviewer")
        outside = await login(harness, out, uid="out", email="out@example.com")
        assert (await _give(ana, s, ws, a["id"], headers=a["headers"])).status_code == 403
        for user_id in (r["id"], outside["user"]["id"]):
            refused = await _give(client, s, ws, user_id)
            assert code(refused) == (422, "ASSIGNEE_NOT_A_MEMBER")
        assert await _given(client, s) == {"Credit": (None, None)}
        # it says who answers for the work and shuts nobody out: a Workspace given to the
        # manager stays open to the researcher, as their role in the project allows
        await _give(client, s, ws, s.session["user"]["id"])
        opened = await ana.post(
            f"{s.base}/{ws['id']}/runs",
            headers=a["headers"],
            json={"title": "Study", "question_intake": {"mode": "literature_only"}},
        )
        assert opened.status_code == 201, opened.text


async def test_a_member_who_left_holds_no_workspace(harness: Harness):
    async with (
        harness.client() as client,
        AsyncClient(transport=client._transport, base_url=ORIGIN) as ana,
    ):
        s = await study(harness, client)
        ws = await workspace(client, s, name="Credit")
        a = await _member(harness, client, s, ana, "ana")
        await _give(client, s, ws, a["id"])
        gone = await remove(client, s.session, s.project["id"], a["membership"])
        assert gone.status_code in (200, 204), gone.text
        assert await _given(client, s) == {"Credit": (None, None)}
