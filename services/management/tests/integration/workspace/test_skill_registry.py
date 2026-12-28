"""Who may write a Skill, and a Workspace that uses a newer version only once it is accepted."""

from uuid import UUID

from agents.testing import assistant_message, function_call
from logos_agent import READ_SKILL
from sqlalchemy import select

from management.identity.models import User, UserPlatformRole
from management.workspace.models import AgentSession, Workspace
from management.workspace.record import study_reads
from management.workspace.turns import make_runtime
from tests.helpers.harness import Harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import add_member, create_project
from tests.integration.workspace.helpers import (
    agent_session,
    records,
    study,
    turn,
    workspace,
)

SKILLS = "/api/v1/skills"
BODY = "When a value repeats at the end of a column, give two readings of it. " * 5


async def _admin(harness: Harness, client, email="maintainer@example.com"):
    session = await login(harness, client, uid="maintainer", email=email)
    async with harness.factory() as db:
        user = await db.scalar(select(User).where(User.email_normalized == email))
        db.add(UserPlatformRole(user_id=user.id))
        await db.commit()
    return session


async def _new(client, session, *, name, scope="platform", project_id=None, stages=("data",)):
    body = {
        "name": name,
        "scope": scope,
        "description": f"When {name} applies.",
        "stages": list(stages),
        "body": BODY,
    }
    if project_id is not None:
        body["project_id"] = project_id
    return await client.post(SKILLS, json=body, headers=mutation_headers(session["csrf_token"]))


async def _publish(client, session, skill_id, number=1):
    return await client.post(
        f"{SKILLS}/{skill_id}/versions/{number}/publish",
        headers=mutation_headers(session["csrf_token"]),
    )


async def _skill(client, session, **kw) -> str:
    made = await _new(client, session, **kw)
    assert made.status_code == 201, made.text
    published = await _publish(client, session, made.json()["data"]["id"])
    assert published.status_code == 200, published.text
    return made.json()["data"]["id"]


async def _runtime(harness, ws_id: str, sess_id: str):
    async with study_reads(harness.app.state) as db:
        ws_row = await db.get(Workspace, UUID(ws_id))
        row = await db.get(AgentSession, UUID(sess_id))
    return ws_row, await make_runtime(harness.app.state, ws_row, row, row.created_by)


async def test_only_a_maintainer_writes_a_platform_skill_and_members_their_projects(
    harness: Harness,
):
    async with harness.client() as other:  # a member, and someone of another project only
        await login(harness, other, uid="member", email="member@example.com")
        await login(harness, other, uid="outsider", email="outsider@example.com")
    async with harness.client() as client:
        lead = await login(harness, client, uid="lead", email="lead@example.com")
        project = await create_project(client, lead)
        other_project = await create_project(client, lead, name="Study B")
        await add_member(client, lead, project["id"], "member@example.com", "researcher")
        await add_member(client, lead, other_project["id"], "outsider@example.com", "researcher")

        refused = await _new(client, lead, name="lead-platform")
        assert refused.status_code == 403
        assert refused.json()["error"]["code"] == "PLATFORM_MAINTAINER_REQUIRED"

        member = await login(harness, client, uid="member", email="member@example.com")
        made = await _new(
            client, member, name="our-codebook", scope="project", project_id=project["id"]
        )
        assert made.status_code == 201, made.text
        skill_id = made.json()["data"]["id"]
        assert (await _publish(client, member, skill_id)).status_code == 200

        outsider = await login(harness, client, uid="outsider", email="outsider@example.com")
        foreign = await _new(
            client, outsider, name="their-codebook", scope="project", project_id=project["id"]
        )
        assert foreign.status_code == 404
        mine = await _new(
            client,
            outsider,
            name="their-codebook",
            scope="project",
            project_id=other_project["id"],
        )
        assert mine.status_code == 201
        headers = mutation_headers(outsider["csrf_token"])
        add = await client.post(
            f"{SKILLS}/{skill_id}/versions",
            json={"description": "d", "body": BODY},
            headers=headers,
        )
        assert add.status_code == 404
        listed = (await client.get(SKILLS, params={"project_id": other_project["id"]})).json()
        assert "our-codebook" not in {s["name"] for s in listed["data"]}

        admin = await _admin(harness, client)
        made = await _new(client, admin, name="maintained")
        assert made.status_code == 201
        assert (await _publish(client, admin, made.json()["data"]["id"])).status_code == 200


async def test_a_new_version_is_offered_and_accepting_it_pins_it(harness: Harness):
    async with harness.client() as client, harness.client() as maint:
        admin = await _admin(harness, maint)
        skill_id = await _skill(maint, admin, name="careful-codes")
        s = await study(
            harness,
            client,
            steps=[
                [function_call(READ_SKILL, {"name": "careful-codes"}, call_id="r1")],
                *([assistant_message("one")] for _ in range(2)),
                [function_call(READ_SKILL, {"name": "careful-codes"}, call_id="r2")],
                *([assistant_message("two")] for _ in range(2)),
                [function_call(READ_SKILL, {"name": "careful-codes"}, call_id="r3")],
                *([assistant_message("three")] for _ in range(2)),
            ],
        )
        ws = await workspace(client, s)
        sess = await agent_session(client, s, ws["id"])
        await turn(harness, client, s, ws["id"], sess["id"])  # pins version 1

        headers = mutation_headers(admin["csrf_token"])
        url = f"{SKILLS}/{skill_id}/versions"
        await maint.post(url, json={"description": "Newer.", "body": BODY + "v2"}, headers=headers)
        assert (await _publish(maint, admin, skill_id, 2)).status_code == 200

        listed = (await client.get(f"{s.base}/{ws['id']}/data/skills")).json()["data"]
        (codes,) = [x for x in listed if x["name"] == "careful-codes"]
        assert codes["version"] == 1 and codes["pinned"] and codes["upgrade"] == {"version": 2}
        await turn(harness, client, s, ws["id"], sess["id"])  # still version 1
        kept = [r for r in await records(harness, ws["id"]) if r.kind == "skill.read"]
        assert [r.payload["version"] for r in kept] == [1, 1]
        offered = [r for r in await records(harness, ws["id"]) if r.kind == "skill.upgrade_offered"]
        assert [(r.payload["pinned"], r.payload["version"]) for r in offered] == [(1, 2)]

        # a new Workspace reads the current version from the start
        fresh = await workspace(client, s, name="Data B")
        listed = (await client.get(f"{s.base}/{fresh['id']}/data/skills")).json()["data"]
        (codes,) = [x for x in listed if x["name"] == "careful-codes"]
        assert codes["version"] == 2 and not codes["pinned"] and codes["upgrade"] is None

        accepted = await client.post(
            f"{s.base}/{ws['id']}/skills/careful-codes/upgrade", headers=s.headers
        )
        assert accepted.status_code == 200, accepted.text
        assert accepted.json()["data"] == {
            "name": "careful-codes",
            "from": 1,
            "version": 2,
            "sha256": accepted.json()["data"]["sha256"],
        }
        upgraded = [r for r in await records(harness, ws["id"]) if r.kind == "skill.upgraded"]
        assert [(r.payload["from"], r.payload["version"]) for r in upgraded] == [(1, 2)]
        await turn(harness, client, s, ws["id"], sess["id"])
        reads = [r for r in await records(harness, ws["id"]) if r.kind == "skill.read"]
        assert [r.payload["version"] for r in reads] == [1, 1, 2]
        again = await client.post(
            f"{s.base}/{ws['id']}/data/skills/careful-codes/upgrade", headers=s.headers
        )
        assert again.status_code == 409

        # deprecated: gone for a Workspace that never read it, still read where it is pinned
        await maint.post(f"{url}/2/deprecate", json={"reason": "no gain"}, headers=headers)
        newest = await workspace(client, s, name="Data C")
        listed = (await client.get(f"{s.base}/{newest['id']}/data/skills")).json()["data"]
        assert "careful-codes" not in {x["name"] for x in listed}
        listed = (await client.get(f"{s.base}/{ws['id']}/data/skills")).json()["data"]
        (codes,) = [x for x in listed if x["name"] == "careful-codes"]
        assert codes["version"] == 2 and codes["status"] == "deprecated"
        _, runtime = await _runtime(harness, ws["id"], sess["id"])
        assert "- careful-codes: Newer. (deprecated)" in runtime.instructions
