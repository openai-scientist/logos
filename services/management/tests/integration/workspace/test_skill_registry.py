"""The Skill Registry: a Skill is created, published and deprecated through the API, and a
published version never changes; only a platform maintainer writes a platform Skill, and a
project's members write their project's only. A Workspace's agent sees the index for its stage,
reads the version the Workspace pinned, and each read is a ``skill.read`` record with its version
and hash; a newer version is offered, and accepting it pins it. The critic sees no project
Skill. The seed loads the repository's Skills once, and a changed one as a new version."""

import importlib.util
import shutil
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID

import sqlalchemy as sa
from agents.testing import assistant_message, function_call
from alembic.migration import MigrationContext
from alembic.operations import Operations
from logos_agent import PROJECT_LABEL, READ_SKILL
from sqlalchemy import func, select

from management.identity.models import User, UserPlatformRole
from management.skills import service as skills
from management.skills.models import Skill, SkillVersion, WorkspaceSkillPin
from management.workspace.data import critic
from management.workspace.data.agent import WorkspaceSkills
from management.workspace.data.store import Actor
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
SEEDED = {
    "codes-and-zeros",
    "dataset-context",
    "explaining-to-a-beginner",
    "leakage-and-timing",
    "missing-mechanisms",
    "unit-of-observation",
}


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


async def test_a_skill_is_created_published_and_deprecated_and_a_published_version_is_fixed(
    harness: Harness,
):
    async with harness.client() as client:
        admin = await _admin(harness, client)
        headers = mutation_headers(admin["csrf_token"])
        made = await _new(client, admin, name="careful-codes")
        assert made.status_code == 201, made.text
        skill = made.json()["data"]
        assert skill["current"] is None and skill["versions"][0]["status"] == "draft"
        url = f"{SKILLS}/{skill['id']}/versions"

        edited = await client.patch(f"{url}/1", json={"body": BODY + "Edited."}, headers=headers)
        assert edited.status_code == 200 and edited.json()["data"]["body"].endswith("Edited.")
        assert (await _publish(client, admin, skill["id"])).status_code == 200

        # a published version never changes: a change is a new version
        fixed = await client.patch(f"{url}/1", json={"body": "Changed."}, headers=headers)
        assert fixed.status_code == 409 and fixed.json()["error"]["code"] == "VERSION_IMMUTABLE"
        again = await _publish(client, admin, skill["id"])
        assert again.status_code == 409
        second = await client.post(
            url, json={"description": "When codes.", "body": BODY + "v2"}, headers=headers
        )
        assert second.status_code == 201 and second.json()["data"]["number"] == 2
        assert (await _publish(client, admin, skill["id"], 2)).status_code == 200

        gone = await client.post(
            f"{url}/2/deprecate",
            json={"reason": "the ablation shows no gain", "ablation": {"delta": 0.0}},
            headers=headers,
        )
        assert gone.status_code == 200, gone.text
        read = (await client.get(f"{SKILLS}/{skill['id']}")).json()["data"]
        assert [v["status"] for v in read["versions"]] == ["published", "deprecated"]
        assert read["versions"][0]["body"] == BODY + "Edited."
        assert read["versions"][1]["deprecation"]["ablation"] == {"delta": 0.0}
        assert read["current"] is None  # deprecated: out of the index of a new Workspace

        too_long = await client.post(
            url, json={"description": "d", "body": "x" * 20_001}, headers=headers
        )
        assert too_long.status_code == 422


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


async def test_the_index_follows_the_stage_reads_the_pinned_version_and_records_each_read(
    harness: Harness,
):
    async with harness.client() as client:
        admin = await _admin(harness, client)
        await _skill(client, admin, name="careful-codes")
        await _skill(client, admin, name="design-only", stages=("design",))
        s = await study(
            harness,
            client,
            steps=[
                [function_call(READ_SKILL, {"name": "careful-codes"}, call_id="r1")],
                [assistant_message("read")],
            ],
        )
        await _project_skill(client, s)
        ws = await workspace(client, s)
        sess = await agent_session(client, s, ws["id"])
        _, runtime = await _runtime(harness, ws["id"], sess["id"])
        assert "- careful-codes: When careful-codes applies." in runtime.instructions
        assert "design-only" not in runtime.instructions  # another stage's
        assert "- codes-and-zeros:" in runtime.instructions  # seeded
        assert BODY.strip() not in runtime.instructions

        turn_id = await turn(harness, client, s, ws["id"], sess["id"])
        (read,) = [r for r in await records(harness, ws["id"]) if r.kind == "skill.read"]
        async with harness.factory() as db:
            version = await db.scalar(
                select(SkillVersion)
                .join(Skill, Skill.id == SkillVersion.skill_id)
                .where(Skill.name == "careful-codes")
            )
            pins = list(await db.scalars(select(WorkspaceSkillPin)))
        assert read.payload["name"] == "careful-codes"
        assert read.payload["version"] == 1 and read.payload["sha256"] == version.sha256
        assert read.payload["turn_id"] == turn_id and read.payload["pinned_now"] is True
        assert [p.version_id for p in pins] == [version.id]


async def _project_skill(client, s, name="our-codebook") -> str:
    return await _skill(client, s.session, name=name, scope="project", project_id=s.project["id"])


async def test_a_new_version_is_offered_and_accepting_it_pins_it(harness: Harness):
    async with harness.client() as client, harness.client() as maint:
        admin = await _admin(harness, maint)
        skill_id = await _skill(maint, admin, name="careful-codes")
        s = await study(
            harness,
            client,
            steps=[
                [function_call(READ_SKILL, {"name": "careful-codes"}, call_id="r1")],
                [assistant_message("one")],
                [function_call(READ_SKILL, {"name": "careful-codes"}, call_id="r2")],
                [assistant_message("two")],
                [function_call(READ_SKILL, {"name": "careful-codes"}, call_id="r3")],
                [assistant_message("three")],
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
        fresh = await workspace(client, s, name="Dữ liệu B")
        listed = (await client.get(f"{s.base}/{fresh['id']}/data/skills")).json()["data"]
        (codes,) = [x for x in listed if x["name"] == "careful-codes"]
        assert codes["version"] == 2 and not codes["pinned"] and codes["upgrade"] is None

        accepted = await client.post(
            f"{s.base}/{ws['id']}/data/skills/careful-codes/upgrade", headers=s.headers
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
        newest = await workspace(client, s, name="Dữ liệu C")
        listed = (await client.get(f"{s.base}/{newest['id']}/data/skills")).json()["data"]
        assert "careful-codes" not in {x["name"] for x in listed}
        listed = (await client.get(f"{s.base}/{ws['id']}/data/skills")).json()["data"]
        (codes,) = [x for x in listed if x["name"] == "careful-codes"]
        assert codes["version"] == 2 and codes["status"] == "deprecated"
        _, runtime = await _runtime(harness, ws["id"], sess["id"])
        assert "- careful-codes: Newer. (deprecated)" in runtime.instructions


async def test_the_critic_sees_no_project_skill_and_a_project_skill_is_labelled(
    harness: Harness,
):
    async with harness.client() as client:
        s = await study(harness, client)
        await _project_skill(client, s)
        ws = await workspace(client, s)
        sess = await agent_session(client, s, ws["id"])
        ws_row, runtime = await _runtime(harness, ws["id"], sess["id"])
        label = runtime.instructions.index(PROJECT_LABEL)
        assert runtime.instructions.index("- our-codebook") > label
        assert runtime.instructions.index("- codes-and-zeros") < label
        assert READ_SKILL in runtime.specs

        platform = await critic._platform_skills(
            harness.app.state, ws_row.id, Actor("agent", None, "critic:test")
        )
        assert isinstance(platform, WorkspaceSkills)
        assert "our-codebook" not in {x.name for x in platform.index()}
        assert await platform.read("our-codebook", turn_id=None) is None
        context = SimpleNamespace(app_state=harness.app.state, workspace_id=ws_row.id)
        box = SimpleNamespace(available=False)
        judge = critic._runtime(s.model, context, [], "Review.", box, blind=True, skills=platform)
        assert "our-codebook" not in judge.instructions and PROJECT_LABEL not in judge.instructions
        assert "- codes-and-zeros:" in judge.instructions


async def test_the_seed_loads_the_starting_skills_once_and_a_change_as_a_new_version(
    harness: Harness, tmp_path: Path
):
    async with harness.factory() as db:
        made = await skills.seed(db, skills.seed_directories())
        await db.commit()
    assert {v.sha256 for v in made} and len(made) == 6
    async with harness.factory() as db:
        names = set(await db.scalars(select(Skill.name).where(Skill.scope == "platform")))
        assert names == SEEDED
        assert await skills.seed(db, skills.seed_directories()) == []  # nothing twice
        await db.commit()

    copied = tmp_path / "skills"
    shutil.copytree(skills.seed_directories()[0], copied)
    target = copied / "codes-and-zeros.md"
    target.write_text(target.read_text(encoding="utf-8") + "\nOne more line.", encoding="utf-8")
    async with harness.factory() as db:
        changed = await skills.seed(db, [copied])
        await db.commit()
        assert [(v.number, v.status) for v in changed] == [(2, "published")]
        total = await db.scalar(select(func.count()).select_from(SkillVersion))
    assert total == 7


async def test_a_workspace_agent_reads_the_registry_not_the_files(harness: Harness, tmp_path: Path):
    copied = tmp_path / "skills"
    shutil.copytree(skills.seed_directories()[0], copied)
    harness.app.state.skill_seeds = [copied]
    async with harness.client() as client:
        s = await study(
            harness,
            client,
            steps=[
                [function_call(READ_SKILL, {"name": "codes-and-zeros"}, call_id="r1")],
                [assistant_message("read")],
            ],
        )
        ws = await workspace(client, s)
        sess = await agent_session(client, s, ws["id"])
        _, runtime = await _runtime(harness, ws["id"], sess["id"])
        assert "- codes-and-zeros:" in runtime.instructions
        # the file changes on disk: the agent still reads what the Registry holds
        target = copied / "codes-and-zeros.md"
        target.write_text("---\nname: codes-and-zeros\nwhen: Never.\n---\nChanged.", "utf-8")
        await turn(harness, client, s, ws["id"], sess["id"])
        (read,) = [r for r in await records(harness, ws["id"]) if r.kind == "skill.read"]
        async with harness.factory() as db:
            held = await db.scalar(
                select(SkillVersion)
                .join(Skill, Skill.id == SkillVersion.skill_id)
                .where(Skill.name == "codes-and-zeros")
            )
        assert read.payload["sha256"] == held.sha256 and "Changed." not in held.body


def test_the_migration_creates_the_tables_the_models_use_and_goes_back():
    versions = Path(__file__).resolve().parents[3] / "alembic" / "versions"
    path = versions / "20261208_0110_skill_registry.py"
    spec = importlib.util.spec_from_file_location("skill_registry_migration", path)
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    engine = sa.create_engine("sqlite://")
    with engine.begin() as connection:
        connection.execute(sa.text("PRAGMA foreign_keys=OFF"))
        for parent in ("projects", "users", "workspaces"):
            connection.execute(sa.text(f"CREATE TABLE {parent} (id CHAR(32) PRIMARY KEY)"))
        with Operations.context(MigrationContext.configure(connection)):
            migration.upgrade()
        inspector = sa.inspect(connection)
        for model in (Skill, SkillVersion, WorkspaceSkillPin):
            table = model.__table__
            columns = {c["name"] for c in inspector.get_columns(table.name)}
            assert columns == {c.name for c in table.columns}, table.name
            indexes = {i["name"] for i in inspector.get_indexes(table.name)}
            assert indexes == {i.name for i in table.indexes}, table.name
        with Operations.context(MigrationContext.configure(connection)):
            migration.downgrade()
        assert not {"skills", "skill_versions", "workspace_skill_pins"} & set(
            sa.inspect(connection).get_table_names()
        )
