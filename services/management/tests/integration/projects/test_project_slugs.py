from uuid import UUID, uuid4

import pytest
from sqlalchemy import select

from management.identity.models import Tenant, User
from management.projects.models import Project
from management.projects.slugs import slugify
from tests.helpers.harness import Harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS, create_project

BY_SLUG = f"{PROJECTS}/by-slug"


@pytest.mark.parametrize(
    ("name", "slug"),
    [
        ("Role test 2026-12-23", "role-test-2026-12-23"),
        ("Đánh giá Giấc ngủ: đợt 2", "danh-gia-giac-ngu-dot-2"),
        ("  --Sleep__&__memory!!  ", "sleep-memory"),
        ("???", "project"),
        ("睡眠", "project"),
        ("word " * 20, "-".join(["word"] * 12)),
        ("a" * 80, "a" * 60),
        ("6f945618-df72-463c-ab17-a929639c4795", "project-6f945618-df72-463c-ab17-a929639c4795"),
        ("6f945618df72463cab17a929639c4795", "project-6f945618df72463cab17a929639c4795"),
    ],
)
def test_slugify(name: str, slug: str) -> None:
    assert slugify(name) == slug
    assert len(slugify(name)) <= 60


@pytest.mark.asyncio
async def test_a_taken_name_gets_a_number_and_a_rename_keeps_the_slug(harness: Harness) -> None:
    async with harness.client() as client:
        session = await login(harness, client, uid="pm", email="pm@example.com")
        first = await create_project(client, session, name="Sleep Study")
        second = await create_project(client, session, name="sleep study")
        third = await create_project(client, session, name="Sleep-Study")
        assert [p["slug"] for p in (first, second, third)] == [
            "sleep-study",
            "sleep-study-2",
            "sleep-study-3",
        ]
        long = "a" * 70
        assert (await create_project(client, session, name=long))["slug"] == "a" * 60
        assert (await create_project(client, session, name=long))["slug"] == "a" * 58 + "-2"

        renamed = await client.patch(
            f"{PROJECTS}/{first['id']}",
            json={"name": "Memory Study"},
            headers=mutation_headers(session["csrf_token"]),
        )
        assert renamed.json()["data"]["slug"] == "sleep-study"
        found = await client.get(f"{BY_SLUG}/sleep-study")
        assert found.json()["data"]["id"] == first["id"]
        listed = (await client.get(PROJECTS)).json()["data"]
        assert {p["id"]: p["slug"] for p in listed}[second["id"]] == "sleep-study-2"


@pytest.mark.asyncio
async def test_a_slug_taken_between_the_check_and_the_insert_is_tried_again(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    from management.projects import slugs

    real = slugs.free_slug
    calls = []

    async def stale_once(db, tenant_id, name):
        calls.append(name)
        return slugify(name) if len(calls) == 1 else await real(db, tenant_id, name)

    async with harness.client() as client:
        session = await login(harness, client, uid="pm", email="pm@example.com")
        await create_project(client, session, name="Sleep Study")
        monkeypatch.setattr(slugs, "free_slug", stale_once)
        other = await create_project(client, session, name="Sleep Study")
        assert other["slug"] == "sleep-study-2"
        assert len(calls) == 2
        assert (await client.get(PROJECTS)).json()["meta"]["pagination"]["total"] == 2
        # the rest of the creation went through with it
        members = await client.get(f"{PROJECTS}/{other['id']}/members")
        assert members.json()["meta"]["pagination"]["total"] == 1


@pytest.mark.asyncio
async def test_lookup_by_slug_has_the_access_rules_of_lookup_by_id(harness: Harness) -> None:
    async with harness.client() as owner_client, harness.client() as other_client:
        owner = await login(harness, owner_client, uid="pm", email="pm@example.com")
        await login(harness, other_client, uid="out", email="out@example.com")
        project = await create_project(owner_client, owner, name="Sleep Study")

        hidden = await other_client.get(f"{BY_SLUG}/sleep-study")
        by_id = await other_client.get(f"{PROJECTS}/{project['id']}")
        absent = await other_client.get(f"{BY_SLUG}/no-such-project")
        assert hidden.status_code == by_id.status_code == absent.status_code == 404
        assert hidden.json()["error"] == by_id.json()["error"] == absent.json()["error"]
        assert hidden.json()["message"] == by_id.json()["message"] == absent.json()["message"]
        assert (await owner_client.get(f"{BY_SLUG}/sleep-study")).status_code == 200
    async with harness.client() as signed_out:
        assert (await signed_out.get(f"{BY_SLUG}/sleep-study")).status_code == 401


@pytest.mark.asyncio
async def test_two_tenants_may_hold_one_slug_and_each_finds_its_own(harness: Harness) -> None:
    async with harness.client() as client:
        session = await login(harness, client, uid="pm", email="pm@example.com")
        mine = await create_project(client, session, name="Sleep Study")
        async with harness.factory() as db:
            user = await db.scalar(select(User).where(User.email == "pm@example.com"))
            elsewhere = Tenant(id=uuid4(), name="Elsewhere")
            db.add(elsewhere)
            await db.flush()
            theirs = Project(
                tenant_id=elsewhere.id,
                name="Sleep Study",
                slug="sleep-study",
                owner_user_id=user.id,
            )
            db.add(theirs)
            await db.commit()
        found = await client.get(f"{BY_SLUG}/sleep-study")
        assert UUID(found.json()["data"]["id"]) == UUID(mine["id"])
