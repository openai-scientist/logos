"""Spending limits: the sign-up gate, the active-run limits and the monthly token limits."""

from datetime import UTC, datetime
from uuid import UUID, uuid4

from sqlalchemy import func, select

from management.identity.models import EmailOtp, User
from management.research.models import CostEntry, ResearchRun, RunEvent
from management.research.orchestrator import accept_stage
from management.research.platform_settings import load_platform_settings, save_platform_settings
from tests.helpers.harness import Harness
from tests.helpers.identity import login, mutation_headers, post, sign_in, start
from tests.helpers.projects import PROJECTS, code, create_project
from tests.helpers.research import open_pipeline, publish, spend, start_run


async def user_with_projects(harness: Harness, uid: str, count: int):
    """A signed-in user (a client of their own) and `count` empty projects."""
    client = harness.client()
    session = await login(harness, client, uid=uid, email=f"{uid}@example.com")
    projects = [await create_project(client, session, name=f"{uid} {n}") for n in range(count)]
    return client, session, projects


async def run_in(client, session, project):
    return await start_run(client, session, project["id"], "")


async def raise_budget(client, session, project, run):
    return await client.post(
        f"{PROJECTS}/{project['id']}/runs/{run['id']}/budget",
        json={"token_budget": run["token_budget"] + 1},
        headers=mutation_headers(session["csrf_token"]),
    )


async def book(harness: Harness, run_id: str, tokens: int) -> None:
    """Put a ledger entry of `tokens` input tokens on a run, now."""
    async with harness.factory() as db:
        run = await db.get(ResearchRun, UUID(run_id))
        db.add(
            CostEntry(
                project_id=run.project_id,
                run_id=run.id,
                source="stage",
                source_id=uuid4(),
                source_key=uuid4().hex,
                input_tokens=tokens,
                output_tokens=0,
                occurred_at=datetime.now(UTC),
            )
        )
        await db.commit()


async def test_the_third_active_run_of_one_user_is_refused_and_another_user_still_starts(
    harness: Harness,
) -> None:
    await harness.set_platform(max_active_runs_per_user=2)
    client, session, projects = await user_with_projects(harness, "alice", 3)
    assert (await run_in(client, session, projects[0])).status_code == 201
    assert (await run_in(client, session, projects[1])).status_code == 201
    refused = await run_in(client, session, projects[2])
    assert code(refused) == (409, "USER_RUN_LIMIT")
    assert "Wait for one to finish" in refused.json()["message"]
    async with harness.factory() as db:
        assert await db.scalar(select(func.count()).select_from(ResearchRun)) == 2

    other, other_session, (other_project,) = await user_with_projects(harness, "bob", 1)
    assert (await run_in(other, other_session, other_project)).status_code == 201


async def test_total_active_runs_at_the_limit_refuse_any_user(harness: Harness) -> None:
    await harness.set_platform(max_active_runs_per_user=2, max_active_runs_total=2)
    client, session, projects = await user_with_projects(harness, "alice", 2)
    assert (await run_in(client, session, projects[0])).status_code == 201
    other, other_session, (other_project,) = await user_with_projects(harness, "bob", 1)
    assert (await run_in(other, other_session, other_project)).status_code == 201

    assert code(await run_in(client, session, projects[1])) == (409, "PLATFORM_RUN_LIMIT")
    third, third_session, (third_project,) = await user_with_projects(harness, "carol", 1)
    assert code(await run_in(third, third_session, third_project)) == (409, "PLATFORM_RUN_LIMIT")


async def test_a_run_waiting_for_review_leaves_its_slot_in_both_limits(harness: Harness) -> None:
    await harness.set_platform(max_active_runs_per_user=1, max_active_runs_total=1)
    client, session, projects = await user_with_projects(harness, "alice", 2)
    first = (await run_in(client, session, projects[0])).json()["data"]
    assert code(await run_in(client, session, projects[1])) == (409, "PLATFORM_RUN_LIMIT")

    async with harness.factory() as db:
        (await db.get(ResearchRun, UUID(first["id"]))).status = "awaiting_review"
        await db.commit()
    assert (await run_in(client, session, projects[1])).status_code == 201
    # The project of that run stays busy: only the two limits changed.
    assert code(await run_in(client, session, projects[0])) == (409, "PLATFORM_RUN_LIMIT")


async def test_ledger_over_the_user_limit_refuses_that_user_only(harness: Harness) -> None:
    await harness.set_platform(user_monthly_token_limit=1000)
    client, session, projects = await user_with_projects(harness, "alice", 2)
    first = (await run_in(client, session, projects[0])).json()["data"]
    await book(harness, first["id"], 1000)

    assert code(await run_in(client, session, projects[1])) == (409, "USER_TOKEN_LIMIT")
    other, other_session, (other_project,) = await user_with_projects(harness, "bob", 1)
    assert (await run_in(other, other_session, other_project)).status_code == 201


async def test_a_budget_raise_is_refused_at_the_user_limit(harness: Harness) -> None:
    await harness.set_platform(user_monthly_token_limit=1000)
    client, session, (project,) = await user_with_projects(harness, "alice", 1)
    run = (await run_in(client, session, project)).json()["data"]
    await book(harness, run["id"], 1000)
    assert code(await raise_budget(client, session, project, run)) == (409, "USER_TOKEN_LIMIT")


async def test_ledger_of_several_users_over_the_platform_limit_refuses_everyone(
    harness: Harness,
) -> None:
    await harness.set_platform(platform_monthly_token_limit=1000)
    client, session, (project,) = await user_with_projects(harness, "alice", 1)
    other, other_session, (other_project,) = await user_with_projects(harness, "bob", 1)
    first = (await run_in(client, session, project)).json()["data"]
    second = (await run_in(other, other_session, other_project)).json()["data"]
    await book(harness, first["id"], 600)
    await book(harness, second["id"], 600)

    # A user with no ledger entry of their own is refused too, and so is a budget raise.
    fresh, fresh_session, (fresh_project,) = await user_with_projects(harness, "carol", 1)
    assert code(await run_in(fresh, fresh_session, fresh_project)) == (
        409,
        "PLATFORM_TOKEN_LIMIT",
    )
    assert code(await raise_budget(client, session, project, first)) == (
        409,
        "PLATFORM_TOKEN_LIMIT",
    )


async def test_a_run_that_crosses_the_platform_limit_ends_on_its_best_output(tmp_path) -> None:
    async with open_pipeline(tmp_path) as (harness, db, run, stage, fakes):
        await spend(db, stage, 2000, 1)
        await publish(db, run, stage)
        sent = sum(len(fake.requests) for fake in fakes.values())
        settings = (await load_platform_settings(db)).model_copy(
            update={"platform_monthly_token_limit": 1000}
        )
        await save_platform_settings(db, settings, None)

        next_stage = await accept_stage(
            db, harness.app.state, stage, selection={}, note=None, actor="user", user_id=None
        )

        assert (run.status, stage.status, next_stage.status) == (
            "stopped",
            "ACCEPTED",
            "STOPPED",
        )
        assert sum(len(fake.requests) for fake in fakes.values()) == sent
        events = await db.scalars(
            select(RunEvent).where(
                RunEvent.stage_run_id == next_stage.id, RunEvent.type == "stage.status_changed"
            )
        )
        reasons = [e.payload.get("reason") for e in events]
        assert "platform_token_limit" in reasons


async def test_an_unlisted_domain_gets_the_same_answer_no_account_and_no_code(
    harness: Harness,
) -> None:
    await harness.set_platform(allowed_signup_domains=["school.edu"])
    async with harness.client() as client:
        listed = await start(client, "student@school.edu")
        unlisted = await start(client, "someone@other.org")
        assert listed.json()["message"] == unlisted.json()["message"]
        assert set(listed.json()["data"]) == set(unlisted.json()["data"])
    async with harness.factory() as db:
        assert set(await db.scalars(select(User.email))) == {"student@school.edu"}
        assert await db.scalar(select(func.count()).select_from(EmailOtp)) == 1
    assert [m["to"] for m in harness.emails.sent] == ["student@school.edu"]


async def test_a_listed_domain_and_an_existing_user_still_sign_in(harness: Harness) -> None:
    async with harness.client() as client:
        await login(harness, client, uid="early", email="early@example.com")
    await harness.set_platform(allowed_signup_domains=["school.edu"])
    async with harness.client() as client:
        assert (await sign_in(harness, client, "student@school.edu")).status_code == 200
    async with harness.client() as client:
        assert (await sign_in(harness, client, "early@example.com")).status_code == 200
        assert (await post(client, "email/start", email="x@other.org")).status_code == 200


async def test_a_new_project_is_capped_by_default_and_a_saved_one_keeps_its_value(
    harness: Harness,
) -> None:
    client = harness.client()
    session = await login(harness, client, uid="alice", email="alice@example.com")
    fresh = await create_project(client, session, name="fresh")
    saved = await create_project(client, session, name="saved")
    uncapped = await client.patch(
        f"{PROJECTS}/{saved['id']}/settings/spending",
        json={"version": 0, "values": {"capped": False, "token_limit": 40_000_000}},
        headers=mutation_headers(session["csrf_token"]),
    )
    assert uncapped.status_code == 200, uncapped.text

    async def spending(project):
        response = await client.get(f"{PROJECTS}/{project['id']}/settings")
        return response.json()["data"]["sections"]["spending"]

    assert {k: (await spending(fresh))[k] for k in ("capped", "token_limit")} == {
        "capped": True,
        "token_limit": 120_000_000,
    }
    assert {k: (await spending(saved))[k] for k in ("capped", "token_limit")} == {
        "capped": False,
        "token_limit": 40_000_000,
    }
