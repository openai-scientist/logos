"""Every run can reach the end: one disruption at one stage, the recovery the design gives, and
the run ends with execution ACCEPTED and `completed`.

Light mode, the `dataset_first` pipeline (dataset, hypothesis, experiment_design, execution) on
fake engines; the execution fake publishes evidence records with a suggested next step.
Gate answers and stage accepts are normal flow. A recovery step by the researcher is counted in
`Ctx.actions`; a transient case that needs one fails. A case that cannot get the stage going again
is a dead end and fails on the assertion that the stage is running again.
"""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from types import SimpleNamespace
from uuid import UUID

import httpx
import pytest
from logos_contract import EVIDENCE_RECORDS, EXECUTION_RESULTS, PLATFORM_DATASET
from logos_contract.artifacts import EvidenceRecords, NextStep
from logos_contract.base import REVIEW_FINDINGS
from sqlalchemy import select

from management.core.engine_settings import EngineSettings
from management.research.engines.client import EngineClient
from management.research.engines.registry import EngineRegistry
from management.research.healing import MAX_HEALS
from management.research.models import EngineCommand, ResearchRun, RunEvent, StageRun
from management.research.orchestrator import ENGINE_UNREACHABLE_LIMIT
from management.research.pi.service import sweep
from tests.fakes.engines import seed_models
from tests.fakes.fake_engine import FakeEngine
from tests.helpers.datasets import upload_dataset
from tests.helpers.harness import open_harness
from tests.helpers.identity import ORIGIN, login, mutation_headers
from tests.helpers.monitoring import login_admin
from tests.helpers.projects import PROJECTS, create_project
from tests.helpers.research import RUN_BUDGET, make_scheduled_stages_due

PROFILE = "dataset.profile/v1"
HYPOTHESES = "hypothesis.hypotheses/v2"
PLAN = "experiment_design.exp_plan/v1"
KEYS = ("dataset", "hypothesis", "experiment_design", "execution")
ENGINES = {
    key: {"base_url": f"http://{key}.test", "service_key": "test-service-key"} for key in KEYS
}
PIPELINES = {
    "default": [
        {"stage_key": "hypothesis", "engine": "hypothesis"},
        {"stage_key": "experiment_design", "engine": "experiment_design"},
    ],
    "dataset_first": [
        {"stage_key": "dataset", "engine": "dataset"},
        {"stage_key": "hypothesis", "engine": "hypothesis"},
        {
            "stage_key": "experiment_design",
            "engine": "experiment_design",
            "loop_back_to": ["hypothesis"],
        },
        {
            "stage_key": "execution",
            "engine": "execution",
            "loop_back_to": ["hypothesis", "experiment_design"],
        },
    ],
}
TRANSIENT = "PROVIDER_UNAVAILABLE"


def records(suggestion="proceed", action="accept", target=None):
    step = NextStep(
        suggestion=suggestion,
        action=action,
        target_stage_key=target,
        rule="the rule that fired",
    )
    return (
        EVIDENCE_RECORDS,
        EvidenceRecords(engine_run_id="fake", next_step=step)
        .model_dump_json(by_alias=True)
        .encode(),
    )


def _fakes(harness):
    return {
        "dataset": FakeEngine(
            engine_key="dataset",
            stage_keys=["dataset"],
            output_schema=PROFILE,
            callback_transport=harness.transport,
        ),
        "hypothesis": FakeEngine(
            engine_key="hypothesis",
            output_schema=HYPOTHESES,
            input_schemas=[PROFILE, PLATFORM_DATASET],
            auto_revision=False,
            callback_transport=harness.transport,
        ),
        "experiment_design": FakeEngine(
            engine_key="experiment_design",
            stage_keys=["experiment_design"],
            output_schema=PLAN,
            input_schemas=[HYPOTHESES, PROFILE, REVIEW_FINDINGS, PLATFORM_DATASET],
            callback_transport=harness.transport,
        ),
        "execution": FakeEngine(
            engine_key="execution",
            stage_keys=["execution"],
            output_schema=EXECUTION_RESULTS,
            input_schemas=[PLAN, REVIEW_FINDINGS],
            callback_transport=harness.transport,
        ),
    }


@pytest.fixture
async def ctx(tmp_path):
    async with open_harness(tmp_path, engines=ENGINES, pipelines=PIPELINES) as harness:
        fakes = _fakes(harness)
        fakes["execution"].extra_artifacts = [records()]
        registry = EngineRegistry(
            {
                key: EngineClient(
                    key,
                    EngineSettings(**ENGINES[key]),
                    transport=httpx.ASGITransport(app=fake.app),
                )
                for key, fake in fakes.items()
            }
        )
        harness.app.state.engines = registry
        harness.engines = registry
        async with harness.client() as client:
            session = await login(harness, client, uid="owner", email="owner@example.com")
            project = await create_project(client, session)
            await seed_models(harness, session["user"]["id"])
            version = (await upload_dataset(client, session, project["id"])).json()["data"][
                "latest_version"
            ]
            yield SimpleNamespace(
                harness=harness,
                client=client,
                session=session,
                project=project,
                version=version,
                fakes=fakes,
                run=None,
                actions=0,
            )


# --- helpers ---------------------------------------------------------------------------------


def headers(ctx):
    return mutation_headers(ctx.session["csrf_token"])


def run_url(ctx, tail=""):
    return f"{PROJECTS}/{ctx.project['id']}/runs/{ctx.run['id']}{tail}"


async def start_run(ctx):
    response = await ctx.client.post(
        f"{PROJECTS}/{ctx.project['id']}/runs",
        json={
            "domains": ["education"],
            "dataset_version_id": ctx.version["id"],
            "intent": {"kind": "explore_dataset", "text": "Find the questions the data can answer"},
        },
        headers=headers(ctx),
    )
    assert response.status_code == 201, response.text
    ctx.run = response.json()["data"]


async def run_data(ctx):
    return (await ctx.client.get(run_url(ctx))).json()["data"]


async def rows(ctx, key=None):
    async with ctx.harness.factory() as db:
        query = select(StageRun).where(StageRun.research_run_id == UUID(ctx.run["id"]))
        if key:
            query = query.where(StageRun.stage_key == key)
        return list(await db.scalars(query.order_by(StageRun.created_at)))


async def newest(ctx, key):
    return (await rows(ctx, key))[-1]


async def events(ctx, event_type):
    async with ctx.harness.factory() as db:
        return list(
            await db.scalars(
                select(RunEvent)
                .where(RunEvent.run_id == UUID(ctx.run["id"]), RunEvent.type == event_type)
                .order_by(RunEvent.seq)
            )
        )


async def act(ctx, method, tail, **body):
    """A recovery step by the researcher: counted, and it must succeed."""
    ctx.actions += 1
    response = await ctx.client.request(method, run_url(ctx, tail), json=body, headers=headers(ctx))
    assert response.status_code == 200, f"{tail}: {response.status_code} {response.text}"
    return response


async def heal(ctx):
    """The sweep at its time: once now, once after every scheduled wait has passed."""
    state = ctx.harness.app.state
    await sweep(state)
    await make_scheduled_stages_due(ctx.harness, ctx.run["id"])
    await sweep(state)


async def assert_running_again(ctx, key):
    row = await newest(ctx, key)
    assert row.status == "RUNNING" and row.engine_run_id, (
        f"dead end: the {key} stage is {row.status} (failure {row.failure}) and nothing "
        "in the system or for the researcher starts it again"
    )
    return row


async def fail(ctx, key, code="PROVIDER_UNAVAILABLE"):
    row = await newest(ctx, key)
    await ctx.fakes[key].fail(row.engine_run_id, code, "It broke")


async def finish(ctx, key):
    """Normal flow: answer the review gate if the stage waits on it, then accept the stage."""
    row = await newest(ctx, key)
    stage_url = run_url(ctx, f"/stages/{row.id}")
    if row.status == "RUNNING":
        await ctx.fakes[key].open_review_gate(row.engine_run_id)
        gate = (await run_data(ctx))["current_stage"]["open_gate"]["gate_id"]
        approved = await ctx.client.post(
            f"{stage_url}/gates/{gate}", json={"action": "approve"}, headers=headers(ctx)
        )
        assert approved.status_code == 200, approved.text
    body = {"selection": {"hypothesis_ids": ["H1"]}} if key == "hypothesis" else {}
    accepted = await ctx.client.post(f"{stage_url}/accept", json=body, headers=headers(ctx))
    assert accepted.status_code == 200, accepted.text


async def reopen(fake, engine_run_id):
    """The outbox of the fake delivers again (its gap handling catches the Platform up)."""
    fake._closed.discard(engine_run_id)  # noqa: SLF001 - the fake keeps this state private


# --- disruptions with their recovery ---------------------------------------------------------
# Each takes the running stage `key`, disturbs it, applies the recovery, and returns once the
# stage can go on (RUNNING with an engine run, or COMPLETED when the work was already published).


async def provider(ctx, key):
    await fail(ctx, key)
    await heal(ctx)
    await assert_running_again(ctx, key)


async def engine_error(ctx, key):
    await fail(ctx, key, "ENGINE_ERROR")
    await heal(ctx)
    await assert_running_again(ctx, key)


async def lost(ctx, key):
    row = await newest(ctx, key)
    ctx.fakes[key].forget(row.engine_run_id)
    await heal(ctx)
    await assert_running_again(ctx, key)


async def events_lost_failed(ctx, key):
    row = await newest(ctx, key)
    fake = ctx.fakes[key]
    fake._closed.add(row.engine_run_id)  # noqa: SLF001 - no callback reaches the Platform
    await fake.fail(row.engine_run_id, TRANSIENT, "It broke")
    assert (await newest(ctx, key)).status == "RUNNING"
    await heal(ctx)
    await assert_running_again(ctx, key)


async def events_lost_published(ctx, key):
    row = await newest(ctx, key)
    fake = ctx.fakes[key]
    fake._closed.add(row.engine_run_id)  # noqa: SLF001
    await fake.publish(row.engine_run_id)
    await heal(ctx)
    after = await newest(ctx, key)
    assert after.status == "COMPLETED", f"dead end: the published {key} stage is {after.status}"


async def unreachable_arm(ctx, key):
    await ctx.harness.engines.get(key).capabilities()  # warm the cache
    ctx.fakes[key].set_unreachable(True)


async def unreachable(ctx, key):
    row = await newest(ctx, key)
    assert row.status == "PENDING" and row.create_unconfirmed_since is not None

    async def past_the_limit():
        async with ctx.harness.factory() as db:
            waiting = await db.get(StageRun, row.id)
            waiting.create_unconfirmed_since = datetime.now(UTC) - ENGINE_UNREACHABLE_LIMIT * 2
            await db.commit()
        await sweep(ctx.harness.app.state)

    async with ctx.harness.client() as admin_client:  # the operator sees the waiting create
        admin = await login_admin(ctx.harness, admin_client)
        commands = "/api/v1/admin/engine-commands"
        answer = await admin_client.get(commands)
        assert answer.status_code == 200, answer.text
        waiting_create = [c for c in answer.json()["data"] if c["stage_run_id"] == str(row.id)]
        assert [(c["kind"], c["stage_key"]) for c in waiting_create] == [("create", key)]
        assert waiting_create[0]["create_unconfirmed_since"] is not None
        command = f"{commands}/{waiting_create[0]['id']}"
        headers = mutation_headers(admin["csrf_token"])

        # Past the retry limit nothing is guessed: the stage waits for an operator, not failed.
        await past_the_limit()
        held = await newest(ctx, key)
        assert (held.status, held.intervention_since is not None) == ("PENDING", True)
        assert (await run_data(ctx))["recovery"]["state"] == "needs_intervention"

        async def act(tail, **body):
            return await admin_client.post(f"{command}/{tail}", json=body, headers=headers)

        forged = await admin_client.post(f"{command}/retry", headers={"Origin": ORIGIN})
        assert (forged.status_code, forged.json()["error"]["code"]) == (403, "CSRF_INVALID")
        bare = await act("conclude", evidence="", reason="lost")
        assert (bare.status_code, bare.json()["error"]["code"]) == (409, "INVALID_STATE")
        assert (await newest(ctx, key)).status == "PENDING"
        retried = await act("retry")
        assert retried.status_code == 200, retried.text
        assert retried.json()["data"]["intervention_since"] is None
        await sweep(ctx.harness.app.state)
        async with ctx.harness.factory() as db:  # every resend kept the one command id
            creates = (
                await db.scalars(
                    select(EngineCommand.id).where(
                        EngineCommand.stage_run_id == row.id, EngineCommand.kind == "create"
                    )
                )
            ).all()
        assert creates == [waiting_create[0]["id"]]

        await past_the_limit()
        concluded = await act(
            "conclude",
            evidence="The engine's run list has no run for this stage id.",
            reason="engine restarted without its state",
        )
        assert concluded.status_code == 200, concluded.text
        assert concluded.json()["data"]["outcome_code"] == "concluded_not_received"
        assert concluded.json()["data"]["intervention_since"] is None
    failed = [r for r in await rows(ctx, key) if r.status == "FAILED"]
    status = (await run_data(ctx))["status"]
    assert failed and failed[0].failure["code"] == "ENGINE_UNREACHABLE", status
    ctx.fakes[key].set_unreachable(False)
    await heal(ctx)
    await assert_running_again(ctx, key)


async def interrupted(ctx, key):
    row = await newest(ctx, key)
    fake = ctx.fakes[key]
    fake._closed.add(row.engine_run_id)  # noqa: SLF001 - the paused event is lost
    await fake.interrupt(row.engine_run_id)
    await sweep(ctx.harness.app.state)
    assert fake.resumes, f"dead end: nothing resumed the interrupted {key} run"
    # The model gateway refuses a paused run, so the status flips before the engine goes on.
    assert (await run_data(ctx))["status"] == "running"
    await reopen(fake, row.engine_run_id)
    after = await assert_running_again(ctx, key)
    assert after.id == row.id


async def repeated(ctx, key):
    for _ in range(MAX_HEALS):
        await fail(ctx, key)
        await heal(ctx)
        await assert_running_again(ctx, key)


async def exhausted(ctx, key):
    await repeated(ctx, key)
    await fail(ctx, key)
    await heal(ctx)
    assert len(await events(ctx, "stage.heal_exhausted")) == 1
    failed = await newest(ctx, key)
    assert failed.status == "FAILED" and (await run_data(ctx))["status"] == "failed"
    await act(ctx, "POST", f"/stages/{failed.id}/rerun")
    await assert_running_again(ctx, key)


async def defect(ctx, key):
    await fail(ctx, key, "STEP_OUTPUT_INVALID")
    await heal(ctx)
    failed = await newest(ctx, key)
    assert failed.status == "FAILED"
    await act(ctx, "POST", f"/stages/{failed.id}/rerun")
    await assert_running_again(ctx, key)


async def stop(ctx, key):
    await ctx.client.post(run_url(ctx, "/stop"), json={}, headers=headers(ctx))
    stopped = await newest(ctx, key)
    assert stopped.status == "STOPPED"
    await act(ctx, "POST", f"/stages/{stopped.id}/rerun")
    await assert_running_again(ctx, key)


async def abandon(ctx, key):
    response = await ctx.client.post(run_url(ctx, "/abandon"), headers=headers(ctx))
    assert response.status_code == 200, response.text
    failed = await newest(ctx, key)
    assert failed.status == "FAILED"
    await act(ctx, "POST", f"/stages/{failed.id}/rerun")
    await assert_running_again(ctx, key)


async def budget(ctx, key):
    row = await newest(ctx, key)
    await ctx.fakes[key].report_usage(row.engine_run_id, tokens=RUN_BUDGET)
    assert (await run_data(ctx))["status"] == "budget_exceeded"
    await act(ctx, "POST", "/budget", token_budget=2 * RUN_BUDGET)
    after = await assert_running_again(ctx, key)
    assert after.id == row.id


@dataclass(frozen=True)
class Case:
    name: str
    recover: Callable[..., Awaitable[None]]
    actions: int
    heals: int = 0
    arm: Callable[..., Awaitable[None]] | None = None  # runs while the stage is not started yet


CASES = [
    Case("provider", provider, 0, 1),
    Case("engine_error", engine_error, 0, 1),
    Case("lost", lost, 0, 1),
    Case("events_lost_failed", events_lost_failed, 0, 1),
    Case("events_lost_published", events_lost_published, 0),
    Case("unreachable", unreachable, 0, 1, arm=unreachable_arm),
    Case("interrupted", interrupted, 0),
    Case("repeated", repeated, 0, MAX_HEALS),
    Case("exhausted", exhausted, 1, MAX_HEALS),
    Case("defect", defect, 1),
    Case("stop", stop, 1),
    Case("abandon", abandon, 1),
    Case("budget", budget, 1),
]


# --- the end ---------------------------------------------------------------------------------


async def assert_the_end(ctx, *, actions, heals):
    data = await run_data(ctx)
    assert data["status"] == "completed", data["status"]
    assert data["recovery"]["state"] == "none"
    assert (await newest(ctx, "execution")).status == "ACCEPTED"
    leftover = [r.stage_key for r in await rows(ctx) if r.status in {"PENDING", "RUNNING"}]
    assert leftover == []
    async with ctx.harness.factory() as db:
        project_runs = list(
            await db.scalars(
                select(ResearchRun).where(ResearchRun.project_id == UUID(ctx.project["id"]))
            )
        )
    assert [r.status for r in project_runs] == ["completed"]
    attempts = [e.payload["attempt"] for e in await events(ctx, "stage.healing")]
    assert attempts == list(range(1, heals + 1))
    assert ctx.actions == actions, f"{ctx.actions} researcher actions, expected {actions}"


# Each case is run at every stage. The quick lanes run one stage per case, rotating, so across
# the cases they see disruptions armed before the run starts (first stage) and later ones; each
# case at every stage runs in the feature and critical tiers, where the others are `slow`.
DISRUPTIONS = [
    pytest.param(
        case,
        key,
        id=f"{case.name}-{key}",
        marks=() if key == KEYS[index % len(KEYS)] else pytest.mark.slow,
    )
    for index, case in enumerate(CASES)
    for key in KEYS
]


@pytest.mark.parametrize(("case", "key"), DISRUPTIONS)
async def test_disruption_then_recovery_reaches_the_end(ctx, case, key):
    first = key == KEYS[0]
    if case.arm and first:
        await case.arm(ctx, key)
    await start_run(ctx)
    if case.arm and not first:
        await case.arm(ctx, key)
    for earlier in KEYS[: KEYS.index(key)]:
        await finish(ctx, earlier)

    await case.recover(ctx, key)
    for later in KEYS[KEYS.index(key) :]:
        await finish(ctx, later)

    await assert_the_end(ctx, actions=case.actions, heals=case.heals)


async def test_a_pivot_goes_round_again_and_then_reaches_the_end(ctx):
    ctx.fakes["execution"].extra_artifacts = [records("pivot", "send_back", "hypothesis")]
    await start_run(ctx)
    for each in KEYS[:-1]:
        await finish(ctx, each)
    row = await newest(ctx, "execution")
    await ctx.fakes["execution"].open_review_gate(row.engine_run_id)
    gate = (await run_data(ctx))["current_stage"]["open_gate"]["gate_id"]
    approved = await ctx.client.post(
        run_url(ctx, f"/stages/{row.id}/gates/{gate}"),
        json={"action": "approve"},
        headers=headers(ctx),
    )
    assert approved.status_code == 200, approved.text

    ctx.fakes["execution"].extra_artifacts = [records()]
    await act(
        ctx,
        "POST",
        f"/stages/{row.id}/send-back",
        target_stage_key="hypothesis",
        note="the primary hypothesis is not supported",
    )
    assert (await newest(ctx, "hypothesis")).status == "RUNNING"
    for later in KEYS[1:]:
        await finish(ctx, later)

    await assert_the_end(ctx, actions=1, heals=0)
    async with ctx.harness.factory() as db:
        assert (await db.get(ResearchRun, UUID(ctx.run["id"]))).round == 2
    assert [r.round for r in ctx.fakes["execution"].requests] == [1, 2]
