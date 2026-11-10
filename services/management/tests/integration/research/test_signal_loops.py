"""The Platform reads the open signals of a finished stage and routes them by `signal_routes`.

Pipeline: dataset, hypothesis, on fake engines. The fake dataset engine lists its signals in the
metadata of its primary artifact. An automatic run loops by itself; in light mode the researcher
decides, and the accept closes the signals.
"""

from types import SimpleNamespace
from uuid import UUID

import httpx
import pytest
from logos_contract import EXECUTION_RESULTS, PLATFORM_DATASET
from logos_contract.artifacts import Signal, SignalKind, SignalRefs, SignalSeverity
from logos_contract.artifacts.signals import InfoTier
from sqlalchemy import select

from management.core.engine_settings import EngineSettings
from management.research.engines.client import EngineClient
from management.research.engines.registry import EngineRegistry
from management.research.models import RunEvent, StageRun
from management.research.orchestrator import start_scheduled_stages
from management.research.platform_settings import PlatformSettings
from management.research.signal_loops import EVENT_CLOSED, EVENT_LOOP
from tests.fakes.engines import seed_models
from tests.fakes.fake_engine import FakeEngine
from tests.helpers.datasets import upload_dataset
from tests.helpers.harness import open_harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS, create_project
from tests.helpers.research import make_scheduled_stages_due

PROFILE = "dataset.profile/v1"
HYPOTHESES = "hypothesis.hypotheses/v2"
ENGINES = {
    key: {"base_url": f"http://{key}.test", "service_key": "test-service-key"}
    for key in ("dataset", "hypothesis", "execution")
}


def pipelines(second: str) -> dict:
    stages = [
        {"stage_key": "dataset", "engine": "dataset"},
        {"stage_key": second, "engine": second},
    ]
    return {"default": stages, "dataset_first": stages}


def fitness(
    detail="the outcome is written after the exposure", kind=SignalKind.dataset_fitness
) -> dict:
    signal = Signal(
        kind=kind,
        layer="L2",
        severity=SignalSeverity.major,
        stage="dataset",
        refs=SignalRefs(columns=["JobSat"]),
        info_tier=InfoTier.i0,
        detail=detail,
    )
    return signal.model_dump(mode="json")


def routes(**changes) -> dict:
    """The default routing table as the settings store it, with `changes` on dataset_fitness."""
    table = PlatformSettings().model_dump(mode="json")["signal_routes"]
    table["dataset_fitness"] |= changes
    return table


async def open_ctx(tmp_path, second, **platform):
    harness_cm = open_harness(
        tmp_path,
        engines={key: ENGINES[key] for key in ("dataset", second)},
        pipelines=pipelines(second),
        **platform,
    )
    harness = await harness_cm.__aenter__()
    fakes = {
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
        "execution": FakeEngine(
            engine_key="execution",
            stage_keys=["execution"],
            output_schema=EXECUTION_RESULTS,
            input_schemas=[PROFILE, PLATFORM_DATASET],
            callback_transport=harness.transport,
        ),
    }
    fakes = {key: fake for key, fake in fakes.items() if key in ("dataset", second)}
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
    return harness_cm, harness, fakes


@pytest.fixture
async def make_ctx(tmp_path):
    """Open a started run: `await make_ctx(mode, **platform_settings)`. Closed after the test."""
    opened = []

    async def build(mode="auto", second="hypothesis", **platform):
        cm, harness, fakes = await open_ctx(tmp_path, second, **platform)
        client_cm = harness.client()
        client = await client_cm.__aenter__()
        opened.append((cm, client_cm))
        session = await login(harness, client, uid="owner", email="owner@example.com")
        project = await create_project(client, session)
        await seed_models(harness, session["user"]["id"])
        version = (await upload_dataset(client, session, project["id"])).json()["data"][
            "latest_version"
        ]
        response = await client.post(
            f"{PROJECTS}/{project['id']}/runs",
            json={
                "domains": ["education"],
                "dataset_version_id": version["id"],
                "intent": {"kind": "explore_dataset", "text": "Find the questions to ask"},
                "interaction_mode": mode,
            },
            headers=mutation_headers(session["csrf_token"]),
        )
        assert response.status_code == 201, response.text
        fakes["dataset"].primary_metadata = {"signals": [fitness()]}
        return SimpleNamespace(
            harness=harness,
            client=client,
            session=session,
            project=project,
            run=response.json()["data"],
            fakes=fakes,
        )

    yield build
    for cm, client_cm in reversed(opened):
        await client_cm.__aexit__(None, None, None)
        await cm.__aexit__(None, None, None)


async def rows(ctx):
    async with ctx.harness.factory() as db:
        return list(
            await db.scalars(
                select(StageRun)
                .where(StageRun.research_run_id == UUID(ctx.run["id"]))
                .order_by(StageRun.created_at)
            )
        )


async def events(ctx, event_type):
    async with ctx.harness.factory() as db:
        return list(
            await db.scalars(
                select(RunEvent)
                .where(RunEvent.run_id == UUID(ctx.run["id"]), RunEvent.type == event_type)
                .order_by(RunEvent.seq)
            )
        )


async def finish_round(ctx, *, signals=None, tokens=None):
    """The newest dataset stage ends; an automatic run publishes at once."""
    row = (await rows(ctx))[-1]
    assert row.status == "RUNNING", row.status
    if signals is not None:
        ctx.fakes["dataset"].primary_metadata = {"signals": signals}
    if tokens:
        await ctx.fakes["dataset"].report_usage(row.engine_run_id, tokens=tokens)
    await ctx.fakes["dataset"].open_review_gate(row.engine_run_id)


async def start_next_round(ctx):
    await make_scheduled_stages_due(ctx.harness, ctx.run["id"])
    await start_scheduled_stages(ctx.harness.app.state)


async def statuses(ctx):
    return [(r.iteration, r.status) for r in await rows(ctx)]


async def test_a_fitness_signal_sends_the_run_back_to_the_dataset_stage(make_ctx):
    ctx = await make_ctx()
    await finish_round(ctx)

    assert await statuses(ctx) == [(1, "SUPERSEDED"), (2, "PENDING")]
    loops = await events(ctx, EVENT_LOOP)
    assert [e.payload["action"] for e in loops] == ["send_back"]
    assert loops[0].payload["kind"] == "dataset_fitness"
    run = (await ctx.client.get(f"{PROJECTS}/{ctx.project['id']}/runs/{ctx.run['id']}")).json()
    assert run["data"]["status"] == "running"
    await start_next_round(ctx)
    again = (await rows(ctx))[-1]
    assert (again.stage_key, again.status) == ("dataset", "RUNNING")
    assert "dataset_fitness" in again.config_snapshot["inputs"]["feedback"][0]["note"]


async def test_a_signal_that_does_not_change_ends_the_loop_with_a_gap(make_ctx):
    ctx = await make_ctx()
    await finish_round(ctx)
    await start_next_round(ctx)
    await finish_round(ctx)
    await start_next_round(ctx)
    await finish_round(ctx)  # the third round leaves the signal as it was twice in a row

    assert await statuses(ctx) == [(1, "SUPERSEDED"), (2, "SUPERSEDED"), (3, "COMPLETED")]
    loops = await events(ctx, EVENT_LOOP)
    assert [e.payload["action"] for e in loops] == ["send_back", "send_back", "end"]
    assert "did not change for 2 rounds" in loops[-1].payload["gap"]
    (closed,) = await events(ctx, EVENT_CLOSED)
    assert closed.payload["status"] == "assumed" and closed.payload["gap"]


async def test_a_changing_signal_keeps_the_loop_going_until_the_round_cap(make_ctx):
    ctx = await make_ctx(max_iterations=6, signal_routes=routes(max_rounds=2))
    await finish_round(ctx)
    await start_next_round(ctx)
    await finish_round(ctx, signals=[fitness("a second column is written after the exposure")])
    await start_next_round(ctx)
    await finish_round(ctx, signals=[fitness("a third column is written after the exposure")])

    loops = await events(ctx, EVENT_LOOP)
    assert [e.payload["action"] for e in loops] == ["send_back", "send_back", "end"]
    assert "limit of 2 rounds" in loops[-1].payload["gap"]
    assert (await statuses(ctx))[-1] == (3, "COMPLETED")


async def test_a_fixed_signal_closes_as_handled_by_the_loop(make_ctx):
    ctx = await make_ctx()
    await finish_round(ctx)
    await start_next_round(ctx)
    await finish_round(ctx, signals=[])

    assert (await statuses(ctx))[-1] == (2, "COMPLETED")
    (closed,) = await events(ctx, EVENT_CLOSED)
    assert closed.payload["status"] == "handled"
    assert closed.payload["handled_by"] == {"loop": "dataset_fitness", "round": 1}
    assert [e.payload["action"] for e in await events(ctx, EVENT_LOOP)] == ["send_back"]


@pytest.mark.parametrize(("cap", "goes_on"), [(1_000, False), (50_000_000, True)])
async def test_the_token_cap_ends_the_loop_with_a_gap(make_ctx, cap, goes_on):
    ctx = await make_ctx(max_iterations=6, signal_routes=routes(token_cap=cap))
    await finish_round(ctx)
    await start_next_round(ctx)
    changed = [fitness("a second column is written after the exposure")]
    await finish_round(ctx, signals=changed, tokens=5_000)

    loops = await events(ctx, EVENT_LOOP)
    if goes_on:
        assert [e.payload["action"] for e in loops] == ["send_back", "send_back"]
        assert (await statuses(ctx))[-1] == (3, "PENDING")
    else:
        assert [e.payload["action"] for e in loops] == ["send_back", "end"]
        assert "used 5000 tokens" in loops[-1].payload["gap"]
        assert (await statuses(ctx))[-1] == (2, "COMPLETED")
        (closed,) = await events(ctx, EVENT_CLOSED)
        assert closed.payload["status"] == "assumed"


async def accept_in_light_mode(ctx, **body):
    row = (await rows(ctx))[-1]
    await ctx.fakes["dataset"].open_review_gate(row.engine_run_id)
    data = (await ctx.client.get(f"{PROJECTS}/{ctx.project['id']}/runs/{ctx.run['id']}")).json()
    gate = data["data"]["current_stage"]["open_gate"]["gate_id"]
    url = f"{PROJECTS}/{ctx.project['id']}/runs/{ctx.run['id']}/stages/{row.id}"
    headers = mutation_headers(ctx.session["csrf_token"])
    approved = await ctx.client.post(
        f"{url}/gates/{gate}", json={"action": "approve"}, headers=headers
    )
    assert approved.status_code == 200, approved.text
    assert await statuses(ctx) == [(1, "COMPLETED")]  # light mode: the researcher decides
    accepted = await ctx.client.post(f"{url}/accept", json=body, headers=headers)
    assert accepted.status_code == 200, accepted.text


async def test_a_researcher_reason_closes_the_signal_as_accepted(make_ctx):
    ctx = await make_ctx("light")
    await accept_in_light_mode(ctx, reason="The outcome is a post-survey score on purpose.")

    (closed,) = await events(ctx, EVENT_CLOSED)
    assert closed.payload["status"] == "accepted"
    assert closed.payload["reason"] == "The outcome is a post-survey score on purpose."
    assert await events(ctx, EVENT_LOOP) == []


async def test_an_accept_without_a_reason_closes_the_signal_as_assumed(make_ctx):
    ctx = await make_ctx("light")
    await accept_in_light_mode(ctx)

    (closed,) = await events(ctx, EVENT_CLOSED)
    assert closed.payload["status"] == "assumed" and "without a reason" in closed.payload["gap"]


async def test_a_reason_for_a_blind_end_reaches_the_execution_params(make_ctx):
    ctx = await make_ctx("light", second="execution")
    ctx.fakes["dataset"].primary_metadata = {
        "signals": [fitness("the plan cannot run", SignalKind.beyond_registered_branch)]
    }
    reason = "The outcome is rare by design."
    await accept_in_light_mode(ctx, reason=reason)

    started = (await rows(ctx))[-1]
    assert started.stage_key == "execution"
    (request,) = ctx.fakes["execution"].requests
    assert request.inputs.params["blind_end_accepted"] == reason
