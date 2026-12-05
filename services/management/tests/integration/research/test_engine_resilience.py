import json
from datetime import UTC, datetime, timedelta
from uuid import UUID

import pytest
from logos_contract import Phase, TokenUsage
from sqlalchemy import select, update

from management.research.engines.client import EngineUnavailable
from management.research.models import (
    BudgetAccount,
    CostEntry,
    ModelLease,
    ResearchRun,
    RunEvent,
    StageRun,
)
from management.research.orchestrator import restart_unreached_stages
from tests.fakes.engines import engine_overrides, install_fake_engines, seed_models
from tests.helpers.harness import open_harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS, create_project
from tests.helpers.research import (
    MAX_BUDGET,
    RUN_BUDGET,
    open_pipeline_api,
)

#: Budgets a researcher raises a run to: both above a new run's own.
RAISED = RUN_BUDGET + 4_000_000
TOP_UP = RUN_BUDGET + 2_000_000


@pytest.fixture
async def api(tmp_path):
    async with open_pipeline_api(tmp_path) as state:
        yield state


def run_url(project, run, tail=""):
    return f"{PROJECTS}/{project['id']}/runs/{run['id']}{tail}"


async def stage_row(harness, run):
    async with harness.factory() as db:
        return await db.scalar(select(StageRun).where(StageRun.research_run_id == UUID(run["id"])))


async def run_row(harness, run):
    async with harness.factory() as db:
        return await db.get(ResearchRun, UUID(run["id"]))


async def test_tokens_over_budget_pauses_engine_and_a_top_up_continues(api):
    harness, client, session, project, run, fakes = api
    headers = mutation_headers(session["csrf_token"])
    stage = await stage_row(harness, run)
    await fakes["hypothesis"].report_usage(stage.engine_run_id, tokens=RUN_BUDGET)

    assert fakes["hypothesis"].pauses == [stage.engine_run_id]
    assert (await run_row(harness, run)).status == "budget_exceeded"
    assert fakes["hypothesis"].states[stage.engine_run_id].phase == "paused"

    for bad in (RUN_BUDGET, RUN_BUDGET - 1_000_000, MAX_BUDGET + 1):
        rejected = await client.post(
            run_url(project, run, "/budget"), json={"token_budget": bad}, headers=headers
        )
        assert rejected.status_code == 422
        assert rejected.json()["error"]["code"] == "BUDGET_OUT_OF_RANGE"

    raised = await client.post(
        run_url(project, run, "/budget"), json={"token_budget": RAISED}, headers=headers
    )
    assert raised.status_code == 200, raised.text
    assert raised.json()["data"]["status"] == "running"
    assert raised.json()["data"]["token_budget"] == RAISED
    (resume,) = fakes["hypothesis"].resumes
    # The resume carries a fresh model lease for the gateway, never the provider key.
    assert resume.models.stage.api_key.get_secret_value() != "model-test-secret"
    assert resume.models.stage.base_url.endswith("/model-gateway/stage")
    assert fakes["hypothesis"].states[stage.engine_run_id].phase == "drafting"
    async with harness.factory() as db:
        assert (await db.get(ResearchRun, UUID(run["id"]))).token_budget == RAISED
        event = await db.scalar(select(RunEvent).where(RunEvent.type == "budget.updated"))
        assert event.payload == {"token_budget": RAISED, "previous_token_budget": RUN_BUDGET}


async def test_raise_budget_resumes_a_budget_paused_stage(api):
    harness, client, session, project, run, fakes = api
    headers = mutation_headers(session["csrf_token"])
    stage = await stage_row(harness, run)
    # The last call went past the budget: the run used more than it had.
    await fakes["hypothesis"].report_usage(stage.engine_run_id, tokens=RUN_BUDGET + 10)
    row = await run_row(harness, run)
    assert row.status == "budget_exceeded" and row.tokens_used == RUN_BUDGET + 10

    # Five tokens above the budget but below what the run already used.
    low = await client.post(
        run_url(project, run, "/budget"), json={"token_budget": RUN_BUDGET + 5}, headers=headers
    )
    assert low.status_code == 422

    raised = await client.post(
        run_url(project, run, "/budget"), json={"token_budget": TOP_UP}, headers=headers
    )
    assert raised.status_code == 200, raised.text
    (resume,) = fakes["hypothesis"].resumes
    assert resume.token_budget == TOP_UP - (RUN_BUDGET + 10)  # the tokens the run has left now
    assert (await run_row(harness, run)).status == "running"


async def test_budget_needs_csrf_and_project_scope(api):
    _, client, _, project, run, _ = api
    response = await client.post(run_url(project, run, "/budget"), json={"token_budget": RAISED})
    assert response.status_code in {401, 403}


async def test_sync_asks_the_engine_without_popper(api):
    _, client, session, project, run, fakes = api
    fakes["hypothesis"].set_unreachable(True)
    down = await client.post(
        run_url(project, run, "/sync"), headers=mutation_headers(session["csrf_token"])
    )
    assert down.status_code == 503 and down.json()["error"]["code"] == "ENGINE_UNAVAILABLE"
    fakes["hypothesis"].set_unreachable(False)
    ok = await client.post(
        run_url(project, run, "/sync"), headers=mutation_headers(session["csrf_token"])
    )
    assert ok.status_code == 200 and ok.json()["data"]["status"] == "running"


async def test_a_create_whose_reply_was_lost_is_sent_again_with_the_same_id(tmp_path, monkeypatch):
    async with open_harness(tmp_path, **engine_overrides()) as harness:
        fakes = install_fake_engines(harness)
        engine = harness.app.state.engines.get("hypothesis")
        original = engine.create_run
        sent = []

        async def reply_lost_once(req):
            sent.append(req.stage_run_id)
            response = await original(req)
            if len(sent) == 1:
                raise EngineUnavailable("the engine created the run; its reply was lost")
            return response

        monkeypatch.setattr(engine, "create_run", reply_lost_once)
        async with harness.client() as client:
            session = await login(harness, client, uid="owner", email="owner@example.com")
            project = await create_project(client, session)
            await seed_models(harness, session["user"]["id"])
            started = await client.post(
                f"{PROJECTS}/{project['id']}/runs",
                json={
                    "problem": "Compare two retrieval methods",
                    "intent": {"kind": "compare", "text": "Choose a retrieval method to use"},
                    "domains": ["ml"],
                    "interaction_mode": "light",
                },
                headers=mutation_headers(session["csrf_token"]),
            )
            assert started.status_code == 201, started.text
            run = started.json()["data"]
            # Never shown as started or failed while the outcome is unknown.
            shown = (await client.get(run_url(project, run))).json()["data"]
            assert shown["recovery"]["state"] == "healing"

            await restart_unreached_stages(harness.app.state)
            assert len(sent) == 1  # the next try waits its turn
            async with harness.factory() as db:
                await db.execute(
                    update(StageRun).values(
                        create_unconfirmed_since=datetime.now(UTC) - timedelta(minutes=3)
                    )
                )
                await db.commit()
            await restart_unreached_stages(harness.app.state)

        row = await stage_row(harness, run)
        assert sent == [str(row.id), str(row.id)]
        assert row.status == "RUNNING" and row.create_unconfirmed_since is None
        assert list(fakes["hypothesis"].states) == [row.engine_run_id]


async def test_a_resume_after_the_engine_run_ended_settles_the_stage_instead_of_a_502(api):
    harness, client, session, project, run, fakes = api
    headers = mutation_headers(session["csrf_token"])
    stage = await stage_row(harness, run)
    paused = await client.post(run_url(project, run, "/pause"), headers=headers)
    assert paused.status_code == 200, paused.text
    # The engine run ended meanwhile and its last events never arrived; the real engine then
    # answers a resume with 409 RUN_CLOSED.
    fakes["hypothesis"].states[stage.engine_run_id].phase = Phase.cancelled

    resumed = await client.post(run_url(project, run, "/resume"), headers=headers)
    assert resumed.status_code == 200, resumed.text
    assert (await stage_row(harness, run)).status == "FAILED"
    assert (await run_row(harness, run)).status != "paused"


async def test_an_automatic_resume_the_platform_refuses_tells_the_researcher_why(api):
    harness, client, session, project, run, fakes = api
    stage = await stage_row(harness, run)
    async with harness.factory() as db:
        # The budget was raised while the engine ran, and the project's credits froze meanwhile.
        row = await db.get(ResearchRun, UUID(run["id"]))
        row.token_budget = RAISED
        db.add(BudgetAccount(project_id=UUID(project["id"]), state="frozen"))
        await db.commit()
    await fakes["hypothesis"].pause_for_budget(stage.engine_run_id)

    assert fakes["hypothesis"].resumes == []
    async with harness.factory() as db:
        told = await db.scalar(
            select(RunEvent).where(
                RunEvent.run_id == UUID(run["id"]), RunEvent.type == "attention.required"
            )
        )
    assert told is not None
    assert (told.payload["kind"], told.payload["reason"]) == ("resume_refused", "ACCOUNT_FROZEN")


async def test_archiving_a_project_with_a_run_in_progress_needs_a_choice_and_stop_stops_it(api):
    from management.research.withdrawals import apply_withdrawals

    harness, client, session, project, run, fakes = api
    archive = f"{PROJECTS}/{project['id']}/archive"
    headers = mutation_headers(session["csrf_token"])

    refused = await client.post(archive, headers=headers)
    assert refused.status_code == 422, refused.text
    assert refused.json()["error"]["reason"] == "M02.INFLIGHT_POLICY_REQUIRED"

    archived = await client.post(archive, json={"inflight": "stop"}, headers=headers)
    assert archived.status_code == 200, archived.text
    await apply_withdrawals(harness.app.state)

    async with harness.factory() as db:
        row = await db.get(ResearchRun, UUID(run["id"]))
        assert row.status == "stopped"
    (engine_run,) = fakes["hypothesis"].states.values()
    assert engine_run.phase == Phase.cancelled


async def test_an_engine_calls_models_through_the_gateway_with_a_lease_never_the_key(
    api, monkeypatch
):
    import httpx

    from management.research.models import ModelProfile
    from management.research.router import model_gateway as gateway_router

    harness, client, session, project, run, fakes = api
    headers = mutation_headers(session["csrf_token"])
    (request,) = fakes["hypothesis"].requests
    stage_model = request.models.stage
    lease = stage_model.api_key.get_secret_value()
    assert lease != "model-test-secret"
    assert stage_model.base_url.endswith("/model-gateway/stage")
    assert stage_model.model == "stage"

    seen: list[httpx.Request] = []
    observations = []
    monkeypatch.setattr(
        gateway_router, "emit", lambda kind, **fields: observations.append((kind, fields))
    )

    def provider(sent: httpx.Request) -> httpx.Response:
        seen.append(sent)
        usage = {"prompt_tokens": 7, "completion_tokens": 3}
        return httpx.Response(200, json={"choices": [], "usage": usage})

    harness.app.state.model_gateway_transport = httpx.MockTransport(provider)
    async with harness.factory() as db:
        await db.execute(update(ModelProfile).values(base_url="https://provider.test/v1"))
        await db.commit()
    gateway = "/api/v1/model-gateway"

    async def call(role="stage", token=lease, model="a-dearer-model"):
        return await client.post(
            f"{gateway}/{role}/chat/completions",
            json={"model": model, "messages": [{"role": "user", "content": "hi"}]},
            headers={"Authorization": f"Bearer {token}"},
        )

    answered = await call()
    assert answered.status_code == 200, answered.text
    (forwarded,) = seen
    assert str(forwarded.url) == "https://provider.test/v1/chat/completions"
    assert forwarded.headers["authorization"] == "Bearer model-test-secret"
    assert json.loads(forwarded.content)["model"] == "stage"  # the profile's, not the engine's
    ((kind, fields),) = observations
    assert kind == "provider.request.completed"
    assert fields.pop("duration_ms") >= 0
    assert fields == {
        "provider_id": "provider.test",
        "status_code": 200,
        "attributes": {"model": "stage"},
    }
    async with harness.factory() as db:
        row = await db.scalar(select(ModelLease).where(ModelLease.role == "stage"))
        assert (row.calls, row.input_tokens, row.output_tokens) == (1, 7, 3)
        assert lease not in row.token_sha256

    # The gateway's counts are charged; an engine report of the same total adds nothing, and
    # only what goes past the higher count is booked.
    stage_id = UUID(request.stage_run_id)

    async def booked():
        async with harness.factory() as db:
            stage = await db.get(StageRun, stage_id)
            entries = (
                await db.scalars(select(CostEntry).where(CostEntry.source_id == stage_id))
            ).all()
            return stage.tokens_used, sum(e.input_tokens + e.output_tokens for e in entries)

    assert await booked() == (10, 10)
    async with harness.factory() as db:
        engine_run = (await db.get(StageRun, stage_id)).engine_run_id
    same = {"stage": TokenUsage(input_tokens=7, output_tokens=3)}
    await fakes["hypothesis"].report_usage(engine_run, same)
    assert await booked() == (10, 10)
    more = {"stage": TokenUsage(input_tokens=12, output_tokens=3)}
    await fakes["hypothesis"].report_usage(engine_run, more)
    assert await booked() == (15, 15)

    assert (await call(token="not-a-lease")).status_code == 401
    assert (await call(role="review")).status_code == 401  # a stage lease is not a review lease

    # A call still waiting on the provider when the run pauses is cancelled, not answered.
    import asyncio

    release = asyncio.Event()

    async def slow_provider(sent: httpx.Request) -> httpx.Response:
        seen.append(sent)
        await release.wait()
        return httpx.Response(200, json={"choices": [], "usage": {"prompt_tokens": 99}})

    harness.app.state.model_gateway_transport = httpx.MockTransport(slow_provider)
    waiting = asyncio.ensure_future(call())
    while len(seen) < 2:
        await asyncio.sleep(0.01)
    paused = await client.post(run_url(project, run, "/pause"), headers=headers)
    assert paused.status_code == 200, paused.text
    cut = await asyncio.wait_for(waiting, timeout=5)
    release.set()
    assert cut.status_code == 409 and cut.json()["error"]["code"] == "run_not_active"
    assert await booked() == (15, 15)  # an answer that never came is not charged
    harness.app.state.model_gateway_transport = httpx.MockTransport(provider)
    refused = await call()
    assert refused.status_code == 403
    assert refused.json()["error"]["code"] == "run_not_active"
    assert len(seen) == 2  # nothing more reached the provider

    stopped = await client.post(run_url(project, run, "/stop"), headers=headers)
    assert stopped.status_code == 200, stopped.text
    assert (await call()).status_code == 403  # the stage ended: the lease is revoked
    assert (await call()).status_code == 401
    assert len(seen) == 2


async def test_the_gateway_streams_from_the_provider_and_hands_the_engine_the_whole_answer(api):
    import httpx

    from management.research.models import ModelLease, ModelProfile

    harness, client, session, project, run, fakes = api
    (request,) = fakes["hypothesis"].requests
    lease = request.models.stage.api_key.get_secret_value()
    chunks = [
        {"id": "c1", "model": "stage", "choices": [{"index": 0, "delta": {"content": "Hel"}}]},
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "content": "lo",
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "t1",
                                "type": "function",
                                "function": {"name": "answer", "arguments": '{"a":'},
                            }
                        ],
                    },
                }
            ]
        },
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {"tool_calls": [{"index": 0, "function": {"arguments": "1}"}}]},
                    "finish_reason": "tool_calls",
                }
            ]
        },
        {"choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": 3}},
    ]
    asked = []

    def provider(sent: httpx.Request) -> httpx.Response:
        asked.append(json.loads(sent.content))
        body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
        return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})

    harness.app.state.model_gateway_transport = httpx.MockTransport(provider)
    async with harness.factory() as db:
        await db.execute(update(ModelProfile).values(base_url="https://provider.test/v1"))
        await db.commit()
    answered = await client.post(
        "/api/v1/model-gateway/stage/chat/completions",
        json={"model": "stage", "messages": [{"role": "user", "content": "hi"}]},
        headers={"Authorization": f"Bearer {lease}"},
    )
    assert answered.status_code == 200, answered.text
    ((sent,),) = [asked]
    assert (sent["stream"], sent["stream_options"]) == (True, {"include_usage": True})
    answer = answered.json()
    (choice,) = answer["choices"]
    assert choice["message"]["content"] == "Hello"
    assert choice["message"]["tool_calls"] == [
        {"id": "t1", "type": "function", "function": {"name": "answer", "arguments": '{"a":1}'}}
    ]
    assert choice["finish_reason"] == "tool_calls"
    assert answer["usage"] == {"prompt_tokens": 7, "completion_tokens": 3}
    async with harness.factory() as db:
        row = await db.scalar(select(ModelLease).where(ModelLease.role == "stage"))
        assert (row.calls, row.input_tokens, row.output_tokens) == (1, 7, 3)


async def test_a_stop_while_the_engine_is_down_stops_the_run_and_the_cancel_is_sent_later(api):
    from management.research.models import EngineCommand
    from management.research.orchestrator import resend_lost_cancels

    harness, client, session, project, run, fakes = api
    engine = fakes["hypothesis"]
    stage = await stage_row(harness, run)
    engine.set_unreachable(True)
    stopped = await client.post(
        run_url(project, run, "/stop"), headers=mutation_headers(session["csrf_token"])
    )
    assert stopped.status_code == 200, stopped.text
    assert (await run_row(harness, run)).status == "stopped"
    assert engine.states[stage.engine_run_id].phase != Phase.cancelled

    engine.set_unreachable(False)
    async with harness.factory() as db:
        await db.execute(
            update(EngineCommand)
            .where(EngineCommand.kind == "cancel")
            .values(last_sent_at=datetime.now(UTC) - timedelta(minutes=5))
        )
        await db.commit()
    await resend_lost_cancels(harness.app.state)
    assert engine.states[stage.engine_run_id].phase == Phase.cancelled
