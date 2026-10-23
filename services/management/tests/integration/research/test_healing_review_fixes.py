"""Regression tests for the review of self-healing: each one failed before its fix."""

from datetime import UTC, datetime, timedelta
from uuid import UUID

import pytest
from sqlalchemy import event, select

from management.core.errors import APIError
from management.research import orchestrator
from management.research.engines.client import EngineRejected
from management.research.healing import recoveries_for, recovery_for
from management.research.models import (
    PiConsultation,
    ResearchRun,
    RunEvent,
    StageDecision,
    StageRun,
)
from management.research.orchestrator import (
    ENGINE_UNREACHABLE_LIMIT,
    detect_lost_engine_runs,
    restart_unreached_stages,
    start_scheduled_stages,
)
from tests.helpers.identity import mutation_headers
from tests.helpers.pi_env import CHARTER, decided, pi_env
from tests.helpers.projects import PROJECTS
from tests.helpers.research import make_scheduled_stages_due, open_pipeline_api


@pytest.fixture
async def api(tmp_path):
    async with open_pipeline_api(tmp_path) as state:
        yield state


def run_url(project, run, tail=""):
    return f"{PROJECTS}/{project['id']}/runs/{run['id']}{tail}"


async def stages(harness, run):
    async with harness.factory() as db:
        return list(
            await db.scalars(
                select(StageRun)
                .where(StageRun.research_run_id == UUID(run["id"]))
                .order_by(StageRun.created_at)
            )
        )


async def events(harness, run, event_type):
    async with harness.factory() as db:
        return list(
            await db.scalars(
                select(RunEvent).where(
                    RunEvent.run_id == UUID(run["id"]), RunEvent.type == event_type
                )
            )
        )


async def run_data(client, project, run):
    return (await client.get(run_url(project, run))).json()["data"]


async def fail_latest(harness, fakes, run, code, message="It broke"):
    latest = (await stages(harness, run))[-1]
    await fakes["hypothesis"].fail(latest.engine_run_id, code, message)
    return latest


# 1. A scheduled start while the engine is still down


async def test_scheduled_start_while_the_engine_is_down_hands_over_to_the_unreachable_sweep(api):
    harness, client, _, project, run, fakes = api
    await fail_latest(harness, fakes, run, "PROVIDER_UNAVAILABLE")
    harness.engines.get("hypothesis")._capabilities = None  # noqa: SLF001 - cache expired
    fakes["hypothesis"].set_unreachable(True)

    await make_scheduled_stages_due(harness, run["id"])
    await start_scheduled_stages(harness.app.state)

    waiting = (await stages(harness, run))[-1]
    assert waiting.status == "PENDING" and waiting.engine_unreachable_since is not None
    async with harness.factory() as db:  # the unreachable sweep gives up after its limit
        row = await db.get(StageRun, waiting.id)
        row.engine_unreachable_since = datetime.now(UTC) - ENGINE_UNREACHABLE_LIMIT * 2
        await db.commit()
    await restart_unreached_stages(harness.app.state)
    rows = await stages(harness, run)
    assert rows[1].status == "FAILED" and rows[1].failure["code"] == "ENGINE_UNREACHABLE"


async def test_scheduled_start_the_engine_refuses_fails_the_stage_and_tells_the_researcher(api):
    harness, client, _, project, run, fakes = api
    await fail_latest(harness, fakes, run, "PROVIDER_UNAVAILABLE")

    async def refuse(_req):
        raise EngineRejected(422, "BAD_INPUTS", "no")

    harness.engines.get("hypothesis").create_run = refuse
    await make_scheduled_stages_due(harness, run["id"])
    await start_scheduled_stages(harness.app.state)

    failed = (await stages(harness, run))[1]
    assert failed.status == "FAILED" and failed.failure["code"] == "BAD_INPUTS"
    data = await run_data(client, project, run)
    assert data["status"] == "failed" and data["recovery"]["action"] == "rerun"


# 2. Stop wins against a failure that races it


async def test_stop_racing_a_failure_leaves_no_heal_running(api):
    harness, client, session, project, run, fakes = api
    engine = harness.engines.get("hypothesis")

    async def cancel(engine_run_id):
        await fakes["hypothesis"].fail(engine_run_id, "PROVIDER_UNAVAILABLE", "down")
        raise EngineRejected(409, "RUN_CLOSED", None)

    engine.cancel = cancel
    response = await client.post(
        run_url(project, run, "/stop"), json={}, headers=mutation_headers(session["csrf_token"])
    )
    assert response.status_code == 200, response.text

    assert (await run_data(client, project, run))["status"] == "stopped"
    assert not [r for r in await stages(harness, run) if r.status in {"PENDING", "RUNNING"}]
    sent = len(fakes["hypothesis"].requests)
    await make_scheduled_stages_due(harness, run["id"])
    await start_scheduled_stages(harness.app.state)
    assert len(fakes["hypothesis"].requests) == sent


async def test_a_failure_after_a_stop_decision_is_not_healed(api):
    harness, client, session, project, run, fakes = api
    latest = (await stages(harness, run))[-1]
    async with harness.factory() as db:
        db.add(StageDecision(stage_run_id=latest.id, action="stop", actor="user"))
        await db.commit()

    await fakes["hypothesis"].fail(latest.engine_run_id, "PROVIDER_UNAVAILABLE", "down")

    assert await events(harness, run, "stage.healing") == []


# 3. A researcher's pause is not overridden by a heal


async def test_a_failure_in_a_paused_run_is_not_healed(api):
    harness, client, session, project, run, fakes = api
    paused = await client.post(
        run_url(project, run, "/pause"), json={}, headers=mutation_headers(session["csrf_token"])
    )
    assert paused.status_code == 200, paused.text

    await fail_latest(harness, fakes, run, "PROVIDER_UNAVAILABLE")

    assert await events(harness, run, "stage.healing") == []
    assert len(await stages(harness, run)) == 1
    data = await run_data(client, project, run)
    assert data["recovery"]["action"] == "rerun"


# 4. Recovery text when the pre-check blocked the heal


async def test_a_blocked_heal_says_why_and_never_counts_zero_tries(api, monkeypatch):
    harness, client, _, project, run, fakes = api
    message = "The saved API key for the stage model can't be read. An admin must enter it again."

    async def unreadable(*_a, **_k):
        raise APIError(409, "MODEL_KEY_UNREADABLE", message)

    monkeypatch.setattr(orchestrator, "_engine_keys", unreadable)
    failed = await fail_latest(harness, fakes, run, "PROVIDER_UNAVAILABLE", "down")

    data = await run_data(client, project, run)
    assert data["status"] == "failed" and data["recovery"]["action"] == "rerun"
    assert message in data["recovery"]["reason"]
    assert "automatic tries" not in data["recovery"]["reason"]
    row = (await stages(harness, run))[0]
    assert row.id == failed.id and row.failure["heal_blocked"]["code"] == "MODEL_KEY_UNREADABLE"


# 5. The watchdog reads every page of events before it decides the stage is lost


async def test_replay_reads_all_pages_before_it_decides_the_events_are_lost(api):
    harness, _, _, _, run, fakes = api
    fake = fakes["hypothesis"]
    latest = (await stages(harness, run))[-1]
    fake._closed.add(latest.engine_run_id)  # noqa: SLF001 - no callback reaches the Platform
    for _ in range(orchestrator.EVENT_PAGE + 20):
        await fake.emit_activity(latest.engine_run_id, "hypothesis.work", "Searched")
    await fake.fail(latest.engine_run_id, "PROVIDER_UNAVAILABLE", "down")

    await detect_lost_engine_runs(harness.app.state)

    first = (await stages(harness, run))[0]
    assert first.status == "FAILED" and first.failure["code"] == "PROVIDER_UNAVAILABLE"


# 6. A heal that breaks leaves the failure to be reported


async def test_a_heal_that_breaks_half_way_leaves_nothing_and_still_asks_the_researcher(
    api, monkeypatch
):
    harness, client, _, project, run, fakes = api

    async def broken(db, _app, stage, **_k):
        db.add(StageDecision(stage_run_id=stage.id, action="rerun", actor="system"))
        await db.flush()
        raise RuntimeError("boom")

    monkeypatch.setattr(orchestrator, "rerun_stage", broken)
    await fail_latest(harness, fakes, run, "PROVIDER_UNAVAILABLE")

    data = await run_data(client, project, run)
    assert data["status"] == "failed" and data["recovery"]["action"] == "rerun"
    assert len(await events(harness, run, "attention.required")) == 1
    assert await events(harness, run, "stage.healing") == []
    async with harness.factory() as db:
        assert list(await db.scalars(select(StageDecision))) == []
    row = (await stages(harness, run))[0]
    assert row.failure["heal_blocked"]["code"] == "HEAL_FAILED"


# 8. A scheduled row stops waiting before the engine call and records its inputs


async def test_a_scheduled_row_stops_waiting_before_the_engine_call_and_records_its_inputs(api):
    harness, _, _, _, run, fakes = api
    await fail_latest(harness, fakes, run, "PROVIDER_UNAVAILABLE")
    waiting = (await stages(harness, run))[-1]
    seen = {}
    engine = harness.engines.get("hypothesis")
    create = engine.create_run

    async def spy(req):
        async with harness.factory() as db:
            seen["snapshot"] = (await db.get(StageRun, waiting.id)).config_snapshot
        return await create(req)

    engine.create_run = spy
    await make_scheduled_stages_due(harness, run["id"])
    await start_scheduled_stages(harness.app.state)

    assert "start_after" not in seen["snapshot"]
    row = (await stages(harness, run))[-1]
    sent = fakes["hypothesis"].requests[-1].inputs.model_dump(mode="json", by_alias=True)
    assert row.config_snapshot["inputs"] == sent
    assert row.input_refs == sent["artifacts"]


# 9. The run list asks the database a fixed number of questions


async def add_healing_runs(harness, template_id, count):
    async with harness.factory() as db:
        base = await db.get(ResearchRun, template_id)
        base_stage = await db.scalar(
            select(StageRun).where(StageRun.research_run_id == template_id)
        )
        runs = []
        for _ in range(count):
            run = ResearchRun(
                **{
                    c.name: getattr(base, c.name)
                    for c in ResearchRun.__table__.columns
                    if c.name not in {"id", "created_at", "updated_at"}
                }
                | {"status": "completed"}
            )
            db.add(run)
            await db.flush()
            failed = StageRun(
                research_run_id=run.id,
                iteration=1,
                stage_key=base_stage.stage_key,
                engine_key=base_stage.engine_key,
                status="FAILED",
                # Before its rerun even on a clock that ticks every 15.6 ms (Windows): rows of
                # the same time would leave which one is the latest to chance.
                created_at=datetime.now(UTC) - timedelta(minutes=1),
                failure={"code": "PROVIDER_UNAVAILABLE", "message": "down"},
                config_snapshot={"inputs": {}},
            )
            db.add(failed)
            await db.flush()
            decision = StageDecision(stage_run_id=failed.id, action="rerun", actor="system")
            db.add(decision)
            await db.flush()
            db.add(
                StageRun(
                    research_run_id=run.id,
                    iteration=1,
                    stage_key=base_stage.stage_key,
                    engine_key=base_stage.engine_key,
                    status="PENDING",
                    prior_stage_run_id=failed.id,
                    origin_decision_id=decision.id,
                    config_snapshot={"start_after": datetime.now(UTC).isoformat()},
                )
            )
            runs.append(run.id)
        await db.commit()
        return runs


async def statements_for(harness, run_ids):
    seen = []

    def count(_conn, _cursor, statement, *_rest):
        seen.append(statement)

    async with harness.factory() as db:
        runs = [await db.get(ResearchRun, rid) for rid in run_ids]
        sync_engine = db.get_bind()
        event.listen(sync_engine, "before_cursor_execute", count)
        try:
            recoveries = await recoveries_for(db, runs)
        finally:
            event.remove(sync_engine, "before_cursor_execute", count)
    assert all(r.state == "healing" for r in recoveries.values())
    return len(seen)


async def test_recovery_for_a_page_of_runs_does_not_ask_more_questions_per_run(api):
    harness, _, _, _, run, _ = api
    few = await add_healing_runs(harness, UUID(run["id"]), 2)
    many = await add_healing_runs(harness, UUID(run["id"]), 20)

    assert await statements_for(harness, many) == await statements_for(harness, few)
    assert await statements_for(harness, many) <= 5


# 10. A fresh rerun starts from step 1


async def test_a_fresh_rerun_sends_no_prior_run(api):
    harness, client, session, project, run, fakes = api
    fakes["hypothesis"].capabilities.reuses_prior_run = True
    harness.engines.get("hypothesis")._capabilities = None  # noqa: SLF001 - ask again
    first = await fail_latest(harness, fakes, run, "CHECK_FAILED")
    url = run_url(project, run, f"/stages/{first.id}/rerun")
    response = await client.post(
        url, json={"fresh": True}, headers=mutation_headers(session["csrf_token"])
    )
    assert response.status_code == 200, response.text
    assert fakes["hypothesis"].requests[-1].inputs.prior_engine_run_id is None
    async with harness.factory() as db:
        decision = await db.scalar(
            select(StageDecision).where(
                StageDecision.stage_run_id == first.id, StageDecision.action == "rerun"
            )
        )
    assert decision.payload["fresh"] is True


async def test_a_plain_rerun_still_keeps_the_prior_run(api):
    harness, client, session, project, run, fakes = api
    fakes["hypothesis"].capabilities.reuses_prior_run = True
    harness.engines.get("hypothesis")._capabilities = None  # noqa: SLF001 - ask again
    first = await fail_latest(harness, fakes, run, "CHECK_FAILED")
    response = await client.post(
        run_url(project, run, f"/stages/{first.id}/rerun"),
        json={},
        headers=mutation_headers(session["csrf_token"]),
    )
    assert response.status_code == 200, response.text
    assert fakes["hypothesis"].requests[-1].inputs.prior_engine_run_id == first.engine_run_id


# 13. A light run that waits for the charter is not frozen


async def test_a_run_waiting_for_the_charter_asks_the_researcher_to_endorse_it(tmp_path):
    async with pi_env(tmp_path, "light") as env:
        request = env.pi.of_kind("charter")[0]
        await env.pi.respond(request, decided(request, {"action": "charter", "charter": CHARTER}))

        data = (await env.client.get(env.url())).json()["data"]
        assert data["current_stage"] is None
        assert data["recovery"]["state"] == "needs_you"
        assert data["recovery"]["action"] == "endorse_charter"
        listed = (await env.client.get(f"{PROJECTS}/{env.project['id']}/runs")).json()["data"]
        assert listed[0]["recovery"]["action"] == "endorse_charter"

        assert (await env.endorse(request)).status_code == 200
        data = (await env.client.get(env.url())).json()["data"]
        assert data["recovery"]["action"] != "endorse_charter"


async def test_any_other_pi_question_for_the_researcher_is_answer_pi(api):
    harness, _, _, _, run, _ = api
    async with harness.factory() as db:
        db.add(
            PiConsultation(
                research_run_id=UUID(run["id"]),
                kind="failure",
                authority="researcher",
                status="awaiting_researcher",
                request={},
            )
        )
        await db.commit()
        item = await recovery_for(db, await db.get(ResearchRun, UUID(run["id"])))
    assert item.state == "needs_you" and item.action == "answer_pi"
