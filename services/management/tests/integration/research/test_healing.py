"""Self-healing: transient stage failures are rerun by the Platform, defects are not; the
watchdog repairs stages the callbacks lost; `recovery` tells the researcher what is going on."""

import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from uuid import UUID

import httpx
import pytest
from sqlalchemy import select, update

from management.monitoring.webhook import AlertWebhook
from management.research.healing import MAX_HEALS, classify
from management.research.models import RunEvent, StageDecision, StageRun
from management.research.orchestrator import (
    STALL_AFTER,
    detect_lost_engine_runs,
    restart_unreached_stages,
    start_scheduled_stages,
)
from tests.helpers.identity import mutation_headers
from tests.helpers.pi_env import pi_env
from tests.helpers.projects import PROJECTS
from tests.helpers.research import RUN_BUDGET, make_scheduled_stages_due, open_pipeline_api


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


async def start_due(harness, run):
    await make_scheduled_stages_due(harness, run["id"])
    await start_scheduled_stages(harness.app.state)


def install_alert_webhook(harness):
    """Point the Platform's alert webhook at a fake that records every post."""
    posts: list[dict] = []

    def answer(request: httpx.Request) -> httpx.Response:
        posts.append(json.loads(request.content))
        return httpx.Response(200)

    hook = AlertWebhook("https://hooks.example.com/t", transport=httpx.MockTransport(answer))
    harness.app.state.alert_webhook = hook
    return hook, posts


# --- classify ----------------------------------------------------------------------------------


def row(code, step="work"):
    return SimpleNamespace(failure={"code": code, "message": "x"}, step_key=step)


@pytest.mark.parametrize(
    ("code", "kind"),
    [
        ("PROVIDER_UNAVAILABLE", "transient"),
        ("engine_run_lost", "transient"),
        ("ENGINE_EVENTS_LOST", "transient"),
        ("ENGINE_UNREACHABLE", "transient"),
        ("PLATFORM_ERROR", "transient"),
        ("ENGINE_ERROR", "transient"),
        ("ABANDONED", "needs_you"),
        ("CREDENTIALS_REQUIRED", "needs_you"),
        ("STEP_OUTPUT_INVALID", "defect"),
        ("ARTIFACT_SCHEMA_INVALID", "defect"),
        ("ENGINE_RESTARTS", "defect"),
        ("SOMETHING_NEW", "defect"),
    ],
)
def test_classify_by_code(code, kind):
    assert classify(row(code), None) == kind


def test_a_missing_input_artifact_is_a_defect_not_a_transient_platform_error():
    missing = SimpleNamespace(
        failure={"code": "PLATFORM_ERROR", "message": "input artifact download failed: HTTP 404"},
        step_key="work",
    )
    unavailable = SimpleNamespace(
        failure={"code": "PLATFORM_ERROR", "message": "input artifact download failed: HTTP 503"},
        step_key="work",
    )
    assert classify(missing, None) == "defect"
    assert classify(unavailable, None) == "transient"


def test_the_same_engine_error_at_the_same_step_is_a_defect():
    assert classify(row("ENGINE_ERROR", "plan"), row("ENGINE_ERROR", "plan")) == "defect"
    assert classify(row("ENGINE_ERROR", "plan"), row("ENGINE_ERROR", "draft")) == "transient"
    assert classify(row("PLATFORM_ERROR", "plan"), row("PLATFORM_ERROR", "plan")) == "transient"


# --- a transient failure heals ---------------------------------------------------------------


async def test_light_transient_failure_heals_and_the_pipeline_reaches_experiment_design(api):
    harness, client, session, project, run, fakes = api
    first = await fail_latest(harness, fakes, run, "PROVIDER_UNAVAILABLE")

    healing = await events(harness, run, "stage.healing")
    assert len(healing) == 1
    assert healing[0].payload["attempt"] == 1 and healing[0].payload["max_attempts"] == MAX_HEALS
    assert healing[0].payload["code"] == "PROVIDER_UNAVAILABLE"
    assert healing[0].payload["next_try_at"] and healing[0].payload["reason"]
    assert await events(harness, run, "attention.required") == []
    data = await run_data(client, project, run)
    assert data["status"] == "running"
    assert data["recovery"]["state"] == "healing" and data["recovery"]["action"] == "wait"
    assert data["recovery"]["attempt"] == 1 and data["recovery"]["next_try_at"]
    assert len(fakes["hypothesis"].requests) == 1  # it waits

    await start_due(harness, run)

    assert len(fakes["hypothesis"].requests) == 2
    second = (await stages(harness, run))[-1]
    assert second.status == "RUNNING" and second.prior_stage_run_id == first.id
    await fakes["hypothesis"].open_review_gate(second.engine_run_id)
    current = (await run_data(client, project, run))["current_stage"]
    stage_url = run_url(project, run, f"/stages/{current['stage_run_id']}")
    headers = mutation_headers(session["csrf_token"])
    gate = current["open_gate"]["gate_id"]
    approved = await client.post(
        f"{stage_url}/gates/{gate}", json={"action": "approve"}, headers=headers
    )
    assert approved.status_code == 200, approved.text
    accepted = await client.post(
        f"{stage_url}/accept", json={"selection": {"hypothesis_ids": ["H1"]}}, headers=headers
    )
    assert accepted.status_code == 200, accepted.text
    assert (await stages(harness, run))[-1].stage_key == "experiment_design"
    assert len(fakes["experiment_design"].requests) == 1


async def test_auto_transient_failure_heals_without_asking_the_pi(tmp_path):
    async with pi_env(tmp_path, "auto") as env:
        await env.settle_charter()
        latest = (await env.rows(StageRun, StageRun.research_run_id == env.run_id))[-1]
        await env.fakes["hypothesis"].fail(latest.engine_run_id, "PROVIDER_UNAVAILABLE", "Down")

        assert len(await env.events("stage.healing")) == 1
        failure = [c for c in await env.consultations() if c.kind == "failure"]
        assert failure == []
        assert await env.events("attention.required") == []
        assert (await env.client.get(env.url())).json()["data"]["status"] == "running"

        await make_scheduled_stages_due(env.harness, env.run["id"])
        await start_scheduled_stages(env.harness.app.state)
        assert len(env.fakes["hypothesis"].requests) == 2


async def test_a_heal_records_a_system_decision_with_the_reason(api):
    harness, _, _, _, run, fakes = api
    await fail_latest(harness, fakes, run, "PROVIDER_UNAVAILABLE")
    async with harness.factory() as db:
        decision = await db.scalar(select(StageDecision).where(StageDecision.action == "rerun"))
    assert decision.actor == "system" and "Trying again" in decision.reason


async def test_three_heals_then_the_fourth_failure_hands_the_stage_to_the_researcher(api):
    harness, client, _, project, run, fakes = api
    hook, posts = install_alert_webhook(harness)
    for attempt in range(1, MAX_HEALS + 1):
        await fail_latest(harness, fakes, run, "PROVIDER_UNAVAILABLE")
        assert len(await events(harness, run, "stage.healing")) == attempt
        await start_due(harness, run)
    assert len(fakes["hypothesis"].requests) == MAX_HEALS + 1

    await fail_latest(harness, fakes, run, "PROVIDER_UNAVAILABLE")

    assert len(await events(harness, run, "stage.healing")) == MAX_HEALS
    exhausted = await events(harness, run, "stage.heal_exhausted")
    assert len(exhausted) == 1 and exhausted[0].payload["attempts"] == MAX_HEALS
    data = await run_data(client, project, run)
    assert data["status"] == "failed"
    assert data["recovery"]["state"] == "needs_you" and data["recovery"]["action"] == "rerun"
    assert "PROVIDER_UNAVAILABLE" not in data["recovery"]["reason"]  # plain words
    assert await events(harness, run, "attention.required")  # light mode: the researcher is told
    await hook.drain()
    assert [post["kind"] for post in posts] == ["stage.heal_exhausted"]  # once, after three heals
    assert posts[0]["project_id"] == project["id"]


async def test_a_manual_rerun_after_the_heals_ran_out_gets_a_fresh_set(api):
    harness, client, session, project, run, fakes = api
    for _ in range(MAX_HEALS):
        await fail_latest(harness, fakes, run, "PROVIDER_UNAVAILABLE")
        await start_due(harness, run)
    last = await fail_latest(harness, fakes, run, "PROVIDER_UNAVAILABLE")
    rerun = await client.post(
        run_url(project, run, f"/stages/{last.id}/rerun"),
        json={},
        headers=mutation_headers(session["csrf_token"]),
    )
    assert rerun.status_code == 200, rerun.text

    await fail_latest(harness, fakes, run, "PROVIDER_UNAVAILABLE")

    assert len(await events(harness, run, "stage.healing")) == MAX_HEALS + 1


# --- no heal ---------------------------------------------------------------------------------


async def test_engine_error_twice_at_the_same_step_is_a_defect(api):
    harness, client, _, project, run, fakes = api
    await fail_latest(harness, fakes, run, "ENGINE_ERROR")
    assert len(await events(harness, run, "stage.healing")) == 1
    await start_due(harness, run)

    await fail_latest(harness, fakes, run, "ENGINE_ERROR")

    assert len(await events(harness, run, "stage.healing")) == 1
    assert await events(harness, run, "stage.heal_exhausted") == []
    data = await run_data(client, project, run)
    assert data["status"] == "failed" and data["recovery"]["state"] == "needs_you"
    assert "defect" in data["recovery"]["reason"]


async def test_an_output_check_failure_is_not_healed_and_names_the_code_and_step(api):
    harness, client, _, project, run, fakes = api
    await fail_latest(harness, fakes, run, "STEP_OUTPUT_INVALID")

    assert await events(harness, run, "stage.healing") == []
    assert len(await stages(harness, run)) == 1
    data = await run_data(client, project, run)
    assert data["status"] == "failed"
    reason = data["recovery"]["reason"]
    assert "STEP_OUTPUT_INVALID" in reason and "work" in reason
    assert data["recovery"]["action"] == "rerun"
    assert await events(harness, run, "attention.required")


async def test_a_stage_that_kept_killing_the_engine_is_not_rerun_by_itself(api):
    harness, client, _, project, run, fakes = api
    await fail_latest(harness, fakes, run, "ENGINE_RESTARTS")

    assert await events(harness, run, "stage.healing") == []
    assert len(await stages(harness, run)) == 1
    data = await run_data(client, project, run)
    assert data["status"] == "failed" and "ENGINE_RESTARTS" in data["recovery"]["reason"]


async def test_an_abandoned_run_is_not_healed(api):
    harness, client, session, project, run, _ = api
    abandoned = await client.post(
        run_url(project, run, "/abandon"), headers=mutation_headers(session["csrf_token"])
    )
    assert abandoned.status_code == 200, abandoned.text

    assert await events(harness, run, "stage.healing") == []
    assert len(await stages(harness, run)) == 1
    data = await run_data(client, project, run)
    assert data["status"] == "failed" and data["recovery"]["action"] == "rerun"


# --- the watchdog ----------------------------------------------------------------------------


async def test_a_lost_engine_run_is_healed(api):
    harness, _, _, _, run, fakes = api
    latest = (await stages(harness, run))[-1]
    fakes["hypothesis"].forget(latest.engine_run_id)

    await detect_lost_engine_runs(harness.app.state)

    healing = await events(harness, run, "stage.healing")
    assert len(healing) == 1 and healing[0].payload["code"] == "engine_run_lost"


async def test_events_the_callbacks_never_delivered_are_replayed_without_failing_the_stage(api):
    harness, _, _, _, run, fakes = api
    fake = fakes["hypothesis"]
    latest = (await stages(harness, run))[-1]
    fake._closed.add(latest.engine_run_id)  # no callback reaches the Platform
    await fake.emit_activity(latest.engine_run_id, "hypothesis.work", "Searched")
    await fake.emit_activity(latest.engine_run_id, "hypothesis.work", "Read")
    assert fake.states[latest.engine_run_id].last_source_seq == latest.last_source_seq + 2

    await detect_lost_engine_runs(harness.app.state)

    after = (await stages(harness, run))[-1]
    assert after.id == latest.id and after.status == "RUNNING"
    assert after.last_source_seq == fake.states[latest.engine_run_id].last_source_seq
    assert await events(harness, run, "stage.healing") == []


async def test_an_interrupted_engine_run_the_platform_missed_is_resumed(api):
    harness, _, _, project, run, fakes = api
    fake = fakes["hypothesis"]
    latest = (await stages(harness, run))[-1]
    fake._closed.add(latest.engine_run_id)
    await fake.interrupt(latest.engine_run_id)
    assert fake.resumes == []

    await detect_lost_engine_runs(harness.app.state)

    assert len(fake.resumes) == 1


async def age_stage_events(harness, run, minutes):
    async with harness.factory() as db:
        await db.execute(
            update(RunEvent)
            .where(RunEvent.run_id == UUID(run["id"]))
            .values(created_at=datetime.now(UTC) - timedelta(minutes=minutes))
        )
        await db.commit()


async def test_a_quiet_stage_with_an_active_engine_is_flagged_once(api):
    harness, _, _, project, run, _ = api
    hook, posts = install_alert_webhook(harness)
    await age_stage_events(harness, run, STALL_AFTER.total_seconds() / 60 + 5)

    await detect_lost_engine_runs(harness.app.state)
    await detect_lost_engine_runs(harness.app.state)
    await hook.drain()

    assert [post["kind"] for post in posts] == ["stage.stalled"]
    assert posts[0]["project_id"] == project["id"] and posts[0]["stage_id"]

    stalled = await events(harness, run, "stage.stalled")
    assert len(stalled) == 1
    assert stalled[0].payload["minutes_since_last_event"] >= 25
    assert stalled[0].payload["step_key"] == "work"
    assert (await stages(harness, run))[-1].status == "RUNNING"  # nothing else is done


async def test_a_stage_with_recent_events_is_not_flagged(api):
    harness, _, _, _, run, _ = api
    await detect_lost_engine_runs(harness.app.state)
    assert await events(harness, run, "stage.stalled") == []


# --- recovery --------------------------------------------------------------------------------


async def test_recovery_is_none_while_a_stage_runs_normally(api):
    _, client, _, project, run, _ = api
    data = await run_data(client, project, run)
    assert data["recovery"]["state"] == "none" and data["recovery"]["action"] is None


async def test_recovery_for_a_budget_stop(api):
    harness, client, _, project, run, fakes = api
    latest = (await stages(harness, run))[-1]
    await fakes["hypothesis"].report_usage(latest.engine_run_id, tokens=RUN_BUDGET)

    data = await run_data(client, project, run)
    assert data["status"] == "budget_exceeded"
    assert data["recovery"]["state"] == "needs_you"
    assert data["recovery"]["action"] == "raise_budget"
    assert "hypothesis" in data["recovery"]["reason"]


async def test_recovery_in_the_run_list(api):
    harness, client, _, project, run, fakes = api
    await fail_latest(harness, fakes, run, "PROVIDER_UNAVAILABLE")
    listed = (await client.get(f"{PROJECTS}/{project['id']}/runs")).json()["data"]
    assert listed[0]["recovery"]["state"] == "healing"


async def test_recovery_of_a_completed_run_offers_redo(api):
    harness, client, session, project, run, fakes = api
    headers = mutation_headers(session["csrf_token"])
    for key in ("hypothesis", "experiment_design"):
        latest = (await stages(harness, run))[-1]
        await fakes[key].open_review_gate(latest.engine_run_id)
        current = (await run_data(client, project, run))["current_stage"]
        stage_url = run_url(project, run, f"/stages/{current['stage_run_id']}")
        gate = current["open_gate"]["gate_id"]
        await client.post(f"{stage_url}/gates/{gate}", json={"action": "approve"}, headers=headers)
        body = {"selection": {"hypothesis_ids": ["H1"]}} if key == "hypothesis" else {}
        accepted = await client.post(f"{stage_url}/accept", json=body, headers=headers)
        assert accepted.status_code == 200, accepted.text

    data = await run_data(client, project, run)
    assert data["status"] == "completed"
    assert data["recovery"]["state"] == "none" and data["recovery"]["action"] == "redo"


# --- the engine is down when the heal is scheduled; the researcher does not wait --------------


async def test_a_heal_is_scheduled_while_the_engine_is_down_and_starts_when_it_is_back(api):
    harness, client, _, project, run, fakes = api
    stage = (await stages(harness, run))[-1]
    async with harness.factory() as db:
        row = await db.get(StageRun, stage.id)
        row.status, row.engine_run_id, row.phase = "PENDING", None, None
        row.engine_unreachable_since = datetime.now(UTC) - timedelta(hours=2)
        await db.commit()
    harness.engines.get("hypothesis")._capabilities = None  # noqa: SLF001 - ask the engine
    fakes["hypothesis"].set_unreachable(True)

    await restart_unreached_stages(harness.app.state)

    assert len(await events(harness, run, "stage.healing")) == 1
    waiting = (await stages(harness, run))[-1]
    assert waiting.status == "PENDING" and waiting.prior_stage_run_id == stage.id
    assert (await run_data(client, project, run))["status"] == "running"

    fakes["hypothesis"].set_unreachable(False)
    sent = len(fakes["hypothesis"].requests)
    await start_due(harness, run)

    assert len(fakes["hypothesis"].requests) == sent + 1
    started = (await stages(harness, run))[-1]
    assert started.status == "RUNNING" and started.config_snapshot.get("models")


async def test_rerun_while_a_heal_waits_starts_it_now(api):
    harness, client, session, project, run, fakes = api
    first = await fail_latest(harness, fakes, run, "PROVIDER_UNAVAILABLE")
    sent = len(fakes["hypothesis"].requests)
    url = run_url(project, run, f"/stages/{first.id}/rerun")

    response = await client.post(
        url, json={"reason": "now"}, headers=mutation_headers(session["csrf_token"])
    )

    assert response.status_code == 200, response.text
    assert len(fakes["hypothesis"].requests) == sent + 1
    rows = await stages(harness, run)
    assert len([r for r in rows if r.prior_stage_run_id == first.id]) == 1
    assert response.json()["data"]["new_stage_run_id"] == str(rows[-1].id)
    assert rows[-1].status == "RUNNING" and "start_after" not in rows[-1].config_snapshot
    data = await run_data(client, project, run)
    assert data["recovery"]["state"] != "healing" or data["recovery"]["next_try_at"] is None
