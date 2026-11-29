"""Self-healing: transient stage failures are rerun by the Platform, defects are not; the
watchdog repairs stages the callbacks lost; `recovery` tells the researcher what is going on."""

import json
from types import SimpleNamespace
from uuid import UUID

import httpx
import pytest
from sqlalchemy import select

from management.monitoring.webhook import AlertWebhook
from management.research.healing import MAX_HEALS
from management.research.models import RunEvent, StageDecision, StageRun
from management.research.orchestrator import (
    start_scheduled_stages,
)
from tests.helpers.identity import mutation_headers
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


# --- a transient failure heals ---------------------------------------------------------------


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


# --- no heal ---------------------------------------------------------------------------------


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


# --- a missing input names the stage to send back ---------------------------------------------

NEEDS = "The run needs the hypothesis set as an input (hypothesis.hypotheses/v2). Go back."


async def stop_attention(harness, run):
    return (await events(harness, run, "attention.required"))[-1].payload


async def test_a_stage_that_lacks_what_an_accepted_stage_never_made_offers_the_send_back(tmp_path):
    async with open_pipeline_api(tmp_path, scripted=True) as state:
        harness, client, session, project, run, fakes = state
        stage = (await run_data(client, project, run))["current_stage"]
        base = run_url(project, run, f"/stages/{stage['stage_run_id']}")
        headers = mutation_headers(session["csrf_token"])
        gate = stage["open_gate"]["gate_id"]
        approved = await client.post(
            f"{base}/gates/{gate}", json={"action": "approve"}, headers=headers
        )
        assert approved.status_code == 200, approved.text
        body = {"selection": {"hypothesis_ids": ["H1"]}}
        accepted = await client.post(f"{base}/accept", json=body, headers=headers)
        assert accepted.status_code == 200, accepted.text

        latest = (await stages(harness, run))[-1]
        await fakes["experiment_design"].fail(latest.engine_run_id, "INVALID_PARAMS", NEEDS)

        stop = await stop_attention(harness, run)
        assert stop["reason"] == "next_stage_input_missing"
        assert (stop["target_stage_key"], stop["repair"]) == ("hypothesis", "redo")
        assert stop["missing"] == ["hypothesis.hypotheses/v2"]


async def test_no_send_back_is_offered_when_no_earlier_stage_makes_the_missing_input(api):
    harness, _, _, _, run, fakes = api
    await fail_latest(harness, fakes, run, "INVALID_PARAMS", NEEDS)  # the first stage: none before

    stop = await stop_attention(harness, run)
    assert "target_stage_key" not in stop and "repair" not in stop


# --- the watchdog ----------------------------------------------------------------------------


# --- recovery --------------------------------------------------------------------------------


# --- the engine is down when the heal is scheduled; the researcher does not wait --------------
