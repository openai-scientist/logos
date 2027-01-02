"""Run settings: the engine model merged with the base, validated at create, kept on resume."""

import pytest
from logos_contract.paths import ENGINE_RUNS

from logos_engine.testing import SampleHooks


async def _create(h, **settings):
    return await h.client.post(
        ENGINE_RUNS, json=h.create_body("auto", settings=settings), headers=h.headers
    )


@pytest.mark.parametrize(
    "bad", [{"nope": 1}, {"max_words": 0}, {"tone": 5}], ids=["unknown", "range", "type"]
)
async def test_bad_settings_are_422_and_create_no_run(make, bad):
    h = await make()
    response = await _create(h, **bad)
    assert response.status_code == 422 and response.json()["code"] == "INVALID_SETTINGS"
    assert not list(h.runs_root.glob("run-*"))


async def test_resume_keeps_the_stored_settings(make):
    hooks = SampleHooks()
    h = await make(hooks=hooks, settings={"tone": "formal"})
    run_id = await h.create("light")
    await h.wait_phase(run_id, "awaiting_researcher")
    h.platform.settings = {"tone": "changed"}  # a later admin change must not reach this run
    await h.pause(run_id)
    await h.restart()
    body = h.create_body()
    resumed = await h.resume(run_id, {k: body[k] for k in ("models", "integrations")})
    assert resumed.status_code == 200, resumed.text
    gate = (await h.wait_phase(run_id, "awaiting_researcher"))["open_gate"]
    assert (await h.answer(run_id, gate["gate_id"])).status_code == 200
    await h.wait_phase(run_id, "published")
    assert hooks.calls["review"] == 1 and {s.tone for s in hooks.settings} == {"formal"}
