"""Run settings: the engine model merged with the base, validated at create, kept on resume."""

import json
from dataclasses import replace

import pytest
from logos_contract.paths import ENGINE_RUNS
from pydantic import BaseModel

from logos_engine import EngineBaseSettings, SpecError
from logos_engine.runtime.app import capabilities_of
from logos_engine.testing import SampleHooks, sample_spec


async def _create(h, **settings):
    return await h.client.post(
        ENGINE_RUNS, json=h.create_body("auto", settings=settings), headers=h.headers
    )


def test_capabilities_carry_the_merged_schema_with_defaults():
    schema = capabilities_of(sample_spec()).settings_schema
    props = schema["properties"]
    assert props["tone"]["default"] == "plain" and props["stage_max_tokens"]["default"] == 2_000_000


def test_an_engine_without_a_model_still_has_the_base_settings():
    spec = replace(sample_spec(), settings_model=None)
    assert spec.settings_cls is EngineBaseSettings
    properties = capabilities_of(spec).settings_schema["properties"]
    assert set(properties) == {"stage_max_tokens", "ask_limit"}


def test_a_settings_model_needs_defaults():
    class NoDefault(BaseModel):
        tone: str

    with pytest.raises(SpecError, match="default"):
        replace(sample_spec(), settings_model=NoDefault)


async def test_ctx_settings_is_the_typed_instance_with_defaults_filled(make):
    hooks = SampleHooks()
    h = await make(hooks=hooks, settings={"tone": "formal"})
    run_id = await h.create("auto")
    await h.wait_phase(run_id, "published")
    seen = hooks.settings[0]
    assert (seen.tone, seen.max_words, seen.stage_max_tokens) == ("formal", 100, 2_000_000)
    stored = json.loads((h.runs_root / run_id / "request.json").read_text())
    assert stored["settings"] == {
        "tone": "formal",
        "max_words": 100,
        "stage_max_tokens": 2_000_000,
        "ask_limit": 3,
    }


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


async def test_the_client_factory_gets_the_run_settings(make):
    h = await make(settings={"tone": "formal"})
    run_id = await h.create("auto")
    await h.wait_phase(run_id, "published")
    seen = h.factory.settings
    assert seen and all(s.tone == "formal" for s in seen)
