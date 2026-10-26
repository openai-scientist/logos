from contextlib import asynccontextmanager

from logos_contract import EVIDENCE_RECORDS

from management.identity.bootstrap_admin import bootstrap_admin
from tests.fakes.engines import engine_overrides, install_fake_engines
from tests.fakes.pi import pi_overrides
from tests.helpers.harness import open_harness
from tests.helpers.identity import login

FEATURES = "/api/v1/system/features"
SCHEMA = "/api/v1/admin/settings/schema"


@asynccontextmanager
async def opened(tmp_path, *, evidence=True, loop_back=True, pi=False):
    overrides = engine_overrides()
    if not loop_back:
        for stage in overrides["pipelines"]["default"]:
            stage.pop("loop_back_to", None)
    if pi:
        overrides |= pi_overrides()
    async with open_harness(tmp_path, **overrides) as harness:
        fakes = install_fake_engines(harness)
        if evidence:
            fakes["experiment_design"].capabilities.output_schemas[0].schema_id = EVIDENCE_RECORDS
        async with harness.client() as client:
            await login(harness, client, uid="owner", email="owner@example.com")
            yield harness, client, fakes


def states(response):
    assert response.status_code == 200, response.text
    return {item["key"]: item for item in response.json()["data"]["features"]}


async def test_lists_every_stage_and_hides_addresses_and_keys(tmp_path):
    async with opened(tmp_path) as (_, client, _):
        response = await client.get(FEATURES)
    data = response.json()["data"]
    assert [item["key"] for item in data["features"]] == [
        "research_engines",
        "ai_pi",
        "evidence_loop",
        "analysis_runner",
        "data_connections",
    ]
    (pipeline,) = data["pipelines"]
    assert pipeline["key"] == "default"
    assert [(s["stage_key"], s["loop_back_to"], s["reachable"]) for s in pipeline["stages"]] == [
        ("hypothesis", [], True),
        ("experiment_design", ["hypothesis"], True),
    ]
    assert data["default_pipeline"] == "default"
    assert "base_url" not in response.text
    assert "service_key" not in response.text
    assert "test-service-key" not in response.text


async def test_a_records_stage_with_a_loop_back_turns_the_evidence_loop_on(tmp_path):
    async with opened(tmp_path) as (_, client, _):
        found = states(await client.get(FEATURES))
    assert found["evidence_loop"]["state"] == "on"
    assert found["evidence_loop"]["reason"] is None
    assert found["research_engines"]["state"] == "on"


async def test_a_records_stage_without_a_loop_back_degrades_the_evidence_loop(tmp_path):
    async with opened(tmp_path, loop_back=False) as (_, client, _):
        found = states(await client.get(FEATURES))
    assert found["evidence_loop"]["state"] == "degraded"
    assert "loop_back_to" in found["evidence_loop"]["reason"]
    assert found["evidence_loop"]["fix"]


async def test_no_records_stage_turns_the_evidence_loop_off(tmp_path):
    async with opened(tmp_path, evidence=False) as (_, client, _):
        found = states(await client.get(FEATURES))
    assert found["evidence_loop"]["state"] == "off"


async def test_an_unreachable_engine_degrades_the_engines_and_the_loop(tmp_path):
    async with opened(tmp_path) as (_, client, fakes):
        fakes["experiment_design"].set_unreachable(True)
        response = await client.get(FEATURES)
        found = states(response)
    assert found["research_engines"]["state"] == "degraded"
    assert "experiment_design" in found["research_engines"]["reason"]
    assert found["evidence_loop"]["state"] == "degraded"
    stages = response.json()["data"]["pipelines"][0]["stages"]
    assert [s["reachable"] for s in stages] == [True, False]


async def test_the_ai_pi_is_off_without_a_pi_service(tmp_path):
    async with opened(tmp_path) as (_, client, _):
        found = states(await client.get(FEATURES))
    assert found["ai_pi"]["state"] == "off"
    assert "PI_SERVICE" in found["ai_pi"]["fix"]


async def test_the_ai_pi_is_on_with_a_pi_service(tmp_path):
    async with opened(tmp_path, pi=True) as (_, client, _):
        found = states(await client.get(FEATURES))
    assert found["ai_pi"]["state"] == "on"


async def test_an_anonymous_call_is_refused(tmp_path):
    async with opened(tmp_path) as (harness, _, _):
        async with harness.client() as anonymous:
            assert (await anonymous.get(FEATURES)).status_code == 401


async def test_the_settings_schema_lists_max_rounds_with_its_default(tmp_path):
    async with opened(tmp_path) as (harness, client, _):
        await bootstrap_admin(
            "owner@example.com", settings=harness.settings, session_factory=harness.factory
        )
        response = await client.get(SCHEMA)
    assert response.status_code == 200, response.text
    data = response.json()["data"]
    assert data["schema"]["properties"]["max_rounds"]["default"] == 3
    assert data["defaults"]["max_rounds"] == 3


async def test_the_settings_schema_is_for_admins_only(tmp_path):
    async with opened(tmp_path) as (_, client, _):
        assert (await client.get(SCHEMA)).status_code == 403
