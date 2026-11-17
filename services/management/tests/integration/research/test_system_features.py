from contextlib import asynccontextmanager

from logos_contract import EVIDENCE_RECORDS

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


async def test_an_anonymous_call_is_refused(tmp_path):
    async with opened(tmp_path) as (harness, _, _):
        async with harness.client() as anonymous:
            assert (await anonymous.get(FEATURES)).status_code == 401


async def test_the_settings_schema_is_for_admins_only(tmp_path):
    async with opened(tmp_path) as (_, client, _):
        assert (await client.get(SCHEMA)).status_code == 403
