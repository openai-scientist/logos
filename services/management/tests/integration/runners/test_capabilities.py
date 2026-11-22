"""Local runner manifests are authenticated, replaceable and exposed with their runner."""

from uuid import UUID

import pytest
from logos_contract.jobs import DESIGN_NODE_FAMILY_FOR
from pydantic import SecretStr

from management.runners.models import Runner
from tests.helpers.harness import Harness
from tests.helpers.identity import login
from tests.helpers.projects import PROJECTS, create_project
from tests.helpers.runners import RUNNER_KEY, bearer, create_runner

CAPABILITIES = "/api/v1/internal/runner/capabilities"
MANIFEST = {
    "contract_version": "1",
    "node_version": "0.1.0",
    "families": [
        {
            "family": "missingness_band",
            "kind": "table",
            "op": "quality",
            "scopes": ["whole"],
            "max_calls": 1,
        }
    ],
    "floors": {"min_cell": 5, "k_min": 5},
    "isolation": "appcontainer",
    "runtime_pin_sha256": None,
}

DESIGN_MANIFEST = MANIFEST | {
    "families": [
        {
            "family": family,
            "kind": "table",
            "op": op,
            "scopes": ["whole", "exploration", "reserve"],
            "max_calls": 1,
        }
        for op, family in DESIGN_NODE_FAMILY_FOR.items()
    ],
    "runtime_pin_sha256": "a" * 64,
}


@pytest.mark.asyncio
async def test_runner_token_replaces_its_manifest_and_updates_timestamp(harness: Harness):
    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="owner@example.com")
        project = await create_project(client, session)
        runner = (await create_runner(client, session, project["id"])).json()["data"]
        other = (await create_runner(client, session, project["id"], "other")).json()["data"]
        path = f"{PROJECTS}/{project['id']}/runners"
        assert all(r["capabilities"] is None for r in (await client.get(path)).json()["data"])
        headers = bearer(runner["token"])
        for manifest in (MANIFEST, DESIGN_MANIFEST, MANIFEST | {"families": []}):
            response = await client.put(CAPABILITIES, headers=headers, json=manifest)
            assert response.status_code == 204, response.text
            assert response.content == b""
            listed = {r["id"]: r for r in (await client.get(path)).json()["data"]}
            assert listed[runner["id"]]["capabilities"] == manifest
            assert listed[other["id"]]["capabilities"] is None
            async with harness.factory() as db:
                row = await db.get(Runner, UUID(runner["id"]))
                assert row.capabilities == manifest
                assert row.capabilities_updated_at is not None


@pytest.mark.asyncio
async def test_capabilities_need_a_local_runner_and_reject_invalid_bodies(harness: Harness):
    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="owner@example.com")
        project = await create_project(client, session)
        runner = (await create_runner(client, session, project["id"])).json()["data"]
        assert (await client.put(CAPABILITIES, json=MANIFEST)).status_code == 401
        harness.app.state.settings.runner_service_key = SecretStr(RUNNER_KEY["X-Service-Key"])
        cloud = await client.put(CAPABILITIES, json=MANIFEST, headers=RUNNER_KEY)
        assert cloud.status_code == 403
        for body in ({}, [], MANIFEST | {"path": "private"}, MANIFEST | {"families": [{}]}):
            response = await client.put(CAPABILITIES, json=body, headers=bearer(runner["token"]))
            assert response.status_code == 422, response.text
            assert response.json()["code"] == "CAPABILITIES_INVALID"
        malformed = await client.put(CAPABILITIES, content="{", headers=bearer(runner["token"]))
        assert malformed.status_code == 422
        assert malformed.json()["code"] == "CAPABILITIES_INVALID"
