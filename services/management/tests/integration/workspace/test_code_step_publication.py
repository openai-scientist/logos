"""A recipe with a step written as code, read and published by a process that kept nothing of the
earlier runs: each reader has the sandbox run the step again."""

import asyncio
import traceback
from types import SimpleNamespace
from uuid import UUID

import pandas as pd
import pytest
from logos_dataset import steps as core_steps
from logos_dataset.facts import FACTS
from logos_dataset.layers import environment
from logos_dataset.rebuild import identity_sha256

from management.datasets.models import DatasetVersion
from management.workspace.data import code, service
from management.workspace.data.jobs import jobs_of
from management.workspace.record import Actor
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import approve_step, study
from tests.integration.workspace.test_dataset_lifecycle import (
    _intake,
    _opened,
    _upload,
    _verified,
    bank,
)
from tests.integration.workspace.test_explore_workspace import LocalSandbox
from tests.integration.workspace.test_workspace_agent_prepare import HereRunner
from tests.integration.workspace.test_workspace_data import _job

CAP = "def step(df):\n    df['age'] = df['age'].clip(upper=70)\n    return df\n"


def _forget(harness: Harness) -> None:
    """As after a restart, or once 32 other results were kept."""
    core_steps._cache.clear()
    FACTS.clear()
    harness.app.state.workspace_projections = None


async def _capped(harness: Harness, client, seal: bool = False) -> tuple:
    """A verified revision whose one step is code, with its base URL."""
    s = await study(harness, client)
    intake = await _intake(client, s, await _upload(client, s, bank(), "Bank"))
    ws = await _opened(client, s, intake["id"], outcome="y")
    base = f"{s.base}/{ws['id']}/data"
    asked = {"dataset_version_id": intake["id"], "outcome": "y", "positive": "yes"}
    await _job(harness, client, base, await client.post(
        f"{base}/checks", json=asked, headers=s.headers))  # fmt: skip
    if seal:
        await _job(harness, client, base, await client.post(
            f"{base}/seal", json={"method": "random", "fraction": 0.2}, headers=s.headers
        ))  # fmt: skip
    step = await jobs_of(harness.app.state).run(
        harness.app.state, UUID(ws["id"]),
        lambda r: service.propose_code(r, "agent:assistant", code=CAP, reason="a cap"),
        Actor("agent", None, "assistant:test"),
    )  # fmt: skip
    approved = await approve_step(harness, client, s, ws, step["id"], "checked")
    assert approved.status_code == 200, approved.text
    await _verified(harness, client, s, ws)
    return s, ws, f"{base}/revisions/{approved.json()['data']['number']}"


async def test_a_code_step_is_run_again_by_every_reader_of_a_process_that_kept_nothing(
    harness: Harness, monkeypatch
):
    monkeypatch.setattr(code, "runner", lambda app_state, loop: HereRunner())
    async with harness.client() as client:
        s, _, revision = await _capped(harness, client, seal=True)
        for path in ("publish-preview", "notebook", "compare/1"):
            _forget(harness)
            answer = await client.get(f"{revision}/{path}")
            assert answer.status_code == 200, (path, answer.text)
            if path == "publish-preview":
                assert answer.json()["data"]["integrity_errors"] == []
        _forget(harness)
        published = await client.post(f"{revision}/publish", headers=s.headers)
        assert published.status_code == 201, published.text
        # the sealed rows are followed through the step, not lost for want of a sandbox
        limits = published.json()["data"]["quality_label"]["limitations"]
        assert "seal_not_followed" not in {x["code"] for x in limits}


async def test_a_publication_names_the_image_that_ran_its_code_step(harness: Harness, monkeypatch):
    options = SimpleNamespace(image="sha256:abc")
    monkeypatch.setattr(code, "client_and_options", lambda _app_state: (LocalSandbox(), options))
    async with harness.client() as client:
        s, _, revision = await _capped(harness, client)
        published = await client.post(f"{revision}/publish", headers=s.headers)
        assert published.status_code == 201, published.text
    async with harness.factory() as db:
        version = await db.get(DatasetVersion, UUID(published.json()["data"]["id"]))
        parent = await db.get(DatasetVersion, version.parent_version_id)
    made = version.source_details
    assert made["environment"] == {**environment(), "sandbox_image": "sha256:abc"}
    named = (parent.output_sha256, version.recipe_sha256, version.checks_version)
    assert made["identity_sha256"] == identity_sha256(*named, made["environment"])


async def test_no_whole_table_is_read_or_written_on_the_event_loop(harness: Harness, monkeypatch):
    on_the_loop = []

    def watched(name: str, real):
        def call(*args, **more):
            if asyncio._get_running_loop() is not None:
                on_the_loop.append((name, traceback.extract_stack(limit=4)[0]))
            return real(*args, **more)

        return call

    monkeypatch.setattr(code, "client_and_options", lambda _app_state: (LocalSandbox(), None))
    monkeypatch.setattr(pd, "read_parquet", watched("read", pd.read_parquet))
    monkeypatch.setattr(pd.DataFrame, "to_parquet", watched("write", pd.DataFrame.to_parquet))
    async with harness.client() as client:
        s, ws, revision = await _capped(harness, client)
        for path in ("publish-preview", "notebook", "compare/1"):
            assert (await client.get(f"{revision}/{path}")).status_code == 200, path
        published = await client.post(f"{revision}/publish", headers=s.headers)
        assert published.status_code == 201, published.text
        version = published.json()["data"]["id"]
        schema = await client.get(f"{s.base}/{ws['id']}/data/schema",
                                  params={"dataset_version_id": version})  # fmt: skip
        assert schema.status_code == 200, schema.text
    assert not on_the_loop
    assert schema.json()["data"]["rows"] == 300
    types = {c["name"]: c["type"] for c in schema.json()["data"]["columns"]}
    assert types == {"age": "integer", "city": "text", "income": "number", "y": "text"}


@pytest.fixture(autouse=True)
def _nothing_kept():
    yield
    core_steps._cache.clear()
