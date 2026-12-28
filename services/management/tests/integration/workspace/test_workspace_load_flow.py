"""The load flow of a data Workspace: the schema of a version before loading (never a row), checks
with no outcome, Data Formulator on every column then, the outcome declared later and the seal
that needs it."""

import pytest

from tests.helpers.datasets import upload_dataset
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import read_names, study, workspace
from tests.integration.workspace.test_workspace_eda import table
from tests.integration.workspace.test_workspace_eda_gate import _job
from tests.integration.workspace.test_workspace_formulator import _explorer, _frame, _model  # noqa: F401

pytestmark = pytest.mark.usefixtures("_model")


async def _loaded(harness: Harness, client, outcome=None):
    s = await study(harness, client)

    async def build():
        ws = await workspace(client, s)
        base = f"{s.base}/{ws['id']}/data"
        uploaded = await upload_dataset(
            client, s.session, s.project["id"], content=table(), filename="bank.csv"
        )
        version_id = uploaded.json()["data"]["latest_version"]["id"]
        await read_names(client, s, uploaded.json()["data"]["id"])
        await _job(
            harness,
            client,
            base,
            await client.post(
                f"{base}/checks",
                json={"dataset_version_id": version_id, "outcome": outcome},
                headers=s.headers,
            ),
        )
        return ws, base, version_id

    return s, *await harness.remembered(client, ("loaded", outcome), build)


async def test_ask_after_checks_without_an_outcome_reads_every_column(harness: Harness):
    sent: list[dict] = []
    _explorer(harness, sent)
    async with harness.client() as client:
        s, ws, base, _ = await _loaded(harness, client)
        answer = await client.post(f"{base}/ask", json={"question": "jobs?"}, headers=s.headers)
        thread = await client.post(f"{base}/threads", json={}, headers=s.headers)
        asked = await client.post(
            f"{base}/threads/{thread.json()['data']['id']}/ask",
            json={"question": "jobs?"},
            headers=s.headers,
        )
    assert answer.status_code == 200, answer.text
    assert asked.status_code == 201, asked.text
    assert asked.json()["data"]["part"] == "all"
    data = answer.json()["data"]
    assert data["part"] == "all" and data["with_outcome"] is False and data["rows_read"] == 1200
    frame = _frame(sent[0])
    assert "y" in frame.columns and len(frame) == 1200 and frame.shape[1] == 9
    assert _frame(sent[1]).shape == (1200, 9)


async def test_seal_with_no_outcome_yet_then_declare_it(harness: Harness):
    # a seal keeps rows apart whatever the outcome; with none declared it is told so, not refused
    async with harness.client() as client:
        s, _ws, base, _ = await _loaded(harness, client)
        early = await client.post(
            f"{base}/seal", json={"method": "tail_by_order", "fraction": 0.2}, headers=s.headers
        )
        sealed = await _job(harness, client, base, early)
        bad = await client.post(f"{base}/outcome", json={"outcome": "nope"}, headers=s.headers)
        declared = await client.post(f"{base}/outcome", json={"outcome": "y"}, headers=s.headers)
    assert early.status_code == 202, early.text
    assert sealed["seal"] is not None
    assert any("outcome" in n for n in sealed["notes"]), sealed
    assert bad.status_code == 409
    assert declared.status_code == 200, declared.text
    assert declared.json()["data"]["outcome"] == "y"


async def test_the_schema_of_a_version_has_no_row(harness: Harness):
    async with harness.client() as client:
        s, _ws, base, version_id = await _loaded(harness, client)
        answer = await client.get(f"{base}/schema?dataset_version_id={version_id}")
    assert answer.status_code == 200, answer.text
    data = answer.json()["data"]
    types = {c["name"]: c["type"] for c in data["columns"]}
    assert types["age"] == "integer" and types["euribor3m"] == "number" and types["y"] == "text"
    assert data["rows"] == 1200 and data["column_count"] == 9 and len(types) == 9
    assert "admin." not in answer.text
