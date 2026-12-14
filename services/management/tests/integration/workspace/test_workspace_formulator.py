"""A question in plain words to Data Formulator, the Workspace's side branch: before the seal the
explorer gets every row without the outcome and no look is taken; after it, the exploration rows
with the outcome, as one look; the model's key never comes back in an answer."""

import base64
import io
import json

import httpx
import pandas as pd
import pytest

from tests.helpers.datasets import upload_dataset
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import records, study, workspace
from tests.integration.workspace.test_workspace_eda import table
from tests.integration.workspace.test_workspace_eda_gate import _checked_and_sealed, _job

KEY = "sk-not-a-real-key"
ANSWER = {
    "status": "ok",
    "code": "result = df.groupby('job').size()",
    "rows": [{"job": "admin.", "n": 300}],
    "row_count": 1,
    "columns": ["job", "n"],
    "chart": {"chart_type": "Bar Chart"},
    "refined_goal": {},
    "df_version": "0.7.0",
}


@pytest.fixture(autouse=True)
def _model(monkeypatch):
    monkeypatch.setenv("LOGOS_AGENT_BASE_URL", "http://model.test/v1")
    monkeypatch.setenv("LOGOS_AGENT_API_KEY", KEY)
    monkeypatch.setenv("LOGOS_AGENT_MODEL", "m")


def _explorer(harness: Harness, sent: list[dict], reply=None) -> None:
    harness.app.state.settings.explorer_url = "http://explorer.test"

    def app(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/explain":
            return httpx.Response(503)
        body = json.loads(request.content)
        sent.append(body)
        return httpx.Response(200, json=reply or ANSWER)

    harness.app.state.explorer_transport = httpx.MockTransport(app)


def _frame(body: dict) -> pd.DataFrame:
    return pd.read_parquet(io.BytesIO(base64.b64decode(body["table"])))


async def _looks(harness, ws) -> int:
    return sum(1 for r in await records(harness, ws["id"]) if r.object_kind == "data.look")


async def test_before_the_seal_every_row_without_the_outcome(harness: Harness):
    sent: list[dict] = []
    _explorer(harness, sent)
    async with harness.client() as client:
        s = await study(harness, client)
        ws = await workspace(client, s)
        base = f"{s.base}/{ws['id']}/data"
        uploaded = await upload_dataset(
            client, s.session, s.project["id"], content=table(), filename="bank.csv"
        )
        version_id = uploaded.json()["data"]["latest_version"]["id"]
        await _job(
            harness,
            client,
            base,
            await client.post(
                f"{base}/checks",
                json={"dataset_version_id": version_id, "outcome": "y", "positive": "yes"},
                headers=s.headers,
            ),
        )
        answer = await client.post(f"{base}/ask", json={"question": "jobs?"}, headers=s.headers)
    assert answer.status_code == 200, answer.text
    data = answer.json()["data"]
    assert data["status"] == "ok" and data["rows"] == ANSWER["rows"]
    assert data["part"] == "all" and data["with_outcome"] is False
    frame = _frame(sent[0])
    assert "y" not in frame.columns and len(frame) == 1200
    assert sent[0]["lease"] == KEY and KEY not in answer.text


async def test_after_the_seal_the_exploration_rows_as_one_look(harness: Harness):
    sent: list[dict] = []
    _explorer(harness, sent)
    async with harness.client() as client:
        s, ws, base = await _checked_and_sealed(harness, client)
        before = await _looks(harness, ws)
        answer = await client.post(f"{base}/ask", json={"question": "y by job?"}, headers=s.headers)
        after = await _looks(harness, ws)
    assert answer.status_code == 200, answer.text
    data = answer.json()["data"]
    assert data["part"] == "exploration" and data["with_outcome"] is True
    frame = _frame(sent[0])
    assert "y" in frame.columns and len(frame) == data["rows_read"] < 1200
    assert after == before + 1


async def test_an_error_never_echoes_the_key(harness: Harness):
    sent: list[dict] = []
    _explorer(harness, sent, {"status": "error", "message": f"401 for key {KEY}"})
    async with harness.client() as client:
        s, _ws, base = await _checked_and_sealed(harness, client)
        answer = await client.post(f"{base}/ask", json={"question": "q?"}, headers=s.headers)
    assert answer.status_code == 200
    assert answer.json()["data"]["status"] == "error" and KEY not in answer.text


@pytest.mark.parametrize("columns, expected", [([], "error"), (["job"], "ok")])
async def test_empty_result_distinguishes_no_table_from_empty_filter(harness, columns, expected):
    _explorer(harness, [], {"status": "ok", "rows": [], "row_count": 0, "columns": columns})
    async with harness.client() as client:
        s, _ws, base = await _checked_and_sealed(harness, client)
        answer = await client.post(f"{base}/ask", json={"question": "missing?"}, headers=s.headers)
    assert answer.status_code == 200
    data = answer.json()["data"]
    assert data["status"] == expected
    if expected == "error":
        assert "Check the column names" in data["message"]
        assert "job" in data["message"] and "admin." not in data["message"]


async def test_off_without_an_explorer(harness: Harness):
    async with harness.client() as client:
        s, _ws, base = await _checked_and_sealed(harness, client)
        harness.app.state.settings.explorer_url = ""
        answer = await client.post(f"{base}/ask", json={"question": "q?"}, headers=s.headers)
    assert answer.status_code == 503
    assert answer.json()["error"]["code"] == "FORMULATOR_OFF"


async def test_off_without_a_model_in_the_environment_or_the_database(
    harness: Harness, monkeypatch
):
    for name in ("LOGOS_AGENT_BASE_URL", "LOGOS_AGENT_API_KEY", "LOGOS_AGENT_MODEL"):
        monkeypatch.delenv(name, raising=False)
    sent: list[dict] = []
    _explorer(harness, sent)
    async with harness.client() as client:
        s, _ws, base = await _checked_and_sealed(harness, client)
        answer = await client.post(f"{base}/ask", json={"question": "q?"}, headers=s.headers)
    assert answer.status_code == 503
    assert answer.json()["error"]["code"] == "FORMULATOR_OFF" and not sent


async def _save_profile(harness, role: str, model: str, key: str) -> None:
    from management.research.models import CredentialVersion, ModelProfile

    async with harness.factory() as db, db.begin():
        db.add(
            ModelProfile(
                role=role,
                scope="global",
                provider="openai_compatible",
                base_url=f"http://{role}.test/v1",
                model=model,
                extra={},
            )
        )
        db.add(
            CredentialVersion(
                role=role,
                version=1,
                ciphertext=harness.app.state.secret_box.seal({"api_key": key}),
                state="active",
            )
        )


async def test_the_explore_profile_is_the_model_and_stage_is_the_fallback(
    harness: Harness, monkeypatch
):
    for name in ("LOGOS_AGENT_BASE_URL", "LOGOS_AGENT_API_KEY", "LOGOS_AGENT_MODEL"):
        monkeypatch.delenv(name, raising=False)
    sent: list[dict] = []
    _explorer(harness, sent)
    await _save_profile(harness, "stage", "stage-model", "stage-key")
    async with harness.client() as client:
        s, _ws, base = await _checked_and_sealed(harness, client)
        first = await client.post(f"{base}/ask", json={"question": "q?"}, headers=s.headers)
        await _save_profile(harness, "explore", "explore-model", "explore-key")
        second = await client.post(f"{base}/ask", json={"question": "q?"}, headers=s.headers)
    assert first.status_code == second.status_code == 200
    assert (sent[0]["model"], sent[0]["lease"]) == ("stage-model", "stage-key")
    assert (sent[1]["model"], sent[1]["lease"]) == ("explore-model", "explore-key")
    assert sent[1]["gateway_base"] == "http://explore.test/v1"
    assert "explore-key" not in first.text + second.text
