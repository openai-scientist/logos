"""Before the seal the explorer gets every row without the outcome, and no look is taken."""

import base64
import io
import json

import httpx
import pandas as pd
import pytest

from tests.helpers.datasets import upload_dataset
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import read_names, study, workspace
from tests.integration.workspace.test_workspace_eda_gate import _job, table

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
async def _model(harness: Harness):
    """Saved as a remembered setup: the ones a test asks for after it are remembered too."""
    await harness.remembered(
        harness.client(), ("stage_model",), lambda: _save_profile(harness, "stage", "m", KEY)
    )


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
        await read_names(client, s, uploaded.json()["data"]["id"])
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
