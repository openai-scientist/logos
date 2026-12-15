"""An answer that is the table itself is never returned row by row: raw rows do not leave the
Workspace. A grouping, a filter or a new column is an answer and keeps its rows."""

import json

import httpx
import pytest

from management.workspace.data.formulator import HIDDEN_MESSAGE
from tests.integration.workspace.test_workspace_formulator import _frame, _model  # noqa: F401
from tests.integration.workspace.test_workspace_load_flow import _loaded

pytestmark = pytest.mark.usefixtures("_model")


def _explorer(harness, shape) -> None:
    harness.app.state.settings.explorer_url = "http://explorer.test"

    def app(request: httpx.Request) -> httpx.Response:
        frame = _frame(json.loads(request.content))
        result = shape(frame)
        return httpx.Response(
            200,
            json={
                "status": "ok",
                "code": "result = df",
                "rows": json.loads(result.to_json(orient="records")),
                "row_count": len(result),
                "columns": list(result.columns),
                "chart": {"chart_type": "Table"},
            },
        )

    harness.app.state.explorer_transport = httpx.MockTransport(app)


@pytest.mark.parametrize(
    "shape",
    [
        lambda f: f,
        lambda f: f[["job", "age"]],
        lambda f: f.sort_values("age"),
    ],
    ids=["copy", "subset", "sorted"],
)
async def test_the_table_itself_is_not_shown(harness, shape):
    _explorer(harness, shape)
    async with harness.client() as client:
        s, _ws, base, _ = await _loaded(harness, client)
        asked = await client.post(f"{base}/ask", json={"question": "hi"}, headers=s.headers)
        thread = await client.post(f"{base}/threads", json={}, headers=s.headers)
        step = await client.post(
            f"{base}/threads/{thread.json()['data']['id']}/ask",
            json={"question": "hi"},
            headers=s.headers,
        )
        listed = await client.get(f"{base}/threads/{thread.json()['data']['id']}")
    for data in (asked.json()["data"], step.json()["data"], listed.json()["data"]["steps"][0]):
        assert data["status"] == "ok" and data["rows"] == [] and data["rows_hidden"] is True
        assert data["message"] == HIDDEN_MESSAGE and data["row_count"] == 1200
        assert data["columns"] and data["chart"] == {"chart_type": "Table"}


@pytest.mark.parametrize(
    "shape",
    [
        lambda f: f.groupby("job", as_index=False).size(),
        lambda f: f.head(20),
        lambda f: f.assign(double=f["age"] * 2),
    ],
    ids=["group_by", "top_n", "new_column"],
)
async def test_a_result_that_is_not_the_table_keeps_its_rows(harness, shape):
    _explorer(harness, shape)
    async with harness.client() as client:
        s, _ws, base, _ = await _loaded(harness, client)
        asked = await client.post(f"{base}/ask", json={"question": "hi"}, headers=s.headers)
    data = asked.json()["data"]
    assert data["rows"] and data["rows_hidden"] is False and data["message"] is None
