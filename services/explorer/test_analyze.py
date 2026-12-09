import asyncio
from unittest.mock import patch

from fastapi.testclient import TestClient
from starlette.requests import ClientDisconnect

from app import _ReportResponse, _run_lock, app

REQUEST = {
    "tables": [{"name": "data", "table": [{"x": "A", "n": 1}]}],
    "question": "Summarize",
    "gateway_base": "https://example.test",
    "lease": "secret",
    "model": "test",
    "max_steps": 2,
}


def test_analyze_streams_chart_and_report():
    result = {
        "content": {"rows": [{"x": "A", "n": 1}], "virtual": {"row_count": 1}},
        "code": "result = data",
        "refined_goal": {
            "display_instruction": "Counts",
            "chart": {"chart_type": "Bar Chart", "encodings": {"x": "x", "y": "n"}},
        },
    }
    with (
        patch("data_formulator.datalake.workspace.Workspace"),
        patch("data_formulator.agents.client_utils.Client"),
        patch("data_formulator.agents.data_agent.DataAgent") as data,
        patch("data_formulator.agents.agent_report_gen.ReportGenAgent") as report,
        patch("app._release_sandbox_workers") as release,
    ):
        data.return_value.run.return_value = iter(
            [
                {"type": "action", "display_instruction": "Count"},
                {"type": "result", "status": "success", "content": {"result": result}},
                {"type": "delegate"},
            ]
        )
        report.return_value.run.return_value = iter(
            [{"type": "text_delta", "content": "Results. ![Count](chart://chart-1)"}]
        )
        response = TestClient(app).post("/analyze", json=REQUEST)
    assert response.status_code == 200
    events = [__import__("json").loads(line) for line in response.text.splitlines()]
    assert [e["type"] for e in events] == [
        "progress",
        "chart",
        "progress",
        "report_block",
        "report_block",
        "report",
        "final",
    ]
    block = events[1]["chart"]
    assert block["rows"] == [{"x": "A", "n": 1}] and block["code"] == "result = data"
    assert block["chart"]["mark"]
    assert events[-2]["report"]["blocks"][-1] == block
    assert data.call_args.kwargs["max_iterations"] == 2
    assert report.return_value.run.call_args.args[1][0]["chart_id"] == "chart-1"
    release.assert_called_once()


def test_report_lock_returns_busy_without_waiting():
    assert _run_lock.acquire(blocking=False)
    try:
        response = TestClient(app).post("/analyze", json=REQUEST)
        ask = TestClient(app).post("/explore", json=REQUEST)
    finally:
        _run_lock.release()
    assert response.status_code == 409 and response.json()["code"] == "EXPLORER_BUSY"
    assert ask.json()["code"] == "EXPLORER_BUSY"


def test_analyze_failure_releases_lock_and_hides_error():
    with (
        patch("data_formulator.datalake.workspace.Workspace"),
        patch("data_formulator.agents.client_utils.Client"),
        patch("data_formulator.agents.data_agent.DataAgent") as data,
        patch("app._release_sandbox_workers") as release,
    ):
        data.return_value.run.side_effect = ValueError("secret")
        response = TestClient(app).post("/analyze", json=REQUEST)
    assert "secret" not in response.text
    assert '"type": "error"' in response.text
    assert '"status": "error"' in response.text
    assert not _run_lock.locked()
    release.assert_called_once()


def test_disconnect_before_stream_starts_releases_lock():
    async def content():
        yield "unused"

    async def receive():
        return {"type": "http.disconnect"}

    async def send(_message):
        raise OSError("disconnected")

    async def run():
        response = _ReportResponse(content(), {"released": False})
        try:
            await response({"type": "http", "asgi": {"spec_version": "2.4"}}, receive, send)
        except ClientDisconnect:
            pass

    assert _run_lock.acquire(blocking=False)
    asyncio.run(run())
    assert not _run_lock.locked()
