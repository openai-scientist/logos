import asyncio
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
from starlette.requests import ClientDisconnect

from app import (
    AnalyzeRequest,
    _analyze,
    _ReportResponse,
    _run_lock,
    _SafeClient,
    _stream_analyze,
    app,
)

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
    assert block["evidence"]["rows_complete"] is True
    assert block["evidence"]["source_use"] == "unverified"
    assert events[-2]["report"]["evidence"]["narrative_verified"] is False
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


def test_report_generation_error_is_sanitized_and_terminal():
    with (
        patch("data_formulator.datalake.workspace.Workspace"),
        patch("data_formulator.agents.client_utils.Client"),
        patch("data_formulator.agents.data_agent.DataAgent") as data,
        patch("data_formulator.agents.agent_report_gen.ReportGenAgent") as report,
        patch("app._release_sandbox_workers"),
    ):
        data.return_value.run.return_value = iter([{"type": "delegate"}])
        report.return_value.run.return_value = iter(
            [{"type": "text_delta", "content": "Error generating report: secret"}]
        )
        response = TestClient(app).post("/analyze", json=REQUEST)
    events = [json.loads(line) for line in response.text.splitlines()]
    assert "secret" not in response.text
    assert events[-2]["stage"] == "report_generation"
    assert events[-1] == {"type": "final", "status": "error", "code": "REPORT_GENERATION_FAILED"}
    assert not _run_lock.locked()


def test_unknown_chart_template_retains_result_table():
    result = {
        "content": {"rows": [{"mean_value": 25}], "virtual": {"row_count": 1}},
        "code": "result = data.mean()",
        "refined_goal": {"chart": {"chart_type": "not-a-template", "encodings": {}}},
    }
    with (
        patch("data_formulator.datalake.workspace.Workspace"),
        patch("data_formulator.agents.client_utils.Client"),
        patch("data_formulator.agents.data_agent.DataAgent") as data,
        patch("data_formulator.agents.agent_report_gen.ReportGenAgent") as report,
        patch("app._release_sandbox_workers"),
    ):
        data.return_value.run.return_value = iter(
            [
                {"type": "result", "status": "success", "content": {"result": result}},
                {"type": "delegate"},
            ]
        )
        report.return_value.run.return_value = iter([{"type": "text_delta", "content": "Summary."}])
        response = TestClient(app).post("/analyze", json=REQUEST)
    events = [json.loads(line) for line in response.text.splitlines()]
    assert events[-1]["status"] == "ok"
    assert not any(event["type"] == "chart" for event in events)
    table = events[-2]["report"]["blocks"][-1]
    assert table["type"] == "table" and table["rows"] == [{"mean_value": 25}]
    assert table["evidence"]["chart_unavailable"] is True
    assert report.return_value.run.call_args.args[1] == []


def test_other_chart_errors_do_not_fallback_to_table():
    result = {
        "content": {"rows": [{"n": 25}], "virtual": {"row_count": 1}},
        "refined_goal": {"chart": {"chart_type": "Bar Chart", "encodings": {}}},
    }
    with (
        patch("data_formulator.datalake.workspace.Workspace"),
        patch("data_formulator.agents.client_utils.Client"),
        patch("data_formulator.agents.data_agent.DataAgent") as data,
        patch("data_formulator.agents.agent_report_gen.ReportGenAgent") as report,
        patch(
            "data_formulator.workflows.create_vl_plots.assemble_vegailte_chart",
            side_effect=ValueError("secret"),
        ),
        patch("app._release_sandbox_workers"),
    ):
        data.return_value.run.return_value = iter(
            [{"type": "result", "status": "success", "content": {"result": result}}]
        )
        response = TestClient(app).post("/analyze", json=REQUEST)
    events = [json.loads(line) for line in response.text.splitlines()]
    assert events[-2]["stage"] == "chart"
    assert events[-1]["code"] == "REPORT_EXECUTION_FAILED"
    assert "secret" not in response.text
    report.assert_not_called()


def test_report_client_bounds_calls_and_stops_cancelled_stream():
    provider = Mock()
    provider.get_completion.return_value = iter([1, 2])
    cancelled = threading.Event()
    client = _SafeClient(provider, deadline=time.monotonic() + 10, cancelled=cancelled)
    stream = client.get_completion(messages=[], stream=True, timeout=2, num_retries=9)
    assert 0 < provider.get_completion.call_args.kwargs["timeout"] <= 2
    assert provider.get_completion.call_args.kwargs["stream_timeout"] == 2
    assert provider.get_completion.call_args.kwargs["num_retries"] == 0
    assert next(stream) == 1
    cancelled.set()
    try:
        next(stream)
        assert False, "cancelled stream produced another chunk"
    except RuntimeError as exc:
        assert str(exc) == "Model stream failed"
    assert provider.get_completion.call_count == 1


def test_default_safe_client_preserves_call_settings():
    provider = Mock()
    _SafeClient(provider).get_completion_with_tools(messages=[], tools=[], timeout=7, num_retries=3)
    assert provider.get_completion_with_tools.call_args.kwargs["timeout"] == 7
    assert provider.get_completion_with_tools.call_args.kwargs["num_retries"] == 3


def test_report_deadline_prevents_another_provider_call():
    provider = Mock()
    client = _SafeClient(provider, deadline=time.monotonic() - 1)
    try:
        client.get_completion_with_tools(messages=[], tools=[])
        assert False, "expired deadline called provider"
    except RuntimeError:
        pass
    provider.get_completion_with_tools.assert_not_called()


def test_report_provider_stream_read_is_bounded():
    import litellm  # noqa: F401  its first import takes seconds, which the deadline is not about
    from data_formulator.agents.client_utils import Client

    release = threading.Event()
    received = threading.Event()
    requests = []

    class StallHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            requests.append(1)
            received.set()
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(
                b'data: {"id":"test","choices":[{"index":0,"delta":{"content":"a"}}]}\n\n'
            )
            self.wfile.flush()
            release.wait(10)

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), StallHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    started = time.monotonic()
    try:
        client = _SafeClient(
            Client("openai", "test", "test-key", f"http://127.0.0.1:{server.server_port}/v1"),
            deadline=started + 3,
        )
        try:
            stream = client.get_completion(
                messages=[{"role": "user", "content": "test"}], stream=True
            )
            first = next(stream)
            next(stream)
            assert False, "stalled stream unexpectedly completed"
        except RuntimeError:
            pass
        assert received.is_set() and first
        assert len(requests) == 1
        assert time.monotonic() - started < 7
    finally:
        release.set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def test_clarification_does_not_generate_report():
    with (
        patch("data_formulator.datalake.workspace.Workspace"),
        patch("data_formulator.agents.client_utils.Client"),
        patch("data_formulator.agents.data_agent.DataAgent") as data,
        patch("data_formulator.agents.agent_report_gen.ReportGenAgent") as report,
        patch("app._release_sandbox_workers"),
    ):
        data.return_value.run.return_value = iter([{"type": "clarify", "questions": ["secret"]}])
        response = TestClient(app).post("/analyze", json=REQUEST)
    events = [json.loads(line) for line in response.text.splitlines()]
    assert events[-1]["code"] == "REPORT_CLARIFICATION_REQUIRED"
    assert "secret" not in response.text
    report.assert_not_called()
    assert not _run_lock.locked()


def test_failed_exploration_does_not_generate_report():
    with (
        patch("data_formulator.datalake.workspace.Workspace"),
        patch("data_formulator.agents.client_utils.Client"),
        patch("data_formulator.agents.data_agent.DataAgent") as data,
        patch("data_formulator.agents.agent_report_gen.ReportGenAgent") as report,
        patch("app._release_sandbox_workers"),
    ):
        data.return_value.run.return_value = iter([{"type": "error", "message": "secret"}])
        response = TestClient(app).post("/analyze", json=REQUEST)
    events = [json.loads(line) for line in response.text.splitlines()]
    assert events[-1]["code"] == "REPORT_EXPLORATION_FAILED"
    report.assert_not_called()
    assert not _run_lock.locked()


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


def test_closing_started_report_releases_resources():
    with (
        patch("data_formulator.datalake.workspace.Workspace"),
        patch("data_formulator.agents.client_utils.Client"),
        patch("data_formulator.agents.data_agent.DataAgent") as data,
        patch("app._release_sandbox_workers") as release,
    ):
        data.return_value.run.return_value = iter([{"type": "action"}])
        assert _run_lock.acquire(blocking=False)
        stream = _analyze(AnalyzeRequest(**REQUEST), {"released": False})
        assert json.loads(next(stream))["type"] == "progress"
        stream.close()
        release.assert_called_once()
        assert not _run_lock.locked()


def test_report_timeout_returns_terminal_and_defers_cleanup_until_call_finishes():
    started = threading.Event()
    unblock = threading.Event()
    closed = threading.Event()

    def slow_agent(_req, _state):
        try:
            started.set()
            unblock.wait(5)
            yield '{"type":"progress"}\n'
        finally:
            closed.set()

    try:
        with patch("app._analyze", slow_agent), patch("app.TIMEOUT_SECONDS", 0.1):
            response = TestClient(app).post("/analyze", json=REQUEST)
            events = [json.loads(line) for line in response.text.splitlines()]
            assert started.is_set()
            assert events[-1] == {"type": "final", "status": "error", "code": "REPORT_TIMEOUT"}
            assert _run_lock.locked()
            assert not closed.is_set()
    finally:
        unblock.set()
    assert closed.wait(5)
    # The callback releases the lock after closing the generator.
    assert _run_lock.acquire(timeout=5)
    _run_lock.release()

    def successful_agent(_req, _state):
        yield '{"type":"final","status":"ok"}\n'

    with patch("app._analyze", successful_agent):
        retry = TestClient(app).post("/analyze", json=REQUEST)
    assert json.loads(retry.text)["status"] == "ok"
    assert not _run_lock.locked()


def test_disconnect_during_agent_call_defers_cleanup():
    started = threading.Event()
    unblock = threading.Event()
    closed = threading.Event()

    def slow_agent(_req, _state):
        try:
            started.set()
            unblock.wait(5)
            yield '{"type":"progress"}\n'
        finally:
            closed.set()

    async def run():
        state = {"released": False}
        stream = _stream_analyze(AnalyzeRequest(**REQUEST), state)
        task = asyncio.create_task(anext(stream))
        assert await asyncio.to_thread(started.wait, 5)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        assert _run_lock.locked() and not closed.is_set()
        unblock.set()
        assert await asyncio.to_thread(closed.wait, 5)
        assert await asyncio.to_thread(_run_lock.acquire, True, 5)
        _run_lock.release()

    try:
        with patch("app._analyze", slow_agent):
            assert _run_lock.acquire(blocking=False)
            asyncio.run(run())
    finally:
        unblock.set()
