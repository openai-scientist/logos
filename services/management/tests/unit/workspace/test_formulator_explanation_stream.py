"""Explore's ask stream gets a data answer's explanation as the model writes it."""

import io
import json
from types import SimpleNamespace

import httpx
import pandas as pd

from management.workspace.data import formulator

MODEL = formulator.Model("http://gateway/v1", "key-123", "m")
ROWS = [{"cls": 1, "alcohol": 13.7}, {"cls": 2, "alcohol": 12.3}]


def _table() -> formulator.Table:
    buffer = io.BytesIO()
    pd.DataFrame({"cls": [1, 1, 2], "alcohol": [13.0, 14.4, 12.3]}).to_parquet(buffer)
    return formulator.Table(buffer.getvalue(), 3, ["cls", "alcohol"], "all", False)


def _state(handler) -> SimpleNamespace:
    return SimpleNamespace(
        settings=SimpleNamespace(explorer_url="http://explorer", explorer_timeout_seconds=5),
        explorer_transport=httpx.MockTransport(handler),
    )


def _sse(*pieces: str, error: bool = False) -> httpx.Response:
    body = "".join(f"data: {json.dumps({'text': p})}\n\n" for p in pieces)
    if error:
        body += 'event: error\ndata: {"code": "EXPLANATION_FAILED"}\n\n'
    return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})


async def test_the_explanation_is_streamed_after_the_answer():
    asked = []

    def handler(request):
        body = json.loads(request.content)
        asked.append((request.url.path, body))
        if request.url.path == "/explore":
            return httpx.Response(
                200,
                json={
                    "status": "ok",
                    "code": "df.groupby('cls').mean()",
                    "rows": ROWS,
                    "row_count": 2,
                    "columns": ["cls", "alcohol"],
                    "refined_goal": {"display_instruction": "Average alcohol by class"},
                    "explanation": "explained inline",
                },
            )
        return _sse("Class 1 ", "leads ", "key-123.")

    pieces: list[str] = []
    answer = await formulator.ask(
        _state(handler), MODEL, _table(), "Which class?", on_text=pieces.append
    )
    (_, explore), (path, explain) = asked
    assert explore["explain"] is False  # the explorer leaves the explanation to the stream
    assert path == "/explain-result"
    assert explain["rows"] == ROWS and explain["lease"] == "key-123"
    assert explain["refined_goal"] == {"display_instruction": "Average alcohol by class"}
    assert pieces == ["Class 1 ", "leads ", "[key]."]
    assert answer["explanation"] == "Class 1 leads [key]."


async def test_without_a_stream_the_explorer_explains_inline():
    asked = []

    def handler(request):
        asked.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={"status": "ok", "rows": ROWS, "row_count": 2, "explanation": "Inline."},
        )

    answer = await formulator.ask(_state(handler), MODEL, _table(), "Which class?")
    assert len(asked) == 1 and "explain" not in asked[0]
    assert answer["explanation"] == "Inline."


async def test_a_failed_explanation_leaves_the_answer_without_one():
    def handler(request):
        if request.url.path == "/explore":
            return httpx.Response(200, json={"status": "ok", "rows": ROWS, "row_count": 2})
        return _sse("Class 1 ", error=True)

    answer = await formulator.ask(
        _state(handler), MODEL, _table(), "Which class?", on_text=lambda _piece: None
    )
    assert answer["status"] == "ok" and answer["explanation"] is None


def _ndjson(*events: dict) -> httpx.Response:
    return httpx.Response(
        200,
        text="".join(json.dumps(e) + "\n" for e in events),
        headers={"content-type": "application/x-ndjson"},
    )


async def test_the_analysis_code_is_streamed_as_the_model_writes_it():
    asked = []

    def handler(request):
        body = json.loads(request.content)
        asked.append(body)
        return _ndjson(
            {"event": "code", "reset": True},
            {"event": "code", "text": "result_df = "},
            {"event": "code", "text": "df  # key-123"},
            {"event": "result", "data": {"status": "ok", "rows": ROWS, "row_count": 2}},
        )

    code: list = []
    answer = await formulator.ask(
        _state(handler), MODEL, _table(), "Which class?", on_code=code.append
    )
    assert asked[0]["stream"] is True
    assert code == [None, "result_df = ", "df  # [key]"]
    assert answer["status"] == "ok" and answer["rows"] == ROWS


async def test_a_stream_that_ends_without_an_answer_is_an_error():
    def handler(request):
        return _ndjson({"event": "code", "text": "result_df ="})

    answer = await formulator.ask(
        _state(handler), MODEL, _table(), "Which class?", on_code=lambda _piece: None
    )
    assert answer["status"] == "error" and "stopped" in answer["message"]
