"""How Data Formulator's answer is read, once for every place that asks it: the explanation as the
model writes it and its length, an answer with no table, and an answer that is the table itself."""

import io
import json
from dataclasses import replace
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pandas as pd
import pytest

from management.workspace.data import formulator

MODEL = formulator.Model("http://gateway/v1", "key-123", "m", uuid4(), uuid4())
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


@pytest.mark.parametrize("columns, status", [([], "error"), (["cls"], "ok")])
async def test_an_answer_with_no_table_is_an_error_and_an_empty_filter_is_not(columns, status):
    reply = {"status": "ok", "rows": [], "row_count": 0, "columns": columns}
    answer = await formulator.ask(
        _state(lambda _request: httpx.Response(200, json=reply)), MODEL, _table(), "missing?"
    )
    assert answer["status"] == status
    if status == "error":
        assert "name the columns to use" in answer["message"] and "alcohol" in answer["message"]
        assert "14.4" not in answer["message"]  # names only, never a value


@pytest.mark.parametrize(
    "row_count, columns, is_the_table",
    [
        (3, ["cls", "alcohol"], True),  # a copy, or the same rows sorted
        (3, ["alcohol"], True),  # a subset of the columns
        (2, ["cls", "alcohol"], False),  # the first rows or a filter
        (2, ["cls", "size"], False),  # a grouping
        (3, ["cls", "alcohol", "double"], False),  # a new column
    ],
)
def test_an_answer_is_the_table_itself_when_it_has_every_row_and_no_new_column(
    row_count, columns, is_the_table
):
    assert formulator.passes_through(_table(), row_count, columns) is is_the_table


async def test_a_long_explanation_is_cut_at_a_line_and_keeps_its_bullets():
    lead = "Students have the highest rate, 28.7%."
    bullets = [f"- Group {i}: {'x' * 150}" for i in range(6)]
    written = {
        "\n\n".join([lead, *bullets]): "\n".join([lead, *bullets[:3]]),
        "word " * 400: ("word " * 400)[:600],  # one line longer than the limit
    }
    for text, shown in written.items():
        reply = {"status": "ok", "rows": ROWS, "row_count": 2, "explanation": text}
        answer = await formulator.ask(
            _state(lambda _request, reply=reply: httpx.Response(200, json=reply)),
            MODEL,
            _table(),
            "Which class?",
        )
        assert answer["explanation"].strip() == shown.strip()


async def test_an_answer_over_a_part_of_the_rows_is_told_so():
    asked = []

    def handler(request):
        asked.append(json.loads(request.content)["question"])
        if request.url.path == "/explore":
            return httpx.Response(200, json={"status": "ok", "rows": ROWS, "row_count": 2})
        return _sse("Among the 3 of 4 rows read, 2.")

    part = replace(_table(), part="exploration", whole=4)
    answer = await formulator.ask(
        _state(handler), MODEL, part, "How many?", name="wine", on_text=lambda _piece: None
    )
    assert len(asked) == 2 and all("3 of the 4 rows of wine" in text for text in asked)
    assert answer["question"] == "How many?"
    assert formulator.scoped("How many?", [("wine", _table())]) == "How many?"
