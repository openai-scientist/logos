"""How Data Formulator's streamed answer is read."""

import io
import json
from types import SimpleNamespace

import httpx
import pandas as pd

from management.workspace.data import formulator

MODEL = formulator.Model("http://gateway/v1", "key-123", "m")


def _table() -> formulator.Table:
    buffer = io.BytesIO()
    pd.DataFrame({"cls": [1, 1, 2], "alcohol": [13.0, 14.4, 12.3]}).to_parquet(buffer)
    return formulator.Table(buffer.getvalue(), 3, ["cls", "alcohol"], "all", False)


def _state(handler) -> SimpleNamespace:
    return SimpleNamespace(
        settings=SimpleNamespace(explorer_url="http://explorer", explorer_timeout_seconds=5),
        explorer_transport=httpx.MockTransport(handler),
    )


def _ndjson(*events: dict) -> httpx.Response:
    return httpx.Response(
        200,
        text="".join(json.dumps(e) + "\n" for e in events),
        headers={"content-type": "application/x-ndjson"},
    )


async def test_a_stream_that_ends_without_an_answer_is_an_error():
    def handler(request):
        return _ndjson({"event": "code", "text": "result_df ="})

    answer = await formulator.ask(
        _state(handler), MODEL, _table(), "Which class?", on_code=lambda _piece: None
    )
    assert answer["status"] == "error" and "stopped" in answer["message"]
