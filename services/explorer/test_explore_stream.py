import json
from types import SimpleNamespace

from fastapi.testclient import TestClient

import app

LEASE = "lease-secret-123"
REQUEST = {
    "table": [{"cls": 1, "alcohol": 13.0}],
    "table_name": "wine",
    "question": "Average alcohol by class",
    "gateway_base": "http://gateway/v1",
    "lease": LEASE,
    "model": "m",
}


def _chunk(text: str, index: int = 0):
    return SimpleNamespace(
        choices=[SimpleNamespace(index=index, delta=SimpleNamespace(content=text))]
    )


def test_a_completion_streams_its_pieces_and_still_returns_a_whole_response():
    calls = []

    class Client:
        def get_completion(self, messages=None, **kwargs):
            calls.append(kwargs)
            return iter([_chunk("```python\n"), _chunk("x", index=1), _chunk("df = 1\n```")])

    seen: list = []
    client = app._streamed(Client(), seen.append)
    response = client.get_completion(messages=[], timeout=5)
    assert calls == [{"timeout": 5, "stream": True}]
    assert seen == [None, "```python\n", "df = 1\n```"]  # None: a new completion begins
    assert response.choices[0].message.content == "```python\ndf = 1\n```"
    assert response.choices[0].message.role == "assistant"


def test_explore_streams_the_code_then_the_answer(monkeypatch):
    def run(req, root, on_text=None):
        assert req.stream is True and on_text is not None
        on_text(None)
        on_text("result_df = ")
        on_text(f"df  # {LEASE}")
        return {"status": "ok", "code": "result_df = df", "rows": [{"cls": 1}], "row_count": 1}

    monkeypatch.setattr(app, "_run_agent", run)
    response = TestClient(app.app).post("/explore", json={**REQUEST, "stream": True})
    assert response.headers["content-type"].startswith("application/x-ndjson")
    events = [json.loads(line) for line in response.text.splitlines()]
    assert events[:3] == [
        {"event": "code", "reset": True},
        {"event": "code", "text": "result_df = "},
        {"event": "code", "text": "df  # "},  # the lease never leaves
    ]
    assert events[-1]["event"] == "result" and events[-1]["data"]["code"] == "result_df = df"


def test_explore_without_stream_answers_as_before(monkeypatch):
    def run(req, root, on_text=None):
        assert on_text is None
        return {"status": "error", "message": f"bad key {LEASE}"}

    monkeypatch.setattr(app, "_run_agent", run)
    body = TestClient(app.app).post("/explore", json=REQUEST).json()
    assert body == {"status": "error", "message": "bad key [lease]"}
