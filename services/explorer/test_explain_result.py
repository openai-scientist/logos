import json

import httpx
from fastapi.testclient import TestClient

import app

LEASE = "lease-secret-123"
REQUEST = {
    "question": "Which class has the most alcohol?",
    "refined_goal": {"display_instruction": "Average alcohol by class"},
    "rows": [{"cls": 1, "alcohol": 13.7}, {"cls": 2, "alcohol": 12.3}],
    "gateway_base": "http://gateway/v1",
    "lease": LEASE,
    "model": "m",
}


def _events(text: str) -> list[tuple[str, dict]]:
    events = []
    for frame in text.strip().split("\n\n"):
        lines = frame.splitlines()
        name = lines[0].removeprefix("event: ") if lines[0].startswith("event:") else "message"
        events.append((name, json.loads(lines[-1].removeprefix("data: "))))
    return events


def _gateway(monkeypatch, handler):
    real = httpx.Client

    def client(**kwargs):
        return real(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(app.httpx, "Client", client)


def test_the_explanation_streams_as_the_model_writes_it(monkeypatch):
    seen = {}

    def handler(request):
        seen.update(json.loads(request.content))
        seen["auth"] = request.headers["authorization"]
        body = "".join(
            f"data: {json.dumps({'choices': [{'index': 0, 'delta': {'content': piece}}]})}\n\n"
            for piece in ("Class 1 ", "leads", f" {LEASE}")
        )
        return httpx.Response(
            200, text=body + "data: [DONE]\n\n", headers={"content-type": "text/event-stream"}
        )

    _gateway(monkeypatch, handler)
    response = TestClient(app.app).post("/explain-result", json=REQUEST)
    assert response.headers["content-type"].startswith("text/event-stream")
    assert "no-transform" in response.headers["cache-control"]
    events = _events(response.text)
    assert [name for name, _ in events] == ["message", "message", "message"]
    assert "".join(data["text"] for _, data in events) == "Class 1 leads "  # the lease is dropped
    assert seen["stream"] is True and seen["auth"] == f"Bearer {LEASE}"
    assert seen["messages"][0]["content"] == app.EXPLAIN_SYSTEM
    assert "Which class has the most alcohol?" in seen["messages"][1]["content"]


def test_a_failed_explanation_ends_with_an_error_event(monkeypatch):
    _gateway(monkeypatch, lambda request: httpx.Response(500, json={"error": "boom"}))
    response = TestClient(app.app).post("/explain-result", json=REQUEST)
    assert _events(response.text) == [("error", {"code": "EXPLANATION_FAILED"})]
    assert LEASE not in response.text


def test_no_rows_no_explanation(monkeypatch):
    _gateway(monkeypatch, lambda request: (_ for _ in ()).throw(AssertionError("no call")))
    response = TestClient(app.app).post("/explain-result", json={**REQUEST, "rows": []})
    assert response.status_code == 200 and response.text == ""
