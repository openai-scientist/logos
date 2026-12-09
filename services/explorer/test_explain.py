import json
from types import SimpleNamespace

import pytest

from app import ExplainRequest, _detail


class FakeClient:
    model = "test"

    def __init__(self, detail):
        self.detail = detail
        self.calls = []

    def get_completion(self, **kwargs):
        self.calls.append(kwargs)
        content = (
            '[CONCEPTS EXPLANATION]\n```json\n[{"field":"x","explanation":"x = a + b"}]\n```'
            if len(self.calls) == 1
            else json.dumps(self.detail)
        )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content, role="assistant"))]
        )


def test_detail_calls_agent_and_validates_and_strips_lease():
    client = FakeClient(
        {
            "language": "en",
            "result": "secret 2",
            "method": [],
            "why": "2",
            "meaning": "2",
            "caveats": [],
        }
    )
    req = ExplainRequest(
        question="Why?",
        code="x = a + b",
        rows=[{"x": 2}],
        row_count=1,
        columns=["x"],
        facts={"rows_read": 1, "part": "all", "hidden_columns": [], "tables": []},
        gateway_base="http://test",
        lease="secret",
        model="test",
    )
    detail = _detail(client, req)
    assert detail["result"] == " 2"
    assert len(client.calls) == 2
    assert "x = a + b" in client.calls[1]["messages"][1]["content"]
    assert "secret" not in client.calls[1]["messages"][1]["content"]


def test_detail_rejects_invalid_shape():
    client = FakeClient({"language": "en"})
    req = ExplainRequest(
        question="Why?",
        code="",
        rows=[],
        row_count=0,
        columns=[],
        facts={"rows_read": 0, "part": "all", "hidden_columns": [], "tables": []},
        gateway_base="http://test",
        lease="key",
        model="test",
    )
    with pytest.raises(ValueError):
        _detail(client, req)
