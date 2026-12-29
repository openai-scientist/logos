"""What a request spent on the model is counted over all its calls and told to the caller."""

from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

import app

REQUEST = {
    "table": [{"a": 1}],
    "table_name": "data",
    "question": "How many?",
    "gateway_base": "http://gateway/v1",
    "lease": "key",
    "model": "m",
}


def _usage(prompt, completion):
    return SimpleNamespace(prompt_tokens=prompt, completion_tokens=completion)


class Provider:
    """A client whose calls cost 10 tokens in and 2 out, streamed or not."""

    def __init__(self, *_args):
        self.asked = []

    def get_completion(self, messages, stream=False, **kwargs):
        self.asked.append(kwargs)
        if not stream:
            return SimpleNamespace(usage=_usage(10, 2))
        delta = SimpleNamespace(content="text")
        return iter(
            [
                SimpleNamespace(choices=[SimpleNamespace(index=0, delta=delta)]),
                SimpleNamespace(choices=[], usage=_usage(10, 2)),
            ]
        )


def _client(usage):
    with patch("data_formulator.agents.client_utils.Client", Provider):
        return app._model_client(SimpleNamespace(**REQUEST), usage)


def test_whole_and_streamed_answers_are_counted():
    usage = app._Usage()
    client = _client(usage)
    client.get_completion(messages=[])
    assert len(list(client.get_completion(messages=[], stream=True))) == 1  # text pieces only
    assert usage.totals() == {"input_tokens": 20, "output_tokens": 4}


def test_an_answer_without_usage_counts_nothing():
    usage = app._Usage()
    usage.add(None)
    usage.add({"prompt_tokens": None, "completion_tokens": 3})
    assert usage.totals() == {"input_tokens": 0, "output_tokens": 3}


def test_a_failed_question_still_says_what_it_spent():
    def failing(_req, _root, _on_text, usage):
        usage.add(_usage(10, 2))
        raise RuntimeError("the model stopped")

    with patch.object(app, "_run_agent", failing):
        answer = TestClient(app.app).post("/explore", json=REQUEST).json()
    assert answer["status"] == "error"
    assert answer["usage"] == {"input_tokens": 10, "output_tokens": 2}


def test_a_report_tells_its_spending_as_it_goes():
    def report(_req, state):
        state["usage"].add(_usage(10, 2))
        yield '{"type": "progress"}\n'
        state["usage"].add(_usage(5, 1))
        yield '{"type": "final", "status": "ok"}\n'

    with (
        patch.object(app, "_analyze", report),
        TestClient(app.app).stream("POST", "/analyze", json=REQUEST) as answer,
    ):
        lines = [line for line in answer.iter_lines() if '"usage"' in line]
    assert lines == [
        '{"type": "usage", "input_tokens": 10, "output_tokens": 2}',
        '{"type": "usage", "input_tokens": 15, "output_tokens": 3}',
    ]
