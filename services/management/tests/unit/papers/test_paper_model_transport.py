import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest

from management.core.errors import APIError
from management.core.logging import JsonFormatter
from management.core.responses import request_id_context
from management.explore import paper_answers
from management.explore.paper_answers import complete

STATE = SimpleNamespace(settings=SimpleNamespace(explorer_timeout_seconds=180))
MODEL = SimpleNamespace(base_url="http://model.test/v1", api_key="secret-key", model="saved-model")
PROMPT = "private research question"


class Stream(httpx.AsyncByteStream):
    def __init__(self, chunks, *, tail=None):
        self.chunks, self.tail, self.closed = chunks, tail, False

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk
        if self.tail is not None:
            raise self.tail

    async def aclose(self):
        self.closed = True


def client(monkeypatch, handler):
    original = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: original(transport=httpx.MockTransport(handler), **kwargs),
    )


@pytest.mark.parametrize("terminal", ["stop", "done"])
async def test_completion_streams_incrementally_and_closes_without_waiting_for_eof(
    monkeypatch, terminal
):
    def frame(delta, reason=None):
        return (
            "data: "
            + json.dumps(
                {"choices": [{"index": 0, "delta": delta, "finish_reason": reason}]},
                ensure_ascii=False,
            )
            + "\r\n\r\n"
        )

    content = ": heartbeat\r\n\r\ndata:\r\n\r\n" + frame({"role": "assistant"})
    content += frame({"reasoning_content": "Do not return reasoning"})
    content += frame({"content": "Été "}) + frame({"content": "[1]."})
    # the usage comes after the answer is complete, and nothing after it is waited for
    usage = 'data: {"choices":[],"usage":{"prompt_tokens":9,"completion_tokens":4}}\r\n\r\n'
    content += frame({}, "stop") + usage if terminal == "stop" else "data: [DONE]\r\n\r\n"
    encoded = content.encode()
    body = Stream(
        [encoded[i : i + 3] for i in range(0, len(encoded), 3)],
        tail=AssertionError("A completed answer must not wait for the provider to close"),
    )

    def handler(request):
        payload = json.loads(request.content)
        assert payload == {
            "model": MODEL.model,
            "stream": True,
            "stream_options": {"include_usage": True},
            "messages": [
                {"role": "system", "content": "system"},
                {"role": "user", "content": PROMPT},
            ],
        }
        assert request.headers["authorization"] == "Bearer " + MODEL.api_key
        assert request.extensions["timeout"]["read"] == 180
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=body)

    client(monkeypatch, handler)
    assert await complete(STATE, MODEL, "system", PROMPT) == "Été [1]."
    assert body.closed


async def test_completion_accepts_provider_json_fallback(monkeypatch):
    client(
        monkeypatch,
        lambda request: httpx.Response(
            200, json={"choices": [{"message": {"content": " Answer [1]. "}}]}
        ),
    )
    assert await complete(STATE, MODEL, "system", PROMPT) == "Answer [1]."


async def test_papers_low_effort_falls_back_on_unsupported_endpoint(monkeypatch):
    calls = []

    def handler(request):
        body = json.loads(request.content)
        calls.append(body)
        if "reasoning_effort" in body:
            return httpx.Response(400)
        return httpx.Response(200, json={"choices": [{"message": {"content": "Answer"}}]})

    client(monkeypatch, handler)
    model = SimpleNamespace(base_url="https://9router.test/v1", api_key="secret", model="cx/test")
    token = paper_answers._paper_effort.set(True)
    try:
        assert await complete(STATE, model, "system", PROMPT) == "Answer"
    finally:
        paper_answers._paper_effort.reset(token)
    assert calls[0]["reasoning_effort"] == "low"
    assert "reasoning_effort" not in calls[1]
    calls.clear()
    await complete(STATE, model, "system", PROMPT)
    assert "reasoning_effort" not in calls[0]


@pytest.mark.parametrize(
    "payload",
    [
        'data: {"choices":[{"delta":{"content":"Partial [1]."}}]}\n\n',
        'data: {"choices":[{"delta":{"content":"Partial"},"finish_reason":"length"}]}\n\n',
        'data: {"error":{"message":"secret-key private research question"}}\n\n',
        'data: {"choices":"invalid"}\n\n',
        'data: {"choices":[{"delta":{"content":null},"finish_reason":"stop"}]}\n\n',
        'data: {"choices":[{"delta":{"content":42}}]}\n\n',
        'data: {"choices":[{"delta":"invalid"}]}\n\n',
        "data: not-json\n\n",
        "data: [DONE]\n\n",
    ],
)
async def test_invalid_or_incomplete_stream_never_returns_partial_answer(
    monkeypatch, caplog, payload
):
    body = Stream([payload.encode()])
    client(
        monkeypatch,
        lambda request: httpx.Response(
            200, headers={"content-type": "text/event-stream"}, stream=body
        ),
    )
    with pytest.raises(APIError) as error:
        await complete(STATE, MODEL, "system", PROMPT)
    assert error.value.code == "PAPER_MODEL_ERROR"
    assert body.closed
    assert MODEL.api_key not in caplog.text and PROMPT not in caplog.text
    assert "Partial" not in error.value.message


@pytest.mark.parametrize("failure", ["proxy_timeout", "read_timeout"])
async def test_timeout_has_actionable_message_and_safe_correlated_metadata(
    monkeypatch, caplog, failure
):
    def handler(request):
        if failure == "read_timeout":
            raise httpx.ReadTimeout("secret-key private research question", request=request)
        return httpx.Response(
            524,
            headers={"cf-ray": "a68aa6137df626da-SIN"},
            text="secret-key private research question provider internals",
        )

    client(monkeypatch, handler)
    token = request_id_context.set("test-correlation-id")
    try:
        with pytest.raises(APIError) as error:
            await complete(STATE, MODEL, "system", PROMPT)
    finally:
        request_id_context.reset(token)
    assert error.value.code == "PAPER_MODEL_ERROR" and error.value.status_code == 502
    assert error.value.reason == "provider_timeout"
    assert "timed out" in error.value.message
    record = caplog.records[-1]
    assert record.upstream_status == (524 if failure == "proxy_timeout" else None)
    assert record.provider_trace == ("a68aa6137df626da-SIN" if failure == "proxy_timeout" else None)
    assert MODEL.api_key not in caplog.text and PROMPT not in caplog.text
    assert "provider internals" not in caplog.text
    emitted = json.loads(JsonFormatter().format(record))
    assert emitted["request_id"] == "test-correlation-id"
    assert f"upstream_status={record.upstream_status}" in emitted["message"]
    assert f"provider_trace={record.provider_trace}" in emitted["message"]


async def test_untrusted_provider_trace_is_not_logged(monkeypatch, caplog):
    client(
        monkeypatch,
        lambda request: httpx.Response(524, headers={"cf-ray": MODEL.api_key}),
    )
    with pytest.raises(APIError):
        await complete(STATE, MODEL, "system", PROMPT)
    assert caplog.records[-1].provider_trace is None
    assert MODEL.api_key not in caplog.text


@pytest.mark.parametrize("content", [None, 42, [], "", "  "])
async def test_json_fallback_never_turns_invalid_answer_into_a_string(monkeypatch, content):
    client(
        monkeypatch,
        lambda request: httpx.Response(200, json={"choices": [{"message": {"content": content}}]}),
    )
    with pytest.raises(APIError) as error:
        await complete(STATE, MODEL, "system", PROMPT)
    assert error.value.code == "PAPER_MODEL_ERROR"


async def test_stream_heartbeats_do_not_extend_the_configured_total_deadline(monkeypatch):
    class Heartbeats(Stream):
        async def __aiter__(self):
            while True:
                yield b": heartbeat\n\n"
                await asyncio.sleep(0.002)

    body = Heartbeats([])
    client(
        monkeypatch,
        lambda request: httpx.Response(
            200, headers={"content-type": "text/event-stream"}, stream=body
        ),
    )
    state = SimpleNamespace(settings=SimpleNamespace(explorer_timeout_seconds=0.01))
    with pytest.raises(APIError) as error:
        await complete(state, MODEL, "system", PROMPT)
    assert "timed out" in error.value.message
    assert body.closed


async def test_cancellation_closes_stream_and_does_not_return_a_partial_answer(monkeypatch):
    body = Stream(
        [b'data: {"choices":[{"delta":{"content":"Partial"}}]}\n\n'],
        tail=asyncio.CancelledError(),
    )
    client(
        monkeypatch,
        lambda request: httpx.Response(
            200, headers={"content-type": "text/event-stream"}, stream=body
        ),
    )
    with pytest.raises(asyncio.CancelledError):
        await complete(STATE, MODEL, "system", PROMPT)
    assert body.closed


@pytest.mark.parametrize(
    "tail, booked",
    [
        # reported after the answer was complete, as OpenAI does
        (
            'data: {"choices":[],"usage":{"prompt_tokens":40,"completion_tokens":7}}\n\n',
            {"input_tokens": 40, "output_tokens": 7},
        ),
        # not reported: about 4 characters a token
        ("", {"input_tokens": 3, "output_tokens": 2}),
    ],
)
async def test_what_an_answer_used_is_booked(monkeypatch, tail, booked):
    text = 'data: {"choices":[{"delta":{"content":"The score"},"finish_reason":"stop"}]}\n\n'

    def handler(request):
        assert json.loads(request.content)["stream_options"] == {"include_usage": True}
        return httpx.Response(
            200,
            text=text + tail + "data: [DONE]\n\n",
            headers={"content-type": "text/event-stream"},
        )

    seen = []

    async def book(_state, _model, usage):
        seen.append(usage)

    client(monkeypatch, handler)
    monkeypatch.setattr(paper_answers.formulator, "book", book)
    assert await complete(STATE, MODEL, "system", "prompt") == "The score"
    assert seen == [booked]
