import json
from types import SimpleNamespace

import httpx
import pytest

from management.core.errors import APIError
from management.core.logging import JsonFormatter
from management.core.responses import request_id_context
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
    content += frame({}, "stop") if terminal == "stop" else "data: [DONE]\r\n\r\n"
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
