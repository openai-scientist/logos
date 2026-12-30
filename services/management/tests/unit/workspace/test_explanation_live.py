"""A detailed explanation can be followed as the model writes it."""

import asyncio
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace
from uuid import uuid4

import httpx

from management.explore import explanations

DETAIL = {
    "language": "en",
    "result": "GBL averaged 80.",
    "method": [{"title": "Group", "detail": "By group.", "formula": None, "code_lines": None}],
    "why": "Scores differ.",
    "meaning": "GBL is higher.",
    "caveats": ["Small groups."],
}


async def test_a_reader_gets_the_text_so_far_then_each_change():
    writing = explanations.Live()
    writing.add('{"result": ')
    seen = []

    async def follow():
        async for change in writing.follow(keepalive=5):
            seen.append(change)

    reader = asyncio.create_task(follow())
    await asyncio.sleep(0)
    writing.add('"GBL')
    await asyncio.sleep(0)
    writing.add(None)  # the model starts again
    writing.add("{")
    await asyncio.sleep(0)
    writing.finish()
    await asyncio.wait_for(reader, 1)
    assert seen[0] == {"text": '{"result": '}
    assert {"text": '"GBL'} in seen
    assert seen[-2:] == [{"reset": True}, {"text": "{"}]


class _Session:
    def __init__(self, step):
        self.step = step

    async def get(self, _model, _id):
        return self.step

    async def commit(self):
        pass


async def test_the_job_streams_the_explanation_and_saves_it():
    lines = [
        {"event": "text", "text": '{"result": '},
        {"event": "text", "text": '"GBL averaged 80." key-1'},
        {"event": "result", "data": {"explanation_detail": DETAIL}},
    ]

    def handler(request):
        assert json.loads(request.content)["stream"] is True
        body = "".join(json.dumps(line) + "\n" for line in lines)
        return httpx.Response(200, text=body, headers={"content-type": "application/x-ndjson"})

    step = SimpleNamespace(explanation_detail=None, explanation_status="pending")

    @asynccontextmanager
    async def session():
        yield _Session(step)

    state = SimpleNamespace(
        settings=SimpleNamespace(explorer_url="http://explorer", explorer_timeout_seconds=5),
        explorer_transport=httpx.MockTransport(handler),
        session_factory=session,
    )
    step_id = uuid4()
    explanations.live[step_id] = explanations.Live()
    writing = explanations.live[step_id]
    await explanations.run(state, step_id, {"lease": "key-1", "question": "q"}, None)
    assert writing.text == '{"result": "GBL averaged 80." ' and writing.done
    assert step_id not in explanations.live
    assert (
        step.explanation_status == "ready"
        and step.explanation_detail["result"] == "GBL averaged 80."
    )
