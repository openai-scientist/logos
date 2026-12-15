"""The fake model of ``--fake-model``: it streams as the agent's client reads it, walks its script
by the ids the conversation holds, and the run refuses a stack on any other model."""

import asyncio
import json

import pytest
from openai import AsyncOpenAI

from logos_eval.live import __main__ as cli
from logos_eval.live import fake_model
from logos_eval.live.monitor import Monitor
from logos_eval.live.platform import Live
from logos_eval.s1.key import BenchError
from logos_eval.s1.meter import Meter


def _tools(*names):
    return [{"type": "function", "function": {"name": n, "parameters": {}}} for n in names]


async def _ask(port: int, messages: list, tools: list, model: str = fake_model.MODEL):
    """One streamed request through the same client library the agent uses."""
    async with AsyncOpenAI(base_url=f"http://127.0.0.1:{port}/v1", api_key="none") as client:
        stream = await client.chat.completions.create(
            model=model, messages=messages, tools=tools, stream=True
        )
        name = arguments = text = ""
        call_id, usage = None, None
        async for chunk in stream:
            usage = chunk.usage or usage
            for choice in chunk.choices:
                text += choice.delta.content or ""
                for call in choice.delta.tool_calls or []:
                    call_id = call.id or call_id
                    name += call.function.name or ""
                    arguments += call.function.arguments or ""
    return call_id, name, arguments, text, usage


def _called(call_id: str) -> dict:
    call = {"id": call_id, "type": "function", "function": {"name": "x", "arguments": "{}"}}
    return {"role": "assistant", "tool_calls": [call]}


def test_the_script_is_walked_over_the_stream_and_ends_in_an_answer():
    script = fake_model.SCRIPTS[1]
    offered = _tools(*(name for name, _ in script if name != "exec_command"))
    with fake_model.serving(1, port=0) as server:
        port = server.server_address[1]
        messages = [{"role": "user", "content": "go"}]
        seen = []
        for _ in range(len(script) + 1):
            call_id, name, arguments, text, usage = asyncio.run(_ask(port, messages, offered))
            assert usage.prompt_tokens > 0
            if call_id is None:
                break
            assert json.loads(arguments) == dict(script)[name] or name == "data_findings"
            seen.append(name)
            messages.append(_called(call_id))
        critic = asyncio.run(
            _ask(port, messages[:1], _tools("critic_columns"), fake_model.CRITIC_MODEL)
        )
    # a tool the platform does not offer is passed over, every other one is called once in order
    assert seen == [name for name, _ in script if name != "exec_command"]
    assert text.strip() == fake_model.ANSWER
    assert critic[1] == "critic_columns"


def test_the_flags_are_read_beside_the_scenarios():
    assert cli.options(["1", "--fake-model", "--parallel", "3"]) == (["1"], True, 3)
    assert cli.options(["2..4"]) == (["2..4"], False, 1)
    with pytest.raises(BenchError):
        cli.options(["1", "--parallel"])


def test_a_stack_on_another_model_is_refused(monkeypatch):
    """What counts is the model the Platform saved, whatever its environment says."""
    fake = (
        f"stage|{fake_model.BASE_URL}|{fake_model.MODEL}\n"
        f"review|{fake_model.BASE_URL}|{fake_model.CRITIC_MODEL}\n"
    )
    monkeypatch.setattr(cli, "compose", lambda *words: fake)
    cli.require_fake_stack()
    for saved in ("", fake.replace(fake_model.CRITIC_MODEL, "a-paid-model")):
        monkeypatch.setattr(cli, "compose", lambda *words, saved=saved: saved)
        with pytest.raises(BenchError):
            cli.require_fake_stack()


def test_deadlocks_and_500s_of_the_logs_are_counted(monkeypatch):
    logs = 'db | ERROR:  deadlock detected\nmanagement | {"status_code": 500}\n'
    monkeypatch.setattr(cli, "compose", lambda *words: logs)
    assert cli.server_faults("now") == ["deadlock: 1", "lỗi 500: 1"]
    monkeypatch.setattr(cli, "compose", lambda *words: '{"status_code": 200}')
    assert cli.server_faults("now") == []


def test_the_ledger_counts_the_runs_no_turn_followed(tmp_path):
    """The critic runs inside the verification job: its usage is on the record, not in a turn."""
    usage = {"turn_id": "critic-run", "input_tokens": 7, "output_tokens": 3, "requests": 1}
    later = {**usage, "input_tokens": 9, "output_tokens": 4, "requests": 2}  # running totals
    records = [{"seq": i, "kind": "usage", "payload": p} for i, p in enumerate((usage, later), 1)]

    async def go():
        monitor = Monitor(tmp_path, 1, Meter(), out=lambda text: None)
        live = Live(None, monitor.meter, monitor, logs=str, tamper=lambda key, mode: None)
        live.workspaces = {"w": "w"}

        async def read(workspace):
            return records

        async def call(method, path, **body):
            return {"totals": {"input_tokens": 9, "output_tokens": 4}}

        live.records, live.call = read, call
        await live.closing_checks()
        return monitor.checks[-1]

    name, _, passed = asyncio.run(go())
    assert name == "sổ chi phí khớp sự kiện usage" and passed
