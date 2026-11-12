"""The PI writes the harness's span events, so ``timing.summarize`` measures a consultation."""

import contextlib
import json

from logos_engine.harness.timing import summarize

from logos_oversight.agent import AgentLimit, pi_tool, run_consultation_agent
from logos_oversight.host import ConsultationHost
from tests.helpers import ScriptedLLM, call, job_meter

SCHEMA = {"type": "object", "properties": {"q": {"type": "string"}}}


def _events(folder) -> list[dict]:
    text = (folder / "events.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines()]


def _spans(folder) -> list[dict]:
    return [e["payload"] for e in _events(folder) if e["type"] == "oversight.span"]


async def _run(folder, replies, *, max_steps=10, fail_tool=False):
    from logos_engine import Finish

    meter = job_meter()
    llm = ScriptedLLM(replies, role="lead", meter=meter)

    async def read(args):
        if fail_tool:
            raise RuntimeError("no")
        return "read"

    finish = Finish(
        schema=dict,  # type: ignore[arg-type]
        check=lambda output, trace: [],
        validate=lambda args, trace: (args, []),
        parameters=SCHEMA,
    )
    return await run_consultation_agent(
        llm,
        system="s",
        user="u",
        tools=[pi_tool("read", "r", SCHEMA, read)],
        finish=finish,
        finish_name="finish",
        finish_summary=lambda args: "finished",
        actor="pi",
        trace=[],
        meter=meter,
        max_steps=max_steps,
        token_cap=600_000,
        events=ConsultationHost(folder),
    )


async def test_every_event_of_the_consultation_has_a_time(tmp_path):
    await _run(tmp_path, [call("read", q="a"), call("finish", q="done")])
    events = _events(tmp_path)
    assert events and all(isinstance(e.get("ts"), str) for e in events)


async def test_a_consultation_emits_a_span_for_each_model_call_tool_call_and_the_task(tmp_path):
    await _run(tmp_path, [call("read", q="a"), call("finish", q="done")])
    spans = _spans(tmp_path)
    kinds = [(s["kind"], s["name"]) for s in spans]
    assert kinds.count(("call", "pi")) == 2
    assert ("tool", "read") in kinds and ("tool", "finish") in kinds
    assert kinds[-1] == ("agent_task", "pi")
    assert all(isinstance(s["ms"], int) and s["ms"] >= 0 and s["result"] for s in spans)
    task = spans[-1]
    assert task["result"] == "accepted"
    assert all(s["parent"] == task["id"] for s in spans[:-1])


async def test_a_failed_tool_call_is_a_rejected_span(tmp_path):
    await _run(tmp_path, [call("read", q="a"), call("finish", q="done")], fail_tool=True)
    assert [s["result"] for s in _spans(tmp_path) if s["name"] == "read"] == ["rejected"]


async def test_a_task_that_runs_out_of_steps_ends_its_span_as_rejected(tmp_path):
    with contextlib.suppress(AgentLimit):
        await _run(tmp_path, [call("read", q="a")] * 3, max_steps=2)
    assert _spans(tmp_path)[-1]["result"] == "rejected"  # no answer was accepted


async def test_the_timing_reader_measures_a_consultation_from_its_events(tmp_path):
    await _run(tmp_path, [call("read", q="a"), call("finish", q="done")])
    timing = summarize(_events(tmp_path))
    assert timing.spans == len(_spans(tmp_path))
    assert {"call", "tool", "agent_task"} <= set(timing.by_kind)
    assert timing.by_kind["call"]["count"] == 2
