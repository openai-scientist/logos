"""The oversight agents run on the engine's ``run_agent``; these tests pin the oversight mapping."""

import json

from logos_engine import Finish

from logos_oversight.agent import AgentLimit, ToolError, pi_tool, run_consultation_agent
from logos_oversight.llm import LLMError
from tests.helpers import ScriptedLLM, call, job_meter, say

SCHEMA = {"type": "object", "properties": {"q": {"type": "string"}}}


def _tools(runs: list):
    async def read(args):
        runs.append(("read", args))
        return "x" * 20_000 if args.get("big") else f"read {args.get('q')}"

    async def note(args):
        runs.append(("note", args))
        return "noted"

    return [
        pi_tool("read", "r", SCHEMA, read),
        pi_tool("note", "n", SCHEMA, note, mutates=True),
    ]


def _finish(validate=None) -> Finish:
    def default(args, trace):
        if args.get("bad"):
            return None, ["decision rejected: it is bad"]
        return args, []

    return Finish(
        schema=dict,  # type: ignore[arg-type] # a raw schema is sent; validate replaces the model
        check=lambda output, trace: [],
        validate=validate or default,
        parameters=SCHEMA,
    )


async def _run(replies, *, max_steps=10, token_cap=600_000, tools=None, llm=None, finish=None):
    meter = job_meter()
    llm = llm or ScriptedLLM(replies, role="lead", meter=meter)
    runs, trace = [], []
    try:
        result = await run_consultation_agent(
            llm,
            system="s",
            user="u",
            tools=tools if tools is not None else _tools(runs),
            finish=finish or _finish(),
            finish_name="finish",
            finish_summary=lambda args: f"finished {args.get('q')}",
            actor="pi",
            trace=trace,
            meter=meter,
            max_steps=max_steps,
            token_cap=token_cap,
        )
    except (AgentLimit, LLMError) as exc:
        result = exc
    return llm, runs, trace, result, meter


async def test_token_cap_is_checked_after_a_reply():
    # Each call is 110 tokens; the cap falls inside the first reply.
    llm, runs, _, result, _ = await _run([call("read", q="a"), call("finish")], token_cap=50)
    assert isinstance(result, AgentLimit) and result.code == "token_limit"
    assert runs == [] and len(llm.calls) == 1


async def test_a_terminal_call_is_accepted_past_the_cap():
    _, _, _, result, _ = await _run([call("finish", q="done")], token_cap=50)
    assert result == {"q": "done"}


async def test_final_turn_offers_only_the_terminal_tool():
    llm, _, _, result, _ = await _run(
        [call("read", q="a"), call("read", q="b"), call("finish", q="z")], max_steps=3
    )
    assert result == {"q": "z"}
    assert llm.tool_names[0] == ["read", "note", "finish"] and llm.choices[0] is None
    assert llm.tool_names[2] == ["finish"]
    assert llm.choices[2] == {"type": "function", "function": {"name": "finish"}}
    assert "call finish now" in llm.calls[2][-1]["content"]


async def test_the_budget_forces_a_final_turn_before_the_cap():
    # The projected prompt plus a full reply no longer fits the cap on the first call.
    llm, _, _, result, _ = await _run([call("finish", q="z")], token_cap=3000)
    assert result == {"q": "z"} and llm.tool_names[0] == ["finish"]


async def test_identical_call_is_answered_with_a_pointer():
    llm, runs, trace, result, _ = await _run(
        [call("read", q="a"), call("read", q="a"), call("finish", q="z")]
    )
    assert result == {"q": "z"} and runs == [("read", {"q": "a"})]
    assert json.loads(llm.observations()[1]) == {
        "repeated": "same call as turn 1; its result is above"
    }
    assert trace[1].summary == "read repeated"


async def test_a_note_makes_earlier_reads_fresh_again():
    _, runs, _, _, _ = await _run(
        [call("read", q="a"), call("note", q="n"), call("read", q="a"), call("finish")]
    )
    assert [r[0] for r in runs] == ["read", "note", "read"]


async def test_a_failed_call_may_be_retried_identically():
    async def boom(args):
        raise RuntimeError("down")

    tools = [pi_tool("read", "r", SCHEMA, boom)]
    llm, _, _, _, _ = await _run(
        [call("read", q="a"), call("read", q="a"), say("x")], max_steps=3, tools=tools
    )
    assert all(o.startswith("error: read failed") for o in llm.observations())


async def test_a_tool_error_is_an_error_observation_and_a_failed_trace_line():
    async def refuse(args):
        raise ToolError("not allowed")

    tools = [pi_tool("read", "r", SCHEMA, refuse)]
    llm, _, trace, _, _ = await _run([call("read"), call("finish", q="z")], tools=tools)
    assert llm.observations() == ["error: not allowed"]
    assert trace[0].summary == "read failed: not allowed"
    assert trace[1].summary == "finished z"


async def test_an_unknown_tool_is_an_error_observation():
    llm, _, trace, _, _ = await _run([call("nope"), call("finish", q="z")])
    assert llm.observations() == ["error: unknown tool 'nope'"]
    assert trace[0].summary == "nope failed: unknown tool 'nope'"


async def test_a_rejected_finish_returns_its_problems_and_may_be_retried():
    llm, _, trace, result, _ = await _run([call("finish", bad=True), call("finish", q="ok")])
    assert result == {"q": "ok"}
    assert llm.observations() == ["error: decision rejected: it is bad"]
    assert trace[0].summary == "finish failed: decision rejected: it is bad"


async def test_an_async_finish_check_is_awaited():
    async def validate(args, trace):
        return args, []

    _, _, _, result, _ = await _run([call("finish", q="z")], finish=_finish(validate))
    assert result == {"q": "z"}


async def test_a_long_observation_is_capped():
    llm, _, _, _, _ = await _run([call("read", big=True), call("finish")])
    assert len(llm.observations()[0]) < 12_100 and "truncated" in llm.observations()[0]


async def test_step_limit_when_the_terminal_tool_is_never_called():
    _, _, _, result, _ = await _run([say("hm")] * 3, max_steps=3)
    assert isinstance(result, AgentLimit) and result.code == "step_limit"


async def test_usage_goes_to_the_meter_under_the_llm_role():
    _, _, _, _, meter = await _run([call("finish", q="z")])
    assert list(meter.usage) == ["lead"]
    assert (meter.usage["lead"].input_tokens, meter.usage["lead"].output_tokens) == (100, 10)


async def test_an_llm_failure_is_an_llm_error():
    class Down:
        role, max_tokens = "lead", 4096

        async def complete(self, messages, tools, *, tool_choice=None):
            raise LLMError("HTTP 503")

    _, _, _, result, _ = await _run([], llm=Down())
    assert isinstance(result, LLMError) and "HTTP 503" in str(result)


async def test_the_same_rejected_answer_three_times_ends_with_the_problem_in_the_message():
    _, _, _, result, _ = await _run([call("finish", q="z", bad=True)] * 3)
    assert isinstance(result, AgentLimit) and result.code == "step_limit"
    assert "decision rejected: it is bad" in str(result)


async def test_a_provider_failure_charges_the_failed_attempts_once():
    attempts = (
        {"tokens": 7, "usage_bound": "max_tokens", "tokens_in": None, "tokens_out": None},
        {"tokens": 5, "usage_bound": None, "tokens_in": 3, "tokens_out": 2},
    )

    class Failing:
        role, max_tokens = "lead", 4096

        async def complete(self, messages, tools, **kwargs):
            err = LLMError("HTTP 503")
            err.attempts = attempts
            raise err

    _, _, _, result, meter = await _run([], llm=Failing())
    assert isinstance(result, LLMError) and "HTTP 503" in str(result)
    assert meter.total == 12 and meter.budget.used == 12
