"""The oversight agents run on the engine's ``run_agent``; these tests pin the oversight mapping."""


from logos_engine import Finish

from logos_oversight.agent import AgentLimit, pi_tool, run_consultation_agent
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


async def test_step_limit_when_the_terminal_tool_is_never_called():
    _, _, _, result, _ = await _run([say("hm")] * 3, max_steps=3)
    assert isinstance(result, AgentLimit) and result.code == "step_limit"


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
