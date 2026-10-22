"""The PI and its Critic run on the engine's one agent loop, ``logos_engine.run_agent``.

This module adapts the oversight service to it: a host object in place of the engine's
``RunContext``, tools that report errors as observations, a journal that fills the consultation
trace, and the mapping of the loop's result to the errors the consultation reports.
"""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from logos_contract import TraceStep
from logos_engine import (
    AgentLimits,
    BudgetExhausted,
    Finish,
    StageCapReached,
    TokenBudget,
    Tool,
    ToolCall,
    run_agent,
)
from logos_engine.agent import AgentObserver
from logos_engine.context import BudgetGuard

from logos_oversight.llm import ChatLLM, LLMError, Meter

OBSERVATION_LIMIT = 12_000


class ToolError(RuntimeError):
    """A tool could not do what was asked; the agent sees the message and may try again."""


class AgentLimit(RuntimeError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _first_line(args: dict[str, Any], observation: str) -> str:
    return observation.splitlines()[0][:160] if observation else ""


@dataclass(frozen=True)
class PiTool(Tool[Any]):
    """An engine tool whose ``fn`` returns the observation text and raises ``ToolError``."""

    fn: Callable[[dict[str, Any]], Awaitable[str]] = None  # type: ignore[assignment]
    #: One trace line from the arguments and observation; never full content.
    summarize: Callable[[dict[str, Any], str], str] = _first_line


def pi_tool(
    name: str,
    description: str,
    parameters: dict[str, Any],
    fn: Callable[[dict[str, Any]], Awaitable[str]],
    summarize: Callable[[dict[str, Any], str], str] = _first_line,
    *,
    mutates: bool = False,
) -> PiTool:
    async def run(_ctx: Any, args: dict[str, Any]) -> Any:
        # Raising (not returning an error) keeps a failed call out of the engine's call memo, so
        # the agent may retry it.
        try:
            return await fn(args)
        except ToolError:
            raise
        except Exception as exc:  # noqa: BLE001 - a bad argument must not end the consultation
            raise ToolError(f"{name} failed ({type(exc).__name__}: {exc})") from exc

    return PiTool(
        name,
        description,
        dict,
        run,
        parameters=parameters,
        mutates=mutates,
        fn=fn,
        summarize=summarize,
    )


class _Usage:
    """``run_agent`` charges ``add(engine_role, ...)``; the consultation meters by its own role."""

    def __init__(self, meter: Meter, role: str):
        self._meter, self._role = meter, role

    def add(
        self,
        _engine_role: str,
        tokens_in: int,
        tokens_out: int,
        cached_tokens: int = 0,
        *,
        to: TokenBudget | None = None,
    ) -> None:
        self._meter.add(self._role, tokens_in, tokens_out, cached_tokens, to=to)


class _Host:
    """What ``run_agent`` uses of the engine's RunContext, for a service outside an engine."""

    engine_key = "oversight"

    def __init__(self, llm: ChatLLM, meter: Meter):
        self._llm = BudgetGuard(llm, meter.budget)  # a call after the job budget ends is refused
        self.budget = meter.budget
        self.usage = _Usage(meter, llm.role)

    def llm_tools(self, role: str) -> Any:
        return self._llm

    def checkpoint(self) -> None:
        return None

    def emit(self, activity_type: str, payload: dict[str, Any], summary: str | None = None) -> None:
        return None


class _Journal(AgentObserver):
    """Writes the consultation trace and the observation text the agent sees."""

    def __init__(
        self,
        actor: str,
        trace: list[TraceStep],
        tools: list[PiTool],
        finish_name: str,
        finish_summary: Callable[[dict[str, Any]], str],
    ):
        self.actor, self.trace, self.finish_name = actor, trace, finish_name
        self.summaries = {t.name: t.summarize for t in tools}
        self.finish_summary = finish_summary

    def tool_result_text(self, call: ToolCall, result: Any) -> str | None:
        if isinstance(result, dict):
            if "error" in result:  # the engine names the exception type of a failed tool
                return "error: " + str(result["error"]).removeprefix("ToolError: ")
            if "problems" in result:  # the finish check rejected the answer
                return "error: " + "; ".join(result["problems"])
        return result if isinstance(result, str) else None

    def after_tool(
        self, turn: int, call: ToolCall, args: dict[str, Any], result: Any, ok: bool
    ) -> None:
        if not ok:
            text = (self.tool_result_text(call, result) or "").removeprefix("error: ")
            summary = f"{call.name} failed: {text}"
        elif isinstance(result, dict) and "repeated" in result:
            summary = f"{call.name} repeated"
        elif call.name == self.finish_name:
            summary = self.finish_summary(args)
        else:
            summary = self.summaries[call.name](args, result if isinstance(result, str) else "")
        self.trace.append(TraceStep(actor=self.actor, tool=call.name, summary=summary[:300]))


async def run_consultation_agent(
    llm: ChatLLM,
    *,
    system: str,
    user: str,
    tools: list[PiTool],
    finish: Finish[Any],
    finish_name: str,
    finish_summary: Callable[[dict[str, Any]], str],
    actor: str,
    trace: list[TraceStep],
    meter: Meter,
    max_steps: int,
    token_cap: int,
) -> Any:
    """Run one agent to its accepted answer. The agent's budget is a child of the job budget
    (``meter.budget``) capped at ``token_cap``. Raises ``AgentLimit`` (step_limit, token_limit) or
    ``LLMError``; the caller turns them into a failed consultation."""
    budget = meter.budget.child(actor, token_cap)
    try:
        result = await run_agent(
            _Host(llm, meter),  # type: ignore[arg-type] # the parts of RunContext run_agent uses
            actor,
            role="stage",
            system=system,
            task=user,
            tools=tools,
            finish=finish,
            limits=AgentLimits(
                max_turns=max_steps, max_tokens=token_cap, max_result_chars=OBSERVATION_LIMIT
            ),
            finish_name=finish_name,
            budget=budget,
            observer=_Journal(actor, trace, tools, finish_name, finish_summary),
        )
    except (BudgetExhausted, StageCapReached) as exc:  # the job budget ended before a call
        raise AgentLimit("token_limit", f"{actor}: {exc}") from exc
    match result.stopped:
        case "finished":
            return result.output
        case "tokens":
            raise AgentLimit(
                "token_limit", f"{actor} used up its token budget ({budget.limit} tokens)"
            )
        case "error":
            raise LLMError("; ".join(result.problems))
        case _:
            raise AgentLimit(
                "step_limit", f"{actor} did not call {finish_name} within {max_steps} steps"
            )


__all__ = [
    "OBSERVATION_LIMIT",
    "AgentLimit",
    "PiTool",
    "ToolError",
    "pi_tool",
    "run_consultation_agent",
]
