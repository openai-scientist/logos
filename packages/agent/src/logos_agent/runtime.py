"""The agent runtime: an OpenAI Agents SDK run whose every tool call passes the integrity rules.

The rules live here, in code around each tool, not in a prompt or a Skill:

1. Each tool declares its labels: ``reads_outcome``, ``changes_data``, ``decision``.
2. A ``reads_outcome`` tool is refused while the seal is undecided (the model gets the refusal);
   when it runs, the record gets one ``look``.
3. A ``changes_data`` or ``decision`` tool waits for the researcher: the run stops on the SDK's
   approval interruption and returns its state, and ``resume`` goes on from that state.
4. Every tool result passes ``Disclosure`` before the model sees it.
5. Every model turn and tool call goes into the record: name, arguments, hashes, tokens; never
   the content of a result.

The mode is recorded with each run; it does not yet change which calls wait, and rules 2 and 4
hold in every mode. The serialized state carries pending approvals: keep it on the server and
apply the researcher's decisions to it, never a client's copy.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

from agents import (
    Agent,
    FunctionTool,
    Model,
    ModelResponse,
    RunConfig,
    RunContextWrapper,
    RunHooks,
    Runner,
    RunState,
)
from agents.function_schema import function_schema
from agents.tool_context import ToolContext

from .ports import Disclosure, Record, SealState, Withheld
from .skills import load_skills

REFUSED_UNSEALED = (
    "refused: this tool reads the outcome and the seal is not decided yet; "
    "the seal must be decided before any look at the outcome"
)
REJECTED = "rejected: the researcher declined this call; it did not run"


class Mode(StrEnum):
    GUIDED = "guided"
    TOGETHER = "together"
    AUTO = "auto"


@dataclass(frozen=True)
class Labels:
    reads_outcome: bool
    changes_data: bool
    decision: bool

    def names(self) -> list[str]:
        return [k for k in ("reads_outcome", "changes_data", "decision") if getattr(self, k)]


@dataclass(frozen=True)
class ToolSpec:
    fn: Callable[..., Any]
    name: str
    labels: Labels
    words: frozenset[str] = frozenset()


def tool(
    *,
    reads_outcome: bool,
    changes_data: bool,
    decision: bool,
    words: Iterable[str] = (),
    name: str | None = None,
) -> Callable[[Callable[..., Any]], ToolSpec]:
    """Declare a function as an agent tool with its labels; every label must be stated.
    ``words`` are the strings its results may hold besides its call's arguments, such as the
    column names and level labels it may name."""

    def wrap(fn: Callable[..., Any]) -> ToolSpec:
        labels = Labels(reads_outcome, changes_data, decision)
        return ToolSpec(fn=fn, name=name or fn.__name__, labels=labels, words=frozenset(words))

    return wrap


def needs_approval(labels: Labels) -> bool:
    """A data change or a decision waits for the researcher, in every mode."""
    return labels.changes_data or labels.decision


@dataclass(frozen=True)
class Pending:
    call_id: str
    tool: str
    arguments: Any


@dataclass(frozen=True)
class Outcome:
    output: str | None
    pending: list[Pending] = field(default_factory=list)
    state: str | None = None  # the run to resume, when calls wait for the researcher


def digest(obj: Any) -> str:
    text = obj if isinstance(obj, str) else json.dumps(obj, sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _parsed(arguments: str | None) -> Any:
    try:
        return json.loads(arguments or "{}")
    except ValueError:
        return None


def _strings(node: Any) -> frozenset[str]:
    """Every string, and every object key, in ``node``."""
    if isinstance(node, str):
        return frozenset({node})
    if isinstance(node, dict):
        return frozenset().union(*(_strings(k) | _strings(v) for k, v in node.items()))
    if isinstance(node, list):
        return frozenset().union(*(_strings(v) for v in node))
    return frozenset()


def _model_name(model: Any) -> str:
    name = getattr(model, "model", None)
    return name if isinstance(name, str) else type(model).__name__


class _Ledger(RunHooks[Any]):
    def __init__(self, record: Record) -> None:
        self.record = record

    async def on_llm_end(
        self, context: RunContextWrapper[Any], agent: Agent[Any], response: ModelResponse
    ) -> None:
        output = [item.model_dump(mode="json") for item in response.output]
        self.record.append(
            {
                "kind": "model",
                "agent": agent.name,
                "model": _model_name(agent.model),
                "input_tokens": response.usage.input_tokens,
                "output_tokens": response.usage.output_tokens,
                "tool_calls": [
                    {"name": item["name"], "call_id": item["call_id"]}
                    for item in output
                    if item.get("type") == "function_call"
                ],
                "output_sha256": digest(output),
            }
        )


class Runtime:
    def __init__(
        self,
        *,
        model: Model,
        tools: Sequence[ToolSpec],
        instructions: str,
        record: Record,
        seal: SealState,
        disclosure: Disclosure,
        mode: Mode = Mode.TOGETHER,
        skills: Path | None = None,
        name: str = "logos",
    ) -> None:
        self.record = record
        self.seal = seal
        self.disclosure = disclosure
        self.mode = mode
        guidance = load_skills(skills) if skills is not None else ""
        self.agent: Agent[Any] = Agent(
            name=name,
            instructions="\n\n".join(p for p in (instructions, guidance) if p),
            tools=[self._guarded(spec) for spec in tools],
            model=model,
        )
        self._hooks = _Ledger(record)
        self._config = RunConfig(tracing_disabled=True)

    async def run(self, text: str, *, max_turns: int = 10) -> Outcome:
        self.record.append(
            {
                "kind": "run",
                "agent": self.agent.name,
                "mode": str(self.mode),
                "input_sha256": digest(text),
            }
        )
        return await self._go(text, max_turns)

    async def resume(
        self,
        state: str,
        *,
        approve: Iterable[str] = (),
        reject: Iterable[str] = (),
        max_turns: int = 10,
    ) -> Outcome:
        """Go on from a saved ``state`` with the researcher's decisions, by call id. A call left
        undecided waits again."""
        approve, reject = set(approve), set(reject)
        run_state = await RunState.from_string(self.agent, state)
        for item in run_state.get_interruptions():
            if item.call_id in approve:
                run_state.approve(item)
                self._decided(item.call_id, item.name, "approved")
            elif item.call_id in reject:
                run_state.reject(item, rejection_message=REJECTED)
                self._decided(item.call_id, item.name, "rejected")
        return await self._go(run_state, max_turns)

    async def _go(self, start: str | RunState[Any], max_turns: int) -> Outcome:
        try:
            result = await Runner.run(
                self.agent, start, hooks=self._hooks, run_config=self._config, max_turns=max_turns
            )
        except Exception as exc:
            self.record.append({"kind": "run_failed", "error": type(exc).__name__})
            raise
        if result.interruptions:
            pending = [
                Pending(item.call_id or "", item.name or "", _parsed(item.arguments))
                for item in result.interruptions
            ]
            for p in pending:
                self.record.append(
                    {"kind": "approval", "decision": "asked", "tool": p.tool, "call_id": p.call_id}
                )
            return Outcome(output=None, pending=pending, state=result.to_state().to_string())
        output = result.final_output
        return Outcome(output=None if output is None else str(output))

    def _decided(self, call_id: str | None, tool_name: str | None, decision: str) -> None:
        self.record.append(
            {"kind": "approval", "decision": decision, "tool": tool_name, "call_id": call_id}
        )

    def _guarded(self, spec: ToolSpec) -> FunctionTool:
        schema = function_schema(spec.fn, name_override=spec.name)
        labels = spec.labels

        async def ask_researcher(
            _ctx: RunContextWrapper[Any], _params: dict[str, Any], _id: str
        ) -> bool:
            return needs_approval(labels)

        async def invoke(ctx: ToolContext[Any], arguments: str) -> str:
            entry: dict[str, Any] = {
                "kind": "tool",
                "name": spec.name,
                "call_id": ctx.tool_call_id,
                "labels": labels.names(),
                "arguments": _parsed(arguments),
            }
            if labels.reads_outcome and not self.seal.decided():
                return self._sent(entry, "refused", REFUSED_UNSEALED)
            try:
                parsed = schema.params_pydantic_model.model_validate_json(arguments or "{}")
                args, kwargs = schema.to_call_args(parsed)
            except Exception as exc:
                return self._sent(
                    entry, "invalid_arguments", f"invalid arguments ({type(exc).__name__})"
                )
            if labels.reads_outcome:
                self.record.append(
                    {
                        "kind": "look",
                        "tool": spec.name,
                        "call_id": ctx.tool_call_id,
                        "arguments": entry["arguments"],
                    }
                )
            try:
                if inspect.iscoroutinefunction(spec.fn):
                    raw = await spec.fn(*args, **kwargs)
                else:
                    raw = await asyncio.to_thread(spec.fn, *args, **kwargs)
            except Exception as exc:
                # the message of an exception may quote data: only its type reaches the model
                return self._sent(entry, "failed", f"the tool failed ({type(exc).__name__})")
            # the model may echo its own validated arguments (a key the tool does not take is
            # dropped by the validation) and the words the tool declares
            allowed = spec.words | _strings(parsed.model_dump(mode="json"))
            try:
                entry["result_sha256"] = digest(raw)
                text = json.dumps(self.disclosure.check(raw, allowed=allowed), ensure_ascii=False)
            except Withheld as withheld:
                return self._sent(entry, "withheld", f"withheld: {withheld.reason}")
            except Exception as exc:
                # a result that cannot be hashed or checked is withheld, and the call still recorded
                entry.setdefault("result_sha256", None)
                return self._sent(
                    entry,
                    "withheld",
                    f"withheld: the result could not be checked ({type(exc).__name__})",
                )
            return self._sent(entry, "ran", text)

        return FunctionTool(
            name=spec.name,
            description=schema.description or "",
            params_json_schema=schema.params_json_schema,
            on_invoke_tool=invoke,
            strict_json_schema=True,
            needs_approval=ask_researcher,
        )

    def _sent(self, entry: dict[str, Any], status: str, text: str) -> str:
        self.record.append({**entry, "status": status, "sent_sha256": digest(text)})
        return text
