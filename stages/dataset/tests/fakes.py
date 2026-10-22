"""A scripted model client: it answers by the kind of prompt it gets and keeps every prompt."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from logos_engine import (
    MemoryLogStore,
    Reply,
    StandaloneHost,
    TokenBudget,
    ToolCall,
    Usage,
    UsageMeter,
)

SOURCES = {
    "complete the data card of a research dataset": "describe",
    "dataset-level fields": "dataset",
    "propose research questions": "propose",
}


@dataclass
class Call:
    kind: str  # describe | dataset | propose
    repair: bool
    n: int  # how many calls of this kind and repair-ness came before
    messages: list[dict[str, Any]]

    @property
    def user(self) -> str:
        return next(m["content"] for m in self.messages if m["role"] == "user")

    @property
    def variables(self) -> list[dict[str, Any]]:
        return json.loads(self.user.split("Variables:\n", 1)[1])

    @property
    def names(self) -> list[str]:
        return [v["name"] for v in self.variables]


Handler = Callable[[Call], "dict[str, Any] | Exception"]


def case_params(
    problem: str | None = None,
    *,
    kind: str = "explore_dataset",
    intent: str = "Find which questions this dataset can answer",
    context: str = "",
    domains: tuple[str, ...] = (),
    clarifications: tuple[tuple[str, str], ...] = (),
) -> dict[str, Any]:
    """``inputs.params`` holding a draft research case, as the Platform sends it."""
    case: dict[str, Any] = {
        "intent": {"kind": kind, "text": intent},
        "context": context,
        "domains": list(domains),
        "clarifications": [{"question": q, "answer": a} for q, a in clarifications],
        "dataset_version_id": "dv-1",
    }
    if problem:
        case["problem"] = {"text": problem, "source": "researcher"}
    return {"case": case}


def default_describe(call: Call) -> dict[str, Any]:
    return {
        "variables": [
            {"name": v["name"], "description": f"What {v['name']} holds", "concept": "a concept"}
            for v in call.variables
        ]
    }


def default_dataset(call: Call) -> dict[str, Any]:
    return {"unit_of_observation": "one survey respondent"}


def default_propose(call: Call) -> dict[str, Any]:
    objective = "No objective was given" not in call.user
    questions = [
        {
            "id": "Q1",
            "text": "Does job satisfaction differ by remote work?",
            "family": "difference",
            "outcome": ["JobSat"],
            "predictors": ["RemoteWork"],
            "rationale": "It shows whether working remotely goes with satisfaction.",
            "matches_objective": False,
        },
        {
            "id": "Q2",
            "text": "Is job satisfaction associated with years of coding?",
            "family": "association",
            "outcome": ["JobSat"],
            "predictors": ["YearsCode"],
            "rationale": "It shows whether experience goes with satisfaction.",
            "matches_objective": True,
        },
        {
            "id": "Q3",
            "text": "Does job satisfaction relate to the free comment?",
            "family": "association",
            "outcome": ["JobSat"],
            "predictors": ["Comment"],
            "rationale": "It shows whether the comment goes with satisfaction.",
            "matches_objective": False,
        },
    ]
    reply: dict[str, Any] = {"questions": questions}
    if objective:
        reply["unmeasured"] = ["salary"]
    return reply


class ScriptedLLM:
    """Both the client factory the engine calls and the client it returns."""

    def __init__(self, **handlers: Handler):
        self.handlers: dict[str, Handler] = {
            "describe": default_describe,
            "dataset": default_dataset,
            "propose": default_propose,
            **handlers,
        }
        self.calls: list[Call] = []
        self.usage = None

    def __call__(self, role, config, usage, settings=None):
        self.usage = usage
        return self

    def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], **_: Any
    ) -> Reply:
        system = messages[0]["content"]
        kind = next(k for phrase, k in SOURCES.items() if phrase in system)
        repair = messages[-1]["role"] == "tool"  # the rejection of the earlier answer
        n = sum(c.kind == kind and c.repair == repair for c in self.calls)
        call = Call(kind, repair, n, [dict(m) for m in messages])
        self.calls.append(call)
        result = self.handlers[kind](call)
        if isinstance(result, Exception):
            raise result
        body = result if isinstance(result, str) else json.dumps(result)
        return Reply(
            tool_calls=(ToolCall("call-1", "submit", body),),
            usage=Usage(10, 5),
        )

    def of(self, kind: str) -> list[Call]:
        return [c for c in self.calls if c.kind == kind]

    def prompts(self) -> str:
        """Everything any call was sent."""
        return "\n".join(m["content"] for c in self.calls for m in c.messages)


class Host(StandaloneHost):
    """What a step needs of its context to make a call; ``logs`` keeps the call logs (replay)."""

    def __init__(self, llm: Any, settings: Any = None, logs: Any = None):
        budget = TokenBudget(10**9, name="stage")
        super().__init__(
            llm,
            budget=budget,
            usage=UsageMeter(budget=budget),
            engine_key="dataset",
            logs=logs or MemoryLogStore(),
        )
        self.settings = settings

    def llm(self, role: str) -> Any:
        return self.llm_tools(role)


def host(llm: Any, settings: Any = None, logs: Any = None) -> Host:
    return Host(llm, settings, logs)
