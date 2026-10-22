"""Bounded schema submissions with the same conservative usage policy as specialists.

A structured call has no tools, so it is one ``logos_engine.structured.ask`` and at most one
repair, not an agent loop.
"""

import hashlib
import inspect
import json

from logos_engine import OpenAIClient, ProviderUnavailable, Reply
from logos_engine.structured import BadReply, CallFailed, ask, repair_messages
from pydantic import ValidationError

from logos_experiment_design.agents.prompts import prompt
from logos_experiment_design.agents.tools import _attempts_of, journal_attempts
from logos_experiment_design.config import RunConfig
from logos_experiment_design.contracts import Record, WorkflowError
from logos_experiment_design.persistence.store import RunStore


class _Spy:
    """Hands the call through, with the attempts left for it, and keeps the reply."""

    def __init__(self, llm: OpenAIClient, turns_left: int) -> None:
        self.llm = llm
        self.turns_left = turns_left
        self.reply: Reply | None = None

    def complete(self, messages: list[dict], tools: list[dict]) -> Reply:
        self.reply = None
        options = {}
        if "max_attempts" in inspect.signature(self.llm.complete).parameters:
            options["max_attempts"] = min(self.llm.cfg.max_retries + 1, self.turns_left)
        self.reply = self.llm.complete(messages, tools, **options)
        return self.reply


def structured_call[T: Record](
    store: RunStore,
    llm: OpenAIClient,
    cfg: RunConfig,
    role: str,
    payload: dict,
    model: type[T],
    *,
    analysis: bool = False,
) -> T:
    messages = [
        {"role": "system", "content": prompt(role, analysis=analysis)},
        {
            "role": "user",
            "content": json.dumps({"required": [], "documents": [], "input": payload}),
        },
    ]
    schema = model.model_json_schema()
    scope = f"structured:{role}:{store.state.attempt}:{store.state.stage}"
    invocation = sum(
        event["kind"] == "structured.accepted" and event["data"].get("scope") == scope
        for event in store.events()
    )
    task = f"{scope}:{invocation}"
    prior = [
        event["data"]
        for event in store.events()
        if event["kind"] == "provider.response" and event["data"].get("task") == task
    ]
    state = {"tokens": sum(attempt["tokens"] or 0 for attempt in prior), "attempts": len(prior)}

    def attempt(turn: int, sent: list[dict]) -> tuple[T | None, str | None, str]:
        """One call: the model's answer, its raw text and, when it is bad, why."""
        cfg.budget.ensure_open()
        if state["tokens"] >= cfg.task_max_tokens:
            raise WorkflowError("LLM token budget exhausted")
        if state["attempts"] >= cfg.task_max_turns:
            raise WorkflowError("LLM turn budget exhausted")
        store.event(
            "provider.attempt",
            {
                "task": task,
                "turn": turn,
                "messages_sha256": hashlib.sha256(
                    json.dumps(sent, sort_keys=True).encode()
                ).hexdigest(),
                "message_count": len(sent),
            },
        )
        failure: Exception | None = None
        raw: str | None = None
        problem = ""
        result: T | None = None
        spy = _Spy(llm, cfg.task_max_turns - state["attempts"])
        try:
            data, raw = ask(spy, sent, schema)
            result = model.model_validate(data)
        except (ProviderUnavailable, CallFailed) as exc:
            failure = exc
        except (BadReply, ValidationError) as exc:
            problem = str(exc)
        # A CallFailed wraps the client's error, which carries the attempts.
        source = spy.reply or (failure.__cause__ if isinstance(failure, CallFailed) else failure)
        attempts = _attempts_of(source, failure is not None)
        state["attempts"] += len(attempts)
        state["tokens"] += journal_attempts(store, llm, task, turn, attempts)
        if isinstance(failure, ProviderUnavailable):
            raise failure  # the runner pauses the run; the journal above keeps the usage
        if failure:
            raise WorkflowError("Provider call failed") from failure
        if cfg.budget.over:
            cfg.budget.ensure_open()
        if state["tokens"] > cfg.task_max_tokens or state["attempts"] > cfg.task_max_turns:
            raise WorkflowError("LLM token or turn budget exceeded")
        return result, raw, problem

    result, raw, problem = attempt(0, messages)
    if result is None:
        repair = f"Invalid submission: {problem}. Submit again."
        result, raw, problem = attempt(1, repair_messages(messages, raw, repair))
    if result is None:
        raise WorkflowError("Invalid structured submission after one retry")
    store.event("structured.accepted", {"scope": scope, "task": task, "role": role})
    return result
