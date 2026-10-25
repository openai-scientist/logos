"""Bounded schema submissions with the same conservative usage policy as specialists.

A structured call has no tools, so it is one ``logos_engine.run_call`` and at most one repair, not
an agent loop. The agent log is its record: a rerun of the step replays a finished call.
"""

from typing import Any

from logos_engine import (
    DirectoryLogStore,
    Finish,
    OpenAIClient,
    StandaloneHost,
    run_call_blocking,
)
from pydantic import BaseModel

from logos_experiment_design.agents.prompts import prompt
from logos_experiment_design.config import RunConfig
from logos_experiment_design.contracts import WorkflowError
from logos_experiment_design.persistence.store import RunStore


def agent_host(store: RunStore, llm: OpenAIClient, cfg: RunConfig, ctx: Any = None) -> Any:
    """The engine run's context; without one (tests, local use) a new host whose agent log lives
    in the run folder. Each call is then a new step run: it resumes the log of an earlier call
    with the same key, so identical repeats within one step need the run's context."""
    if ctx is not None:
        return ctx
    return StandaloneHost(
        llm,
        budget=cfg.budget,
        usage=cfg.usage,
        engine_key="experiment_design",
        logs=DirectoryLogStore(store.path / "agent-logs"),
    )


def structured_call[T: BaseModel](
    store: RunStore,
    llm: OpenAIClient,
    cfg: RunConfig,
    role: str,
    payload: dict,
    model: type[T],
    *,
    analysis: bool = False,
    ctx: Any = None,
) -> T:
    cfg.budget.ensure_open()
    result = run_call_blocking(
        agent_host(store, llm, cfg, ctx),
        f"structured-{role}:{store.state.attempt}:{store.state.stage}",
        role=getattr(llm, "role", "stage"),
        system=prompt(role, analysis=analysis),
        task={"required": [], "documents": [], "input": payload},
        finish=Finish(model, lambda output, trace: []),
        repairs=1,
        max_tokens=cfg.task_max_tokens,
        max_attempts=cfg.task_max_turns,
        finish_name="submit",
        llm=llm,
    )
    if result.stopped == "error":
        raise WorkflowError("Provider call failed") from result.error
    if cfg.budget.over:
        cfg.budget.ensure_open()
    if result.stopped in ("tokens", "turns"):
        raise WorkflowError("LLM token or turn budget exceeded")
    if result.output is None:
        raise WorkflowError("Invalid structured submission after one retry")
    return result.output
