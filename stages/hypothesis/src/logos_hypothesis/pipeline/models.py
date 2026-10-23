"""The legacy stage numbering and the context a science function runs in."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from enum import IntEnum
from typing import TYPE_CHECKING, Any

from logos_contract.case import Amendment, Clarification, Reference

from logos_hypothesis.dataset_inputs import DatasetContext
from logos_hypothesis.literature.models import LiteraturePort
from logos_hypothesis.llm.models import LLMPort
from logos_hypothesis.prompts.loader import PromptLoader
from logos_hypothesis.settings import HypothesisSettings
from logos_hypothesis.storage.artifacts import ArtifactStore

if TYPE_CHECKING:
    from logos_engine import AgentResult


class Step(IntEnum):
    """The nine internal science steps. Each file lives in ``stage-NN``; the engine steps of
    ``engine.py`` group them (``understand`` = 1-2, ``search`` = 3-4, ``verify`` = 8 + 9, ...)."""

    TOPIC_INIT = 1
    PROBLEM_DECOMPOSE = 2
    SEARCH_STRATEGY = 3
    LITERATURE_COLLECT = 4
    LITERATURE_SCREEN = 5
    KNOWLEDGE_EXTRACT = 6
    SYNTHESIS = 7
    HYPOTHESIS_GEN = 8
    ARGUMENT_MAP = 9


@dataclass(frozen=True)
class CaseContext:
    """What the settled research case says beyond the problem and the constraints.

    The problem becomes ``StageContext.topic`` and the constraints join
    ``StageContext.constraints``; the rest is here. The default is an empty case (nothing to show).
    """

    intent_kind: str = ""
    intent_text: str = ""
    context: str = ""
    #: What the PI inferred because the case did not say it (empty without a charter).
    assumptions: tuple[str, ...] = ()
    #: The PI's charter objectives and exclusions (empty without a charter).
    objectives: tuple[str, ...] = ()
    scope_out: tuple[str, ...] = ()
    success_criteria: tuple[str, ...] = ()
    references: tuple[Reference, ...] = ()
    #: The researcher's answers to the research lead's open questions.
    clarifications: tuple[Clarification, ...] = ()
    #: Changes the researcher made after the case settled (empty for a case never amended).
    amendments: tuple[Amendment, ...] = ()


Sleep = Callable[[float], Awaitable[None]]
Report = Callable[[str, dict[str, Any]], Awaitable[None]]


@dataclass
class StageContext:
    """Inputs of one science function; it never reaches outside this object."""

    run_id: str
    attempt: int
    stage: Step
    topic: str
    domains: tuple[str, ...]
    constraints: tuple[str, ...]
    settings: HypothesisSettings
    llm: LLMPort
    literature: LiteraturePort
    prompts: PromptLoader
    artifacts: ArtifactStore
    reviewer: LLMPort | None = None
    reviewer_model: str = "reviewer"
    feedback: str = ""
    checkpoint: Callable[[], Awaitable[None]] | None = None
    sleep: Sleep = asyncio.sleep
    report: Report | None = None
    #: Which execution of the stage this is (0 first; a transient LLM error starts another).
    try_index: int = 0
    #: The debate judge must be the independent review model (always true for Platform runs).
    review_phase: bool = False
    #: Announces a lifecycle phase to the run's observers (the engine sets phases by step).
    on_phase: Callable[[str], Awaitable[None]] | None = None
    #: ``logos_engine.run_agent`` bound to the run and the stage model: ``agent(name, system=...,
    #: task=..., tools=..., finish=..., limits=...)``. None where no tool-calling client exists.
    agent: Callable[..., Awaitable[AgentResult[Any]]] | None = None
    #: ``logos_engine.run_call`` bound to the run: ``call(name, role=..., system=..., task=...,
    #: finish=..., ...)``, a durable single model call. None where no run hosts the stage.
    call: Callable[..., Awaitable[AgentResult[Any]]] | None = None
    #: The brief and the data card of a dataset run; None for a literature-only run.
    dataset: DatasetContext | None = None
    #: The settled research case beyond the problem; empty where a test builds no case.
    case: CaseContext = field(default_factory=CaseContext)

    async def safe_point(self) -> None:
        """Raise when the run was paused or cancelled (``RunContext.checkpoint``)."""
        if self.checkpoint is not None:
            await self.checkpoint()

    async def progress(self, kind: str, **data: Any) -> None:
        """Announce part of the result as soon as it is persisted (an activity event)."""
        if self.report is not None:
            await self.report(kind, {"try": self.try_index, **data})
