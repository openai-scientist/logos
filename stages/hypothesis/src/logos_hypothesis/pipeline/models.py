"""The legacy stage numbering and the context a science function runs in."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from enum import IntEnum
from typing import TYPE_CHECKING, Any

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

    async def safe_point(self) -> None:
        """Raise when the run was paused or cancelled (``RunContext.checkpoint``)."""
        if self.checkpoint is not None:
            await self.checkpoint()

    async def progress(self, kind: str, **data: Any) -> None:
        """Announce part of the result as soon as it is persisted (an activity event)."""
        if self.report is not None:
            await self.report(kind, {"try": self.try_index, **data})
