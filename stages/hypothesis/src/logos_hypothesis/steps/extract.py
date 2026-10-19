"""Extract: one abstract-level evidence card per shortlisted paper (stage 6)."""

from __future__ import annotations

from logos_engine import RunContext, StepResult

from logos_hypothesis.kit import Kit
from logos_hypothesis.pipeline.models import Step
from logos_hypothesis.science import knowledge_extract
from logos_hypothesis.steps import EXTRACT, upstream
from logos_hypothesis.workspace import Workspace


async def run(ctx: RunContext, kit: Kit) -> StepResult:
    with Workspace(ctx, kit, EXTRACT, upstream(EXTRACT)) as ws:
        await ws.run_stage(Step.KNOWLEDGE_EXTRACT, knowledge_extract.run)
        ws.advisories((Step.KNOWLEDGE_EXTRACT,))
        return ws.finish()
