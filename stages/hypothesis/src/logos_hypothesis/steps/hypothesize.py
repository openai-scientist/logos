"""Hypothesize: the perspectives propose candidates and the merge writes the first set (stage 8)."""

from __future__ import annotations

from logos_engine import RunContext, StepResult

from logos_hypothesis.kit import Kit
from logos_hypothesis.pipeline.models import Step
from logos_hypothesis.science import hypothesis_gen
from logos_hypothesis.steps import HYPOTHESIZE, upstream
from logos_hypothesis.workspace import Workspace


async def run(ctx: RunContext, kit: Kit) -> StepResult:
    with Workspace(ctx, kit, HYPOTHESIZE, upstream(HYPOTHESIZE)) as ws:
        await ws.run_stage(Step.HYPOTHESIS_GEN, hypothesis_gen.generate)
        return ws.finish()
