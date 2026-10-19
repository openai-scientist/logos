"""Synthesize: clusters, tensions and evidence-linked research gaps (stage 7)."""

from __future__ import annotations

from logos_engine import RunContext, StepResult

from logos_hypothesis.kit import Kit
from logos_hypothesis.pipeline.models import Step
from logos_hypothesis.science import synthesis
from logos_hypothesis.steps import SYNTHESIZE, upstream
from logos_hypothesis.workspace import Workspace


async def run(ctx: RunContext, kit: Kit) -> StepResult:
    with Workspace(ctx, kit, SYNTHESIZE, upstream(SYNTHESIZE)) as ws:
        await ws.run_stage(Step.SYNTHESIS, synthesis.run)
        ws.advisories((Step.SYNTHESIS,))
        return ws.finish()
