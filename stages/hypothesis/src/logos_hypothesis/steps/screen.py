"""Screen: score the papers and keep a shortlist (stage 5)."""

from __future__ import annotations

from logos_engine import RunContext, StepResult

from logos_hypothesis.kit import Kit
from logos_hypothesis.pipeline.models import Step
from logos_hypothesis.science import literature_screen
from logos_hypothesis.steps import SCREEN, upstream
from logos_hypothesis.workspace import Workspace


async def run(ctx: RunContext, kit: Kit) -> StepResult:
    with Workspace(ctx, kit, SCREEN, upstream(SCREEN)) as ws:
        await ws.run_stage(Step.LITERATURE_SCREEN, literature_screen.run)
        ws.advisories((Step.LITERATURE_SCREEN,))
        return ws.finish()
