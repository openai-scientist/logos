"""Search: the search strategy and the papers it finds (stages 3-4)."""

from __future__ import annotations

from logos_engine import RunContext, StepResult

from logos_hypothesis.kit import Kit
from logos_hypothesis.pipeline.models import Step
from logos_hypothesis.science import literature_collect, search_strategy
from logos_hypothesis.steps import SCREEN, SEARCH, upstream
from logos_hypothesis.workspace import Workspace, gate_feedback


async def run(ctx: RunContext, kit: Kit) -> StepResult:
    # Feedback of the screening gate when the researcher sent the search back.
    feedback = gate_feedback(ctx, SCREEN).get("text", "")
    with Workspace(ctx, kit, SEARCH, upstream(SEARCH)) as ws:
        await ws.run_stage(Step.SEARCH_STRATEGY, search_strategy.run, feedback=feedback)
        await ws.run_stage(Step.LITERATURE_COLLECT, literature_collect.run)
        ws.advisories((Step.SEARCH_STRATEGY, Step.LITERATURE_COLLECT))
        return ws.finish()
