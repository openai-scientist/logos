"""Understand: the goal, the scope and the tree of sub-questions (stages 1-2)."""

from __future__ import annotations

from logos_engine import RunContext, StepResult

from logos_hypothesis.kit import Kit
from logos_hypothesis.pipeline.models import Step
from logos_hypothesis.science import problem_decompose, topic_init
from logos_hypothesis.steps import UNDERSTAND, upstream
from logos_hypothesis.workspace import Workspace, gate_feedback


async def run(ctx: RunContext, kit: Kit) -> StepResult:
    # Feedback of the scope gate when the researcher sent the scope back.
    feedback = gate_feedback(ctx, UNDERSTAND).get("text", "")
    with Workspace(ctx, kit, UNDERSTAND, upstream(UNDERSTAND)) as ws:
        await ws.run_stage(Step.TOPIC_INIT, topic_init.run, feedback=feedback)
        await ws.run_stage(Step.PROBLEM_DECOMPOSE, problem_decompose.run, feedback=feedback)
        ws.advisories((Step.TOPIC_INIT, Step.PROBLEM_DECOMPOSE))
        evaluation = ws.art.read_json(2, "topic_evaluation.json")
        gaps = []
        below = evaluation["overall"] < evaluation["threshold"]
        if below and not evaluation.get("threshold_waived"):
            gaps.append(
                f"the topic scored {evaluation['overall']}/10 on the model's prior judgement, "
                f"below {evaluation['threshold']}: {evaluation['suggestion']}"
            )
        return ws.finish(gaps=gaps)
