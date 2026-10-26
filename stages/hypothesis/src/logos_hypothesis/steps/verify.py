"""Verify: check the set against the literature and tie it to its evidence (novelty, stage 9)."""

from __future__ import annotations

from logos_engine import RunContext, StepResult

from logos_hypothesis import documents, names
from logos_hypothesis.kit import Kit
from logos_hypothesis.pipeline.models import Step
from logos_hypothesis.science import argument_map, hypothesis_gen
from logos_hypothesis.science.synthesis import load_cards
from logos_hypothesis.steps import VERIFY, upstream
from logos_hypothesis.workspace import Workspace


async def run(ctx: RunContext, kit: Kit) -> StepResult:
    with Workspace(ctx, kit, VERIFY, upstream(VERIFY)) as ws:
        sctx = ws.stage_context(Step.HYPOTHESIS_GEN)
        warnings = await ws.call(sctx, hypothesis_gen.assess_novelty)
        ws.check(Step.HYPOTHESIS_GEN, warnings)  # the set, now with its novelty report
        await ws.run_stage(Step.ARGUMENT_MAP, argument_map.run)
        ws.advisories((Step.HYPOTHESIS_GEN, Step.ARGUMENT_MAP))
        doc = ws.art.read_json(8, "hypotheses.json")
        review = ws.art.read_json(8, "review.json")
        # The set as the researcher sees it at the gate (a draft; ``lock`` publishes it).
        published = documents.hypotheses_document(doc, review, load_cards(sctx), ws.job.dataset)
        documents.validate_hypotheses(published)
        return ws.finish({names.HYPOTHESES_FILE: published})
