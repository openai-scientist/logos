"""Lock: apply the researcher's decision, freeze the set and its evidence for publishing."""

from __future__ import annotations

from typing import Any

from logos_engine import RunContext, StepResult

from logos_hypothesis import documents, names
from logos_hypothesis.kit import Kit
from logos_hypothesis.pipeline import gates
from logos_hypothesis.pipeline.models import StageContext, Step
from logos_hypothesis.science import argument_map
from logos_hypothesis.science.synthesis import load_cards
from logos_hypothesis.steps import LOCK, VERIFY, upstream
from logos_hypothesis.workspace import Workspace

DECISION = "decision.json"  # written by the hypotheses gate when the researcher approves


def apply_decision(
    ws: Workspace, doc: dict[str, Any], decision: dict[str, Any]
) -> tuple[dict[str, Any], list[str]]:
    """The set after the researcher's decision at the final gate, and the problems it raised.

    ``doc`` itself comes back when the decision changes nothing. A later revision run uses this
    too, so the set it starts from is exactly the one lock published."""
    if not (decision.get("dropped") or decision.get("kept")):
        return doc, []
    return gates.review_hypotheses(
        doc,
        ws.art.read_json(7, "synthesis.json"),
        load_cards(ws.stage_context(Step.ARGUMENT_MAP)),
        dropped=tuple(decision.get("dropped") or ()),
        kept=tuple(decision.get("kept") or ()),
        note=str(decision.get("note") or ""),
        dataset=ws.job.dataset,
    )


async def run(ctx: RunContext, kit: Kit) -> StepResult:
    with Workspace(ctx, kit, LOCK, upstream(LOCK)) as ws:
        art = ws.art
        sctx = ws.stage_context(Step.ARGUMENT_MAP)
        cards = load_cards(sctx)
        doc = art.read_json(8, "hypotheses.json")
        decision: dict[str, Any] = {}
        if ctx.exists(VERIFY, DECISION):
            decision = ctx.read_json(VERIFY, DECISION)
        gaps: list[str] = []
        final, problems = apply_decision(ws, doc, decision)
        gaps += problems
        if final is not doc:
            doc = final
            gates.write_hypotheses(art, doc)
            _follow(ws, sctx, doc, gaps)
        hypotheses = doc["hypotheses"]
        published = documents.hypotheses_document(doc, art.read_json(8, "review.json"), cards)
        synthesis = art.read_json(7, "synthesis.json") if art.exists(7, "synthesis.json") else {}
        evidence = documents.evidence_document(hypotheses, cards, synthesis.get("gaps") or [])
        documents.validate_hypotheses(published)
        documents.validate_evidence(evidence)
        argument = {"schema": names.ARGUMENT_MAP, **art.read_json(9, "argument_map.json")}
        return ws.finish(
            {
                names.HYPOTHESES_FILE: published,
                names.EVIDENCE_FILE: evidence,
                names.ARGUMENT_MAP_FILE: argument,
            },
            gaps=gaps,
        )


def _follow(ws: Workspace, sctx: StageContext, doc: dict[str, Any], gaps: list[str]) -> None:
    """The records built from the set follow the researcher's change (no model call)."""
    art = ws.art
    ids = {str(h["id"]) for h in doc["hypotheses"]}
    if art.exists(8, "novelty_report.json"):
        report = art.read_json(8, "novelty_report.json")
        report["per_hypothesis"] = [
            r for r in report.get("per_hypothesis", []) if str(r["hypothesis_id"]) in ids
        ]
        art.write_json(8, "novelty_report.json", report)
    argument_map.rebuild(sctx, doc["hypotheses"])
    judged = {str(r["hypothesis_id"]) for r in art.read_json(9, "argument_map.json")["rationales"]}
    ungrounded = sorted(ids - judged)
    if ungrounded:
        gaps.append(
            "added after the argument map was drawn, so with no rationale in it: "
            + ", ".join(ungrounded)
        )
