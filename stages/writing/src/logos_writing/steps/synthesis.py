"""How the Discussion compares the findings with prior studies, planned from the locked claims and
the literature cards.

It reads nothing of the outline, so it is drafted beside it and taken up by the paragraphs' plan:
before, every section's plan waited for it (24 s of COIL run 8e6e2995)."""

from __future__ import annotations

from typing import Any

from logos_engine import RunContext

from logos_writing.prompts import SYNTHESIS
from logos_writing.steps.common import ask
from logos_writing.synthesis import (
    SynthesisPlan,
    annotate,
    attributes_of_study,
    locked_comparisons,
    plan_problems,
)
from logos_writing.tokens import render_value

#: The plan the outline leaves for the paragraphs' plan, with what its check left open.
SYNTHESIS_DRAFT = "synthesis_draft.json"


def as_draft(planned: tuple[SynthesisPlan | None, list[str]]) -> dict[str, Any]:
    """The plan as the outline stores it."""
    plan, left = planned
    return {"plan": plan.model_dump(mode="json") if plan else None, "left": left}


def synthesis_of(ctx: RunContext, frame) -> tuple[SynthesisPlan | None, list[str]]:
    """The plan drafted beside the outline, or, where it left none, planned now."""
    if not ctx.exists("outline", SYNTHESIS_DRAFT):
        return plan_synthesis(ctx, frame)
    draft = ctx.read_json("outline", SYNTHESIS_DRAFT)
    plan = SynthesisPlan.model_validate(draft["plan"]) if draft["plan"] else None
    return plan, draft["left"]


def indirect_studies(pkg, keys: dict[str, str]) -> list[dict[str, str]]:
    """The cards of the plan that the record calls indirect studies: each with how far it may be
    compared, or "level not recorded" when no stage recorded it, which is never comparable."""
    foundation = pkg.scientific_foundation
    return [
        {"card_id": s.card_id, "comparable_as": s.comparable_as or "level not recorded"}
        for cell in (foundation.pair_evidence if foundation else [])
        for s in cell.related_studies
        if s.card_id in keys
    ]


def plan_synthesis(ctx: RunContext, frame) -> tuple[SynthesisPlan | None, list[str]]:
    """With literature cards, one structured call plans how the Discussion compares the
    findings with the cards' studies; code checks each comparison, and one it rejects is left
    out, so the writer is held only to comparisons that hold. None without cards, without a
    quoted atom, or when the setting turns the plan off."""
    keys = frame.card_keys
    atoms = [a for a in frame.atoms if a.quoted and a.card_id in keys]
    if not (frame.cards and atoms and ctx.settings.synthesis_plan):
        return None, []
    spec = frame.evidence.pkg.protocol.specification
    planned = [h for h in spec.hypotheses if h.status == "planned"]
    ids = {h.hypothesis_id for h in planned}
    # Only the comparisons the argument locked set a prior result beside this study's.
    locked = locked_comparisons(frame.statements, keys)

    def classed(plan: SynthesisPlan) -> SynthesisPlan:
        # Code, not the model, records whether two results share a measure and a data set.
        return annotate(plan, frame.atoms, frame.evidence.pkg, frame.bank_metrics)

    task = {
        "kind": "synthesis",
        "atoms": [a.as_json() for a in atoms],
        "this_study": attributes_of_study(frame.evidence.pkg),
        "locked_comparisons": [
            {
                "statement_id": sid,
                "card_id": card,
                "hypothesis_id": h,
                "text": frame.statements[sid].approved_text or frame.statements[sid].text,
            }
            for (card, h), sid in locked.items()
        ],
        "indirect_studies": indirect_studies(frame.evidence.pkg, keys),
        "hypotheses": [
            {
                "hypothesis_id": h.hypothesis_id,
                "statement": h.statement,
                **(
                    {"verdict": render_value(frame.ledger[v], None)}
                    if (v := f"{h.hypothesis_id}.verdict") in frame.ledger
                    else {}
                ),
                "findings": [
                    s.approved_text or s.text
                    for s in frame.statements.values()
                    if s.type == "finding" and s.hypothesis_id == h.hypothesis_id
                ],
            }
            for h in planned
        ],
    }
    result, left = ask(
        ctx,
        "synthesis",
        role="stage",
        system=SYNTHESIS,
        task=task,
        schema=SynthesisPlan,
        check=lambda plan, final: plan_problems(classed(plan), atoms, keys, ids, locked),
    )
    kept: list = []
    for c in classed(result).comparisons:
        c = c.model_copy(update={"statement_id": locked.get((c.card_id, c.hypothesis_id), "")})
        if not plan_problems(SynthesisPlan(comparisons=[*kept, c]), atoms, keys, ids, locked):
            kept.append(c)
    return SynthesisPlan(comparisons=kept), [f"synthesis: {p}" for p in left]
