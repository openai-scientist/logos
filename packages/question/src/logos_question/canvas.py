"""The question stage drawn as the run screen draws a run: a discourse graph (nodes and edges)
and the nine pieces of the research canvas (Dorobantu, Gruber, Ravasi & Wellman, 2024, AMJ
67(5)), built only from the Study Record, so the frontend shows the new stage with the views it
already has.

Nodes: a kept study with a checked quote is a ``claim`` from the literature, a gap a ``gap``,
a question a ``question`` and a hypothesis a ``hypothesis``. Edges read ``from`` to ``to``: a
claim ``substantiates`` the gap that cites it and ``provides_rationale_for`` the hypothesis it
grounds; the gap the researcher chose ``motivates`` the chosen question; a hypothesis
``proposes_answer_to`` its question and ``addresses`` that gap. Every edge is ``stated`` by a
record, except ``addresses``, ``derived`` from the two before it."""

from __future__ import annotations

from typing import Any

from logos_data.record import StudyRecord
from logos_question import (
    cards,
    framing,
    hypothesis_candidates,
    phases,
    proposals,
    review,
    synthesis,
)
from logos_question.data_view import DataView
from logos_question.objects import Decision, Gap

STAGE = 2  # the run screen's number for the Hypothesis stage
PIECES = (
    "puzzle", "audience", "question", "theory", "setting", "design", "findings",
    "contributions", "boundaries",
)  # fmt: skip
LATER = {
    "design": "the design stage sets how the question is studied",
    "findings": "no experiment has run yet",
}


def _piece(piece: str, items: list[dict[str, Any]], note: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {"id": piece, "items": items, "status": "filled" if items else "pending"}
    if note or not items:
        out["note"] = note or LATER.get(piece, "the stage has not settled it yet")
    return out


def _line(text: str, *refs: str) -> dict[str, Any]:
    return {"text": text, "refs": [r for r in refs if r]}


def _chosen_gap(record: StudyRecord, gaps: list[Gap]) -> Gap | None:
    said = [d for d in record.items(Decision) if d.stop == phases.GAP]  # type: ignore[attr-defined]
    if not said:
        return None
    choice = said[-1].choice  # type: ignore[attr-defined]
    return next((g for g in gaps if g.id == choice or g.text == choice), None)


def graph(record: StudyRecord) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    gaps = synthesis.gaps(record)
    kept = cards.citable(record)
    questions = proposals.questions(record)
    hypotheses = proposals.hypotheses(record)
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []

    def node(item: Any, kind: str, code: str, text: str, **more: Any) -> None:
        label = text if len(text) <= 160 else text[:157] + "…"
        nodes.append({"id": item.id, "type": kind, "code": code, "label": label, "text": text,
                      "stage": STAGE, **more})  # fmt: skip

    def edge(frm: str, to: str, relation: str, why: str, by: str, **more: Any) -> None:
        edges.append({"id": f"{relation}:{frm}:{to}", "from": frm, "to": to,
                      "relation": relation, "status": more.pop("status", "stated"),
                      "rationale": why, "provenance": by, **more})  # fmt: skip

    for n, card in enumerate(kept, 1):
        node(card, "claim", f"C{n}", card.quote or card.title, origin="literature",  # type: ignore[attr-defined]
             source=card.title + (f" (doi:{card.doi})" if card.doi else ""))  # type: ignore[attr-defined]  # fmt: skip
    citable = {c.id for c in kept}
    for n, gap in enumerate(gaps, 1):
        node(gap, "gap", f"G{n}", gap.text, facts=[{"label": "kind", "value": gap.kind}])
        for ref in gap.based_on:  # type: ignore[attr-defined]
            if ref in citable:
                edge(ref, gap.id, "substantiates", "the gap cites this study", f"Gap G{n}")
    for n, question in enumerate(questions, 1):
        facts = [{"label": "ceiling", "value": question.ceiling}]
        if question.chosen_by:
            facts.append({"label": "chosen by", "value": question.chosen_by})
        node(question, "question", f"Q{n}", question.text, facts=facts)
    chosen = _chosen_gap(record, gaps)
    main = [q for q in questions if q.chosen_by]
    if chosen is not None:
        for question in main:
            edge(chosen.id, question.id, "motivates", "the researcher chose this gap", "Gap stop")
    codes = {q.id: f"Q{n}" for n, q in enumerate(questions, 1)}
    for n, hyp in enumerate(hypotheses, 1):
        facts = [
            {"label": "refuted if", "value": hyp.refuted_if},
            {"label": "form", "value": hyp.form},
        ]
        if hyp.sesoi is not None:
            facts.append({"label": "SESOI", "value": f"{hyp.sesoi.value} {hyp.sesoi.metric}"})
        node(hyp, "hypothesis", f"H{n}", hyp.statement, facts=facts)
        where = f"Hypothesis H{n}"
        if hyp.question in codes:
            edge(hyp.id, hyp.question, "proposes_answer_to", "the hypothesis answers it", where)
            if chosen is not None and any(q.id == hyp.question for q in main):
                edge(hyp.id, chosen.id, "addresses", "its question comes from this gap", where,
                     status="derived")  # fmt: skip
        for ref in hyp.grounds:
            if ref in citable:
                edge(ref, hyp.id, "provides_rationale_for", "the hypothesis cites this study",
                     where, polarity="supports")  # fmt: skip
    return nodes, edges


def pieces(record: StudyRecord, data: DataView | None) -> list[dict[str, Any]]:
    gaps: list[Gap] = phases.latest(list(record.items(Gap)))  # type: ignore[arg-type]
    chosen = _chosen_gap(record, gaps)
    questions = proposals.questions(record)
    hypotheses = proposals.hypotheses(record)
    purpose = framing.purpose(record)
    main = [q for q in questions if q.chosen_by] or questions
    theory = [
        _line(f"{h.chain.theory}: {h.chain.mechanism}", h.id, *h.chain.theory_grounds)
        for h in hypotheses
        if h.chain is not None
    ] or [
        _line(d.choice, d.id)
        for d in record.items(Decision)
        if d.stop == phases.THEORY and d.known  # type: ignore[attr-defined]
    ]
    setting = []
    if data is not None and data.version:
        setting.append(
            _line(f"data version {data.version}" + (f", {data.domain}" if data.domain else ""))
        )
    setting += [_line(f"{q.unit} in {q.population}", q.id) for q in main if q.unit and q.population]
    bounds = [_line(text) for text in phases.PLAN.carried(record)]
    bounds += [_line(f"{q.ceiling}: {r}", q.id) for q in main for r in q.ceiling_reasons]
    return [
        _piece(
            "puzzle",
            [_line(chosen.text, chosen.id, *chosen.based_on)]
            if chosen  # type: ignore[attr-defined]
            else [_line(g.text, g.id) for g in gaps],
        ),  # fmt: skip
        _piece(
            "audience",
            [_line(f"{purpose.use}" + (f" ({purpose.users})" if purpose.users else ""), purpose.id)]
            if purpose
            else [],
        ),  # fmt: skip
        _piece(
            "question",
            [_line(q.text, q.id) for q in main],
            ""
            if any(q.chosen_by for q in questions) or not questions
            else "no question chosen yet",
        ),  # fmt: skip
        _piece("theory", theory),
        _piece("setting", setting),
        _piece("design", []),
        _piece("findings", []),
        _piece(
            "contributions",
            [_line(f"if A: {purpose.if_a}", purpose.id), _line(f"if B: {purpose.if_b}", purpose.id)]
            if purpose
            else [],
            framing.SAME_ACTION if purpose and purpose.same_action else "",
        ),  # fmt: skip
        _piece("boundaries", bounds),
    ]


def canvas(record: StudyRecord, data: DataView | None) -> dict[str, Any]:
    """The run screen's ``MapContent``: ``stage``, ``nodes``, ``edges`` and ``pieces``."""
    nodes, edges = graph(record)
    working = proposals.working_question(record)
    return {
        "stage": "map",
        "nodes": nodes,
        "edges": edges,
        "pieces": pieces(record, data),
        "working_question_id": working.id if working else None,
        "hypothesis_candidates": hypothesis_candidates.view(record),
        "evidence_matrix": synthesis.matrix(record),
        "review_scope": (note.model_dump() if (note := review.scoped(record)) else None),
    }
