"""Typed reads of the workspace objects of a paper run, and the one way to write them.

Code writes: ``bundle``, ``plan``, ``lock``, ``snapshot``, ``literature`` (the inputs as JSON),
``limits``, ``facts``, ``claims``, ``limitations``, ``references`` (with ``reference_problems``),
``figures`` (with ``figure_problems`` and, after the visual check, ``figure_review``) and
``formats``. The Scribe writes ``manuscript`` through its tool only: one text per section id.
Every value is JSON-able."""

from __future__ import annotations

import dataclasses
import json
from typing import Any

from logos_contract.handoff import (
    AnalysisPlan,
    DatasetSnapshot,
    EvidenceBundle,
    LiteratureBase,
    Lock,
)
from logos_engine.harness import Actor, Workspace

from logos_paper import checklist
from logos_paper.assemble import Inputs, build_document
from logos_paper.document import Document, FigureMeta, Reference
from logos_paper.facts import Fact
from logos_paper.lexicon import Claim
from logos_paper.limitations import Limitation
from logos_paper.sections import Context
from logos_paper.settings import PaperSettings


def put(ws: Workspace, name: str, value: Any, actor: Actor = Actor.code) -> None:
    ws.put(name, json.loads(json.dumps(value, default=str)), actor)


def inputs_of(ws: Workspace) -> Inputs:
    return Inputs(
        bundle=EvidenceBundle.model_validate(ws.get("bundle")),
        plan=AnalysisPlan.model_validate(ws.get("plan")),
        lock=Lock.model_validate(ws.get("lock")),
        snapshot=DatasetSnapshot.model_validate(ws.get("snapshot")),
        base=LiteratureBase.model_validate(ws.get("literature")),
    )


def limits_of(ws: Workspace) -> PaperSettings:
    return PaperSettings.model_validate(ws.get("limits") or {})


def facts_of(ws: Workspace) -> dict[str, Fact]:
    return {k: Fact.model_validate(v) for k, v in (ws.get("facts") or {}).items()}


def claims_of(ws: Workspace) -> dict[str, Claim]:
    return {k: Claim(**v) for k, v in (ws.get("claims") or {}).items()}


def claims_json(claims: dict[str, Claim]) -> dict[str, Any]:
    return {k: dataclasses.asdict(v) for k, v in claims.items()}


def limitations_of(ws: Workspace) -> list[Limitation]:
    return [Limitation.model_validate(v) for v in ws.get("limitations") or []]


def references_of(ws: Workspace) -> list[Reference]:
    return [Reference.model_validate(v) for v in ws.get("references") or []]


def figures_of(ws: Workspace) -> list[FigureMeta]:
    return [FigureMeta.model_validate(v) for v in ws.get("figures") or []]


def manuscript_of(ws: Workspace) -> dict[str, str]:
    return dict(ws.get("manuscript") or {})


def context_of(ws: Workspace) -> Context:
    """What the checks of a Scribe section read."""
    inputs = inputs_of(ws)
    primary = next(
        (h["id"] for h in inputs.plan.hypotheses if h.get("role") == "primary"),
        inputs.plan.hypotheses[0]["id"],
    )
    return Context(
        facts=facts_of(ws),
        claims=claims_of(ws),
        references={r.card_id: r for r in references_of(ws)},
        limitations={limitation.id: limitation for limitation in limitations_of(ws)},
        figures={f.slot_id for f in figures_of(ws)},
        tables=_table_ids(inputs),
        hypotheses=[h["id"] for h in inputs.plan.hypotheses],
        primary=primary,
        years=list(ws.get("years") or []),
    )


def _table_ids(inputs: Inputs) -> set[str]:
    ids = {"T1", "T2", "S1", "S3", "S5"}
    if inputs.bundle.tried_ledger:
        ids.add("S2")
    if inputs.bundle.envelope_log:
        ids.add("S4")
    return ids


def document_of(ws: Workspace) -> tuple[Document, list[checklist.Row]]:
    return build_document(
        inputs_of(ws), facts_of(ws), figures_of(ws), references_of(ws), manuscript_of(ws)
    )
