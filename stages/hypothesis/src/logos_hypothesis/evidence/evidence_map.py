"""The evidence map of a rapid review: one cell per exposure x outcome of the protocol, its gaps,
the contribution a hypothesis in the cell would make, and exploratory pooled priors. Pure code:
every count and every number is computed from the cards and appraisals."""

from __future__ import annotations

import math
from typing import Any

from logos_contract.actions import ActionGroup, ActionType
from logos_contract.handoff import ContributionType
from logos_engine import Tool
from logos_engine.harness import Actor, CheckResult, HarnessTool, Workspace, current_workspace
from pydantic import BaseModel

from .models import (
    DESIGN_ORDER,
    Appraisal,
    Card,
    Design,
    Effect,
    EvidenceMap,
    GapType,
    MapCell,
    Protocol,
)

BUILD_MAP = ActionType(name="hypothesis.build_map", group=ActionGroup.read_compute)

_Z = 1.959964
_MIN_POOLED = 3
_RATIO_MEASURES = frozenset({"odds ratio", "risk ratio", "hazard ratio"})
_CROSS_SECTIONAL_RANK = DESIGN_ORDER.index(Design.cross_sectional)


# -- the map --------------------------------------------------------------------------------------


def _card_direction(effects: list[Effect]) -> str:
    directions = {e.direction for e in effects}
    return directions.pop() if len(directions) == 1 else "mixed"


def _testable(
    protocol: Protocol, exposure: str, outcome: str, snapshot: dict | None
) -> bool | None:
    if snapshot is None:
        return None
    exposure_columns = next(c.columns for c in protocol.exposures if c.key == exposure)
    outcome_columns = next(c.columns for c in protocol.outcomes if c.key == outcome)
    if not exposure_columns or not outcome_columns:
        return False
    known = {row.get("column") for row in snapshot.get("dictionary", [])}
    gap_columns = {
        column
        for question in snapshot.get("question_map", [])
        for need in question.get("requirements", [])
        if need.get("coverage") == "gap"
        for column in need.get("columns", [])
    }
    needed = {*exposure_columns, *outcome_columns}
    return needed <= known and not (needed & gap_columns)


def _gaps(
    cards: list[Card], appraisals: list[Appraisal], directions: dict[str, int]
) -> list[GapType]:
    if not cards:
        return [GapType.no_studies]
    gaps: list[GapType] = []
    if directions.get("positive") and directions.get("negative"):
        gaps.append(GapType.conflicting)
    if all(DESIGN_ORDER.index(a.design) >= _CROSS_SECTIONAL_RANK for a in appraisals):
        gaps.append(GapType.only_cross_sectional)
    if not any(a.population_match for a in appraisals):
        gaps.append(GapType.not_in_this_population)
    if all(c.scope == "abstract" for c in cards):
        gaps.append(GapType.abstract_only)
    return gaps


def build_map(
    protocol: Protocol,
    cards: list[Card],
    appraisals: list[Appraisal],
    snapshot: dict | None,
) -> EvidenceMap:
    appraisal_of = {a.card_id: a for a in appraisals}
    cells: list[MapCell] = []
    for exposure in protocol.exposures:
        for outcome in protocol.outcomes:
            members = sorted(
                (
                    c
                    for c in cards
                    if any(
                        e.exposure == exposure.key and e.outcome == outcome.key for e in c.effects
                    )
                ),
                key=lambda c: c.card_id,
            )
            cell_appraisals = [
                appraisal_of[c.card_id] for c in members if c.card_id in appraisal_of
            ]
            directions: dict[str, int] = {}
            for card in members:
                effects = [
                    e
                    for e in card.effects
                    if e.exposure == exposure.key and e.outcome == outcome.key
                ]
                direction = _card_direction(effects)
                directions[direction] = directions.get(direction, 0) + 1
            strongest = min(
                (a.design for a in cell_appraisals), key=DESIGN_ORDER.index, default=None
            )
            cells.append(
                MapCell(
                    exposure=exposure.key,
                    outcome=outcome.key,
                    card_ids=[c.card_id for c in members],
                    study_count=len(members),
                    directions=directions,
                    strongest_design=strongest,
                    testable=_testable(protocol, exposure.key, outcome.key, snapshot),
                    gaps=_gaps(members, cell_appraisals, directions),
                )
            )
    return EvidenceMap(cells=cells)


def contribution_type(cell: MapCell) -> ContributionType:
    gaps = set(cell.gaps)
    if GapType.no_studies in gaps:
        return ContributionType.true_gap
    if GapType.conflicting in gaps:
        return ContributionType.conflict_resolution
    if GapType.not_in_this_population in gaps or GapType.only_cross_sectional in gaps:
        return ContributionType.extension
    return ContributionType.replication


# -- pooled priors --------------------------------------------------------------------------------


def pooled_priors(evidence_map: EvidenceMap, cards: list[Card]) -> list[dict[str, Any]]:
    """Fixed-effect inverse-variance pooling per cell and measure, from three studies up. A study
    gives one estimate per measure (its first one), so the estimates stay independent."""
    card_of = {c.card_id: c for c in cards}
    priors: list[dict[str, Any]] = []
    for cell in evidence_map.cells:
        by_measure: dict[str, list[tuple[float, float, str]]] = {}
        for card_id in cell.card_ids:
            for e in card_of[card_id].effects:
                if e.exposure != cell.exposure or e.outcome != cell.outcome:
                    continue
                if e.value is None or e.ci_low is None or e.ci_high is None:
                    continue
                measure = e.measure.strip().lower()
                ratio = measure in _RATIO_MEASURES
                if ratio and min(e.value, e.ci_low, e.ci_high) <= 0:
                    continue
                y, low, high = (
                    (math.log(e.value), math.log(e.ci_low), math.log(e.ci_high))
                    if ratio
                    else (e.value, e.ci_low, e.ci_high)
                )
                se = (high - low) / (2 * _Z)
                rows = by_measure.setdefault(measure, [])
                if se <= 0 or any(card_id == seen for _, _, seen in rows):
                    continue
                rows.append((y, se, card_id))
        for measure, rows in by_measure.items():
            if len(rows) < _MIN_POOLED:
                continue
            weights = [1 / se**2 for _, se, _ in rows]
            total = sum(weights)
            mean = sum(w * y for w, (y, _, _) in zip(weights, rows, strict=True)) / total
            half = _Z / math.sqrt(total)
            low, high = mean - half, mean + half
            if measure in _RATIO_MEASURES:
                mean, low, high = math.exp(mean), math.exp(low), math.exp(high)
            priors.append(
                {
                    "exposure": cell.exposure,
                    "outcome": cell.outcome,
                    "measure": measure,
                    "k": len(rows),
                    "estimate": mean,
                    "ci_low": low,
                    "ci_high": high,
                    "card_ids": sorted(card_id for _, _, card_id in rows),
                    "label": "exploratory",
                }
            )
    return priors


# -- harness: tool and contract check -------------------------------------------------------------


def _from_workspace(ws: Workspace) -> tuple[EvidenceMap, list[Card]] | str:
    protocol, cards, appraisals = ws.get("protocol"), ws.get("cards"), ws.get("appraisals")
    missing = [
        name
        for name, value in (("protocol", protocol), ("cards", cards), ("appraisals", appraisals))
        if value is None
    ]
    if missing:
        return "Cannot build the map: " + ", ".join(missing) + " not stored yet."
    card_models = [Card.model_validate(c) for c in cards]
    evidence_map = build_map(
        Protocol.model_validate(protocol),
        card_models,
        [Appraisal.model_validate(a) for a in appraisals],
        ws.get("snapshot"),
    )
    return evidence_map, card_models


class _NoArgs(BaseModel):
    pass


def _build_map_tool(ctx: Any, args: _NoArgs) -> dict[str, Any]:
    ws = current_workspace()
    built = _from_workspace(ws)
    if isinstance(built, str):
        return {"error": built}
    evidence_map, cards = built
    priors = pooled_priors(evidence_map, cards)
    ws.put("evidence_map", evidence_map.model_dump(mode="json"), Actor.agent)
    ws.put("pooled_priors", priors, Actor.agent)
    return {
        "cells": [
            {
                "exposure": c.exposure,
                "outcome": c.outcome,
                "study_count": c.study_count,
                "directions": c.directions,
                "gaps": [g.value for g in c.gaps],
            }
            for c in evidence_map.cells
        ],
        "pooled_priors": len(priors),
    }


def map_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "build_map",
                "Build the evidence map and the pooled priors from the protocol, cards and "
                "appraisals. Counts and gaps come from code; call it again after the cards change.",
                _NoArgs,
                _build_map_tool,
            ),
            BUILD_MAP.name,
        )
    ]


def check_map(ws: Workspace) -> CheckResult:
    stored = ws.get("evidence_map")
    if stored is None:
        return CheckResult(False, "the evidence map is not built; call build_map")
    built = _from_workspace(ws)
    if isinstance(built, str):
        return CheckResult(False, built)
    fresh = built[0].model_dump(mode="json")
    if stored == fresh:
        return CheckResult(True)
    stored_cells, fresh_cells = stored.get("cells", []), fresh["cells"]
    for old, new in zip(stored_cells, fresh_cells, strict=False):
        if old != new:
            return CheckResult(
                False,
                f"the cell {new['exposure']} x {new['outcome']} differs from the cards; "
                "call build_map again",
            )
    return CheckResult(
        False,
        f"the map has {len(stored_cells)} cells but the protocol has {len(fresh_cells)}; "
        "call build_map again",
    )
