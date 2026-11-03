"""The evidence map of a rapid review: one cell per exposure x outcome of the protocol, its gaps,
its risk-of-bias counts and the contribution a hypothesis in the cell would make. Pure code: every
count and every number is computed from the cards and appraisals."""

from __future__ import annotations

from collections import Counter
from typing import Any

from logos_contract.actions import ActionGroup, ActionType
from logos_contract.handoff import ContributionType
from logos_engine import Tool
from logos_engine.harness import Actor, CheckResult, HarnessTool, Workspace, current_workspace
from pydantic import BaseModel

from logos_hypothesis.evidence.appraisal import check_appraisal
from logos_hypothesis.evidence.cards import check_cards
from logos_hypothesis.evidence.protocol import names_cell
from logos_hypothesis.settings import HypothesisSettings

from .models import (
    DESIGN_ORDER,
    Appraisal,
    Card,
    Concept,
    Design,
    Effect,
    EvidenceMap,
    GapType,
    MapCell,
    Protocol,
)

BUILD_MAP = ActionType(name="hypothesis.build_map", group=ActionGroup.read_compute)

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


def _conflicting(directions: dict[str, int], minority_share: float) -> bool:
    """Both directions occur and the less common one is at least ``minority_share`` of the
    cards of the cell."""
    cards = sum(directions.values())
    minority = min(directions.get("positive", 0), directions.get("negative", 0))
    return minority > 0 and minority / cards >= minority_share


def _gaps(
    cards: list[Card],
    appraisals: list[Appraisal],
    directions: dict[str, int],
    minority_share: float,
    unplaced: bool,
) -> list[GapType]:
    if not cards:
        # A card with no effect may belong to this cell, so the cell is empty only without one.
        return [] if unplaced else [GapType.no_studies]
    gaps: list[GapType] = []
    if _conflicting(directions, minority_share):
        gaps.append(GapType.conflicting)
    if all(DESIGN_ORDER.index(a.design) >= _CROSS_SECTIONAL_RANK for a in appraisals):
        gaps.append(GapType.only_cross_sectional)
    if not any(a.population_match for a in appraisals):
        gaps.append(GapType.not_in_this_population)
    if appraisals and all(a.risk_of_bias == "high" for a in appraisals):
        gaps.append(GapType.high_risk_of_bias)
    if all(c.scope == "abstract" for c in cards):
        gaps.append(GapType.abstract_only)
    return gaps


_LEVELS = ("very_low", "low", "moderate", "high")
#: Fewer studies than this make the estimate imprecise.
MIN_STUDIES_FOR_PRECISION = 3
#: A share of the appraised cards at or above this downgrades for risk of bias or for a population
#: that is not the protocol's.
DOWNGRADE_SHARE = 0.5


def certainty_floor(
    strongest: Design | None,
    appraisals: list[Appraisal],
    gaps: list[GapType],
    study_count: int,
    mismatch_share: float | None,
) -> tuple[str | None, list[str]]:
    """The certainty a cell's evidence cannot rise above, and the downgrades that set it. The
    start is high for a randomized trial and low for every other design; each of risk of bias,
    inconsistency, indirectness and imprecision lowers it by one, down to very low. A cell with no
    study has none."""
    if strongest is None or study_count == 0:
        return None, []
    level = _LEVELS.index("high" if strongest is Design.rct else "low")
    reasons: list[str] = []
    high = sum(1 for a in appraisals if a.risk_of_bias == "high")
    if appraisals and high / len(appraisals) >= DOWNGRADE_SHARE:
        reasons.append(f"risk of bias: {high} of {len(appraisals)} cards high risk")
    if GapType.conflicting in gaps:
        reasons.append("inconsistency: the cards disagree on the direction")
    if mismatch_share is not None and mismatch_share >= DOWNGRADE_SHARE:
        reasons.append("indirectness: most cards study another population")
    if study_count < MIN_STUDIES_FOR_PRECISION:
        reasons.append(
            f"imprecision: {study_count} studies, fewer than {MIN_STUDIES_FOR_PRECISION}"
        )
    return _LEVELS[max(0, level - len(reasons))], reasons


def _mismatch_share(appraisals: list[Appraisal]) -> float | None:
    if not appraisals:
        return None
    return sum(1 for a in appraisals if not a.population_match) / len(appraisals)


#: Sources that must return hits for a cell before an empty cell is called a gap of the research.
MIN_SOURCES_FOR_GAP = 2


def _search_of_cell(
    search_log: list[dict[str, Any]] | None, exposure: Concept, outcome: Concept
) -> tuple[int | None, bool | None]:
    """How many sources returned hits, without an error, for a search string that names the cell,
    and whether any of those pages was full (hits at the limit, so more papers exist than the page
    shows). A source with zero hits did not show the cell has literature, so it does not count.
    Both are None when no search log was given."""
    if search_log is None:
        return None, None
    entries = [
        e
        for e in search_log
        if not e.get("error")
        and e.get("hits", 0) > 0
        and e.get("query")
        and names_cell(e["query"], exposure, outcome)
    ]
    capped = any(e["hits"] >= e.get("limit", e["hits"] + 1) for e in entries)
    return len({e["source"] for e in entries}), capped


def build_map(
    protocol: Protocol,
    cards: list[Card],
    appraisals: list[Appraisal],
    snapshot: dict | None,
    conflict_minority_share: float = HypothesisSettings().conflict_minority_share,
    search_log: list[dict[str, Any]] | None = None,
) -> EvidenceMap:
    appraisal_of = {a.card_id: a for a in appraisals}
    unplaced = sorted(c.card_id for c in cards if not c.effects)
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
            searched = _search_of_cell(search_log, exposure, outcome)
            gaps = _gaps(
                members,
                cell_appraisals,
                directions,
                conflict_minority_share,
                bool(unplaced),
            )
            mismatch = _mismatch_share(cell_appraisals)
            certainty, reasons = certainty_floor(
                strongest, cell_appraisals, gaps, len(members), mismatch
            )
            cells.append(
                MapCell(
                    exposure=exposure.key,
                    outcome=outcome.key,
                    card_ids=[c.card_id for c in members],
                    study_count=len(members),
                    directions=directions,
                    strongest_design=strongest,
                    risk_of_bias=dict(Counter(a.risk_of_bias for a in cell_appraisals)),
                    population_mismatch_share=mismatch,
                    testable=_testable(protocol, exposure.key, outcome.key, snapshot),
                    sources_answered=searched[0],
                    search_capped=searched[1],
                    gaps=gaps,
                    certainty=certainty,
                    certainty_reasons=reasons,
                )
            )
    return EvidenceMap(
        cells=cells,
        population_mismatch_share=_mismatch_share(
            [appraisal_of[c.card_id] for c in cards if c.card_id in appraisal_of]
        ),
        unplaced_card_ids=unplaced,
    )


def contribution_type(cell: MapCell) -> ContributionType:
    gaps = set(cell.gaps)
    if GapType.no_studies in gaps or cell.study_count == 0:
        # Without a no_studies gap, a card with no effect might belong to the cell, so nobody can
        # say it is empty. A thin or full search shows no gap either.
        unplaced = GapType.no_studies not in gaps
        answered = cell.sources_answered
        thin = answered is not None and answered < MIN_SOURCES_FOR_GAP
        if unplaced or thin or cell.search_capped:
            return ContributionType.search_limited
        return ContributionType.true_gap
    if GapType.conflicting in gaps:
        return ContributionType.conflict_resolution
    weak = {GapType.not_in_this_population, GapType.only_cross_sectional}
    if gaps & (weak | {GapType.high_risk_of_bias}):
        # Evidence that is all high risk cannot be replicated: a new study extends it.
        return ContributionType.extension
    return ContributionType.replication


def cell_sentence(cell: MapCell) -> str:
    """The certainty floor and the risk-of-bias count of a cell in plain words for the researcher
    who approves a selection."""
    if cell.certainty is None:
        return "no study in the cell"
    appraised = sum(cell.risk_of_bias.values())
    text = f"certainty floor {cell.certainty.replace('_', ' ')}"
    if cell.certainty_reasons:
        text += f" ({'; '.join(cell.certainty_reasons)})"
    return f"{text}; {cell.risk_of_bias.get('high', 0)} of {appraised} appraised cards high risk"


def prior_effect_range(
    cards: list[dict[str, Any]],
    card_ids: list[str],
    exposure: str,
    outcome: str,
    supported: set[tuple[str, int]] | None = None,
) -> dict[str, Any] | None:
    """The published effects of the cell in the cards a hypothesis cites, as one range, or None
    when no cited card reports a number for the pair. Effects of different measures cannot be
    compared, so the range is that of the measure most cards use (the first by name on a tie).
    Every number is one a card quotes; none comes from model text. With ``supported`` (the card id
    and 1-based number of each effect whose quote supports the claim), only those effects count."""
    values: dict[str, list[tuple[float, str]]] = {}
    for card in sorted(cards, key=lambda c: c["card_id"]):
        if card["card_id"] not in card_ids:
            continue
        for number, effect in enumerate(card.get("effects") or [], start=1):
            pair = (effect["exposure"], effect["outcome"]) == (exposure, outcome)
            if supported is not None and (card["card_id"], number) not in supported:
                continue
            if pair and effect.get("value") is not None:
                measure = " ".join(str(effect["measure"]).lower().split())
                values.setdefault(measure, []).append((effect["value"], card["card_id"]))
    if not values:
        return None
    measure = min(values, key=lambda m: (-len({c for _, c in values[m]}), m))
    found = values[measure]
    return {
        "measure": measure,
        "low": min(v for v, _ in found),
        "high": max(v for v, _ in found),
        "card_ids": sorted({c for _, c in found}),
    }


# -- harness: tool and contract check -------------------------------------------------------------


def _from_workspace(ws: Workspace) -> EvidenceMap | str:
    protocol, cards, appraisals = ws.get("protocol"), ws.get("cards"), ws.get("appraisals")
    missing = [
        name
        for name, value in (("protocol", protocol), ("cards", cards), ("appraisals", appraisals))
        if value is None
    ]
    if missing:
        return "Cannot build the map: " + ", ".join(missing) + " not stored yet."
    card_models = [Card.model_validate(c) for c in cards]
    # A check sees no settings, so the build stores the share it used.
    share = (ws.get("map_rules") or {}).get(
        "conflict_minority_share", HypothesisSettings().conflict_minority_share
    )
    return build_map(
        Protocol.model_validate(protocol),
        card_models,
        [Appraisal.model_validate(a) for a in appraisals],
        ws.get("snapshot"),
        share,
        ws.get("search_log"),
    )


class _NoArgs(BaseModel):
    pass


def _build_map_tool(ctx: Any, args: _NoArgs) -> dict[str, Any]:
    ws = current_workspace()
    ws.put(
        "map_rules",
        {"conflict_minority_share": ctx.settings.conflict_minority_share},
        Actor.code,
    )
    evidence_map = _from_workspace(ws)
    if isinstance(evidence_map, str):
        return {"error": evidence_map}
    ws.put("evidence_map", evidence_map.model_dump(mode="json"), Actor.agent)
    return {
        "cells": [
            {
                "exposure": c.exposure,
                "outcome": c.outcome,
                "study_count": c.study_count,
                "directions": c.directions,
                "gaps": [g.value for g in c.gaps],
                "risk_of_bias": c.risk_of_bias,
                "certainty": c.certainty,
                "population_mismatch_share": c.population_mismatch_share,
            }
            for c in evidence_map.cells
        ],
        "population_mismatch_share": evidence_map.population_mismatch_share,
        "cards_without_an_effect": len(evidence_map.unplaced_card_ids),
    }


def map_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "build_map",
                "Build the evidence map from the protocol, cards and appraisals. Counts, gaps, "
                "risk-of-bias counts and population mismatch come from code; call it again after "
                "the cards change.",
                _NoArgs,
                _build_map_tool,
            ),
            BUILD_MAP.name,
        )
    ]


def build_map_call(ws: Workspace) -> tuple[str, _NoArgs] | None:
    """The build of the map, when the cards and the appraisals are final and the stored map is
    missing or differs from them."""
    if not (check_cards(ws).ok and check_appraisal(ws).ok):
        return None
    return None if check_map(ws).ok else ("build_map", _NoArgs())


def check_map(ws: Workspace) -> CheckResult:
    stored = ws.get("evidence_map")
    if stored is None:
        return CheckResult(False, "the evidence map is not built; call build_map")
    built = _from_workspace(ws)
    if isinstance(built, str):
        return CheckResult(False, built)
    fresh = built.model_dump(mode="json")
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
    if len(stored_cells) != len(fresh_cells):
        return CheckResult(
            False,
            f"the map has {len(stored_cells)} cells but the protocol has {len(fresh_cells)}; "
            "call build_map again",
        )
    return CheckResult(False, "the map differs from the cards; call build_map again")
