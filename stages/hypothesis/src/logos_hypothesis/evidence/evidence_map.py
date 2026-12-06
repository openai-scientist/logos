"""The evidence map of a rapid review: one cell per exposure x outcome of the protocol, its gaps,
its risk-of-bias counts and the contribution a hypothesis in the cell would make. Pure code: every
count and every number is computed from the cards and appraisals."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping
from typing import Any, Literal

from logos_contract.actions import ActionGroup, ActionType
from logos_contract.artifacts.evidence import CERTAINTY
from logos_contract.handoff import ContributionType
from logos_engine import Tool
from logos_engine.harness import Actor, CheckResult, HarnessTool, Workspace, current_workspace
from pydantic import BaseModel, Field

from logos_hypothesis import live_events
from logos_hypothesis.evidence.concept import CONCEPT_MATCH
from logos_hypothesis.evidence.protocol import names_cell
from logos_hypothesis.settings import HypothesisSettings

from .models import (
    DESIGN_ORDER,
    Appraisal,
    Card,
    ColumnPair,
    Concept,
    Design,
    Effect,
    EvidenceMap,
    GapType,
    MapCell,
    Protocol,
    direction_std,
    kept_for,
)

BUILD_MAP = ActionType(name="hypothesis.build_map", group=ActionGroup.read_compute)

_CROSS_SECTIONAL_RANK = DESIGN_ORDER.index(Design.cross_sectional)


# -- the map --------------------------------------------------------------------------------------


def _card_direction(effects: list[Effect]) -> str | None:
    """The direction of a card on the good side of the outcome; None when every effect is
    descriptive."""
    directions = {d for d in map(direction_std, effects) if d is not None}
    if not directions:
        return None
    return directions.pop() if len(directions) == 1 else "mixed"


def _column_directions(cards: list[Card], exposure: str, outcome: str) -> dict[str, dict[str, int]]:
    """For each exposure column the effects of the cell name, the cards by direction. An effect
    that names no column belongs to no column, so it cannot oppose one."""
    by_column: dict[str, dict[str, int]] = {}
    for card in cards:
        effects = [e for e in card.effects if (e.exposure, e.outcome) == (exposure, outcome)]
        for column in sorted({e.exposure_column for e in effects if e.exposure_column}):
            direction = _card_direction([e for e in effects if e.exposure_column == column])
            if direction is not None:
                counts = by_column.setdefault(column, {})
                counts[direction] = counts.get(direction, 0) + 1
    return by_column


def _card_side(cards: list[Card], exposure: str, outcome: str) -> str | None:
    """The side the cell's effects call good for the outcome: ``down`` or ``up`` when more effects
    say so than the other, else None."""
    goods = Counter(
        e.outcome_good
        for card in cards
        for e in card.effects
        if (e.exposure, e.outcome) == (exposure, outcome)
    )
    if goods["down"] > goods["up"]:
        return "down"
    return "up" if goods["up"] > goods["down"] else None


def _read_sides(
    cards: list[Card], exposure: str, outcome: str, proposed: str | None
) -> tuple[bool, bool]:
    """``(falling_is_good, direction_unclear)`` of a cell. The cards' side is used when no side was
    proposed for the outcome or the proposal agrees; when they differ the cell is not flipped and is
    marked unclear. A proposal alone, with no card side to meet it, changes nothing."""
    side = _card_side(cards, exposure, outcome)
    differs = proposed is not None and side is not None and proposed != side
    return side == "down" and not differs, differs


def _testable(
    protocol: Protocol, exposure: str, outcome: str, snapshot: dict | None
) -> bool | None:
    if snapshot is None:
        return None
    exposure_columns = next(c.columns for c in protocol.exposures if c.key == exposure)
    outcome_columns = next(c.columns for c in protocol.outcomes if c.key == outcome)
    if not exposure_columns or not outcome_columns:
        return False
    # a pair the dataset stage can only describe stays testable: its claim is held at a
    # description, by the risk written on its hypothesis and by the ceiling the next stages read
    known = {row.get("column") for row in snapshot.get("dictionary", [])}
    return {*exposure_columns, *outcome_columns} <= known


def _conflicting(directions: dict[str, int], minority_share: float) -> bool:
    """On one exposure column both directions occur and the less common one is at least
    ``minority_share`` of the cards that point one way or the other."""
    positive, negative = directions.get("positive", 0), directions.get("negative", 0)
    minority = min(positive, negative)
    return minority > 0 and minority / (positive + negative) >= minority_share


#: Words of a measure that say the exposure was cut into groups, so the number gives no size or
#: shape along the exposure.
_DICHOTOMISED = re.compile(
    r"dichotom|binary|median split|above|below|cut ?off|tertile|quartile|quintile"
    r"|\b(?:high|low)\s*(?:vs\.?|versus)\s*(?:high|low)\b"
)


def _has_magnitude(cards: list[Card], exposure: str, outcome: str) -> bool:
    """Whether a card of the cell reports an effect number that is not from a dichotomised
    exposure."""
    return any(
        e.value is not None and not _DICHOTOMISED.search(e.measure.lower())
        for card in cards
        for e in card.effects
        if (e.exposure, e.outcome) == (exposure, outcome)
    )


def _gaps(
    cards: list[Card],
    appraisals: list[Appraisal],
    by_column: dict[str, dict[str, int]],
    minority_share: float,
    unplaced: bool,
    pair: tuple[str, str],
) -> list[GapType]:
    if not cards:
        # A card with no effect may belong to this cell, so the cell is empty only without one.
        return [] if unplaced else [GapType.no_studies]
    gaps: list[GapType] = []
    if any(_conflicting(counts, minority_share) for counts in by_column.values()):
        gaps.append(GapType.conflicting)
    if all(DESIGN_ORDER.index(a.design) >= _CROSS_SECTIONAL_RANK for a in appraisals):
        gaps.append(GapType.only_cross_sectional)
    if not any(a.population_match for a in appraisals):
        gaps.append(GapType.not_in_this_population)
    if appraisals and all(a.risk_of_bias == "high" for a in appraisals):
        gaps.append(GapType.high_risk_of_bias)
    if not _has_magnitude(cards, *pair):
        gaps.append(GapType.magnitude_shape)
    return gaps


#: The certainty words from the least to the most certain.
_LEVELS = tuple(reversed(CERTAINTY))
#: Fewer studies than this make the estimate imprecise.
MIN_STUDIES_FOR_PRECISION = 3
#: A share of the appraised cards at or above this downgrades for risk of bias or for a population
#: that is not the protocol's.
DOWNGRADE_SHARE = 0.5


def certainty_ceiling(
    strongest: Design | None,
    appraisals: list[Appraisal],
    gaps: list[GapType],
    study_count: int,
    mismatch_share: float | None,
    abstracts_only: bool,
    indirect_share: float | None = None,
    lifted: Mapping[str, str] | None = None,
) -> tuple[str | None, list[str], list[dict[str, str]]]:
    """The certainty a cell's evidence cannot rise above, the downgrades that set it and those the
    researcher lifted. The start is high for a randomized trial and low for every other design;
    each of risk of bias, opposite directions, indirectness, imprecision and a reading of
    abstracts alone lowers it by one, down to very low. ``lifted`` holds, by the domain of a
    downgrade (its words before the colon), the researcher's note on why it is not serious here:
    such a downgrade lowers nothing and is returned apart with the note. A cell with no study has
    none."""
    if strongest is None or study_count == 0:
        return None, [], []
    level = _LEVELS.index("high" if strongest is Design.rct else "low")
    reasons: list[str] = []
    high = sum(1 for a in appraisals if a.risk_of_bias == "high")
    if appraisals and high / len(appraisals) >= DOWNGRADE_SHARE:
        reasons.append(f"risk of bias: {high} of {len(appraisals)} cards high risk")
    if GapType.conflicting in gaps:
        reasons.append("opposite directions: the cards of one exposure column disagree")
    if mismatch_share is not None and mismatch_share >= DOWNGRADE_SHARE:
        reasons.append("indirectness: most cards study another population")
    elif indirect_share is not None and indirect_share >= DOWNGRADE_SHARE:
        reasons.append(
            "indirectness: most cards measure the construct another way or by an intervention"
        )
    if study_count < MIN_STUDIES_FOR_PRECISION:
        reasons.append(
            f"imprecision: {study_count} {'study' if study_count == 1 else 'studies'}, "
            f"fewer than {MIN_STUDIES_FOR_PRECISION}"
        )
    if abstracts_only:
        reasons.append("abstracts only: no card of the cell was read from a full text")
    notes = lifted or {}
    kept = [r for r in reasons if downgrade_domain(r) not in notes]
    gone = [{"reason": r, "note": notes[downgrade_domain(r)]} for r in reasons if r not in kept]
    return _LEVELS[max(0, level - len(kept))], kept, gone


def downgrade_domain(reason: str) -> str:
    """The domain of a downgrade reason, such as ``risk of bias`` or ``imprecision``."""
    return reason.partition(":")[0].strip()


def _mismatch_share(appraisals: list[Appraisal]) -> float | None:
    if not appraisals:
        return None
    return sum(1 for a in appraisals if not a.population_match) / len(appraisals)


#: Sources that must return hits for a cell before an empty cell is called a gap of the research.
MIN_SOURCES_FOR_GAP = 2


def _search_of_cell(
    search_log: list[dict[str, Any]] | None, exposure: Concept, outcome: Concept
) -> tuple[int | None, bool | None, set[str] | None]:
    """How many sources returned hits, without an error, for a search string that names the cell,
    whether any of those pages was full (hits at the limit, so more papers exist than the page
    shows), and the ids of the records those pages returned. A source with zero hits did not show
    the cell has literature, so it does not count. All are None when no search log was given; the
    ids are None when the log records none."""
    if search_log is None:
        return None, None, None
    entries = [
        e
        for e in search_log
        if not e.get("error")
        and e.get("hits", 0) > 0
        and e.get("query")
        and names_cell(e["query"], exposure, outcome)
    ]
    capped = any(e["hits"] >= e.get("limit", e["hits"] + 1) for e in entries)
    returned = (
        {i for e in entries for i in e.get("record_ids") or []}
        if any("record_ids" in e for e in search_log)
        else None
    )
    return len({e["source"] for e in entries}), capped, returned


def _may_belong(
    unplaced: list[Card],
    search_log: list[dict[str, Any]] | None,
    exposure: Concept,
    outcome: Concept,
) -> bool:
    """Whether a card with no effect may belong to the cell: its record came back for a search
    string that names the cell. A log that records no ids cannot say, so any such card may."""
    if search_log is None or not any(e.get("record_ids") for e in search_log):
        return bool(unplaced)
    found = {
        record_id
        for e in search_log
        if e.get("query") and names_cell(e["query"], exposure, outcome)
        for record_id in e.get("record_ids") or []
    }
    return any(c.record_id in found for c in unplaced)


def _column_pairs(
    exposure: Concept,
    outcome: Concept,
    members: list[Card],
    appraisal_of: dict[str, Appraisal],
    minority_share: float,
    unplaced: bool,
) -> list[ColumnPair]:
    """The column pairs of a cell, each with the cards whose effects name its exposure column. A
    card of the cell that names no column may be about any pair, so no pair is called empty beside
    one."""
    keys = (exposure.key, outcome.key)
    effects = [(c, e) for c in members for e in c.effects if (e.exposure, e.outcome) == keys]
    unnamed = any(e.exposure_column is None for _, e in effects)
    pairs: list[ColumnPair] = []
    for column in exposure.columns:
        cards = [
            m for m in members if any(c is m and e.exposure_column == column for c, e in effects)
        ]
        counts = _column_directions(cards, *keys).get(column, {})
        gaps = _gaps(
            cards,
            [appraisal_of[c.card_id] for c in cards if c.card_id in appraisal_of],
            {column: counts},
            minority_share,
            unplaced or unnamed,
            keys,
        )
        pairs += [
            ColumnPair(
                exposure_column=column,
                outcome_column=target,
                card_ids=[c.card_id for c in cards],
                study_count=len(cards),
                directions=counts,
                gaps=gaps,
            )
            for target in outcome.columns
        ]
    return pairs


def pair_view(cell: MapCell, pair: ColumnPair) -> MapCell:
    """The cell as one of its column pairs sees it: the cards and gaps of the pair, the search of
    the cell, since a search is run for concepts."""
    return cell.model_copy(
        update={
            "card_ids": pair.card_ids,
            "study_count": pair.study_count,
            "directions": pair.directions,
            "gaps": pair.gaps,
            "pairs": [],
        }
    )


def cell_for_columns(cell: MapCell, variables: dict[str, list[str]] | None) -> MapCell:
    """The view of the first column pair a hypothesis reads, or the cell when it reads none."""
    wanted = variables or {}
    for pair in cell.pairs:
        if pair.exposure_column in wanted.get("exposure", []) and (
            pair.outcome_column in wanted.get("outcome", [])
        ):
            return pair_view(cell, pair)
    return cell


def build_map(
    protocol: Protocol,
    cards: list[Card],
    appraisals: list[Appraisal],
    snapshot: dict | None,
    conflict_minority_share: float = HypothesisSettings().conflict_minority_share,
    search_log: list[dict[str, Any]] | None = None,
    outcome_sides: Mapping[str, str] | None = None,
    screened: set[str] | None = None,
    related: Mapping[tuple[str, str], list[str]] | None = None,
    indirect: Mapping[tuple[str, str], list[str]] | None = None,
    unextracted: Mapping[str, list[str]] | None = None,
    lifted: Mapping[tuple[str, str], Mapping[str, str]] | None = None,
) -> EvidenceMap:
    """``screened`` holds the ids of the records that have a screening; with a search log that
    records ids, each cell counts the records its search returned that were never screened.
    ``related`` holds, for an (exposure, outcome) pair, the cards with a result the concept check
    judged to be another construct (``related_cards``); a cell lists them apart from its own.
    ``indirect`` holds, for a pair, the cards with a result the concept check judged to measure the
    same construct another way (``indirect_cards``); they stay in the cell, labelled, and lower its
    certainty when they are most of it. ``lifted`` holds, for a pair, the downgrades the researcher
    judged not serious, by domain, with their note (``certainty_ceiling``)."""
    appraisal_of = {a.card_id: a for a in appraisals}
    no_effect = [c for c in cards if not c.effects]
    unplaced = sorted(c.card_id for c in no_effect)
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
                if direction is not None:
                    directions[direction] = directions.get(direction, 0) + 1
            strongest = min(
                (a.design for a in cell_appraisals), key=DESIGN_ORDER.index, default=None
            )
            searched = _search_of_cell(search_log, exposure, outcome)
            may_belong = _may_belong(no_effect, search_log, exposure, outcome)
            gaps = _gaps(
                members,
                cell_appraisals,
                _column_directions(members, exposure.key, outcome.key),
                conflict_minority_share,
                may_belong,
                (exposure.key, outcome.key),
            )
            falling, unclear = _read_sides(
                members, exposure.key, outcome.key, (outcome_sides or {}).get(outcome.key)
            )
            mismatch = _mismatch_share(cell_appraisals)
            member_ids = {c.card_id for c in members}
            indirect_ids = sorted(
                set((indirect or {}).get((exposure.key, outcome.key), [])) & member_ids
            )
            certainty, reasons, gone = certainty_ceiling(
                strongest,
                cell_appraisals,
                gaps,
                len(members),
                mismatch,
                all(c.scope == "abstract" for c in members),
                len(indirect_ids) / len(members) if members else None,
                (lifted or {}).get((exposure.key, outcome.key)),
            )
            cells.append(
                MapCell(
                    exposure=exposure.key,
                    outcome=outcome.key,
                    card_ids=[c.card_id for c in members],
                    related_card_ids=sorted(
                        set((related or {}).get((exposure.key, outcome.key), []))
                        - {c.card_id for c in members}
                    ),
                    indirect_card_ids=indirect_ids,
                    study_count=len(members),
                    directions=directions,
                    falling_is_good=falling,
                    direction_unclear=unclear,
                    strongest_design=strongest,
                    risk_of_bias=dict(Counter(a.risk_of_bias for a in cell_appraisals)),
                    population_mismatch_share=mismatch,
                    testable=_testable(protocol, exposure.key, outcome.key, snapshot),
                    sources_answered=searched[0],
                    search_capped=searched[1],
                    unscreened=(
                        len(searched[2] - screened)
                        if searched[2] is not None and screened is not None
                        else None
                    ),
                    unextracted=sum(
                        f"{exposure.key} x {outcome.key}" in judged_cells
                        or record_id in (searched[2] or ())
                        or searched[2] is None
                        for record_id, judged_cells in (unextracted or {}).items()
                    ),
                    gaps=gaps,
                    certainty=certainty,
                    certainty_reasons=reasons,
                    certainty_lifted=gone,
                    pairs=_column_pairs(
                        exposure,
                        outcome,
                        members,
                        appraisal_of,
                        conflict_minority_share,
                        may_belong,
                    ),
                )
            )
    return EvidenceMap(
        cells=cells,
        population_mismatch_share=_mismatch_share(
            [appraisal_of[c.card_id] for c in cards if c.card_id in appraisal_of]
        ),
        unplaced_card_ids=unplaced,
    )


#: The four reasons a gap can stay open, after the framework of Robinson, Saldanha and McKoy
#: (2011), in the words the researcher reads.
GAP_REASON_WORDS = {
    "insufficient": "too little or too imprecise information",
    "biased": "the information is at risk of bias",
    "inconsistent": "the results disagree, or whether they agree is not known",
    "not_right": "the information is not about this population",
}


def not_read(cell: MapCell) -> str:
    """Why the search did not read the literature of a cell with no study, in plain words; empty
    when it did (a true gap). Each reason is a fact of the cell, never a threshold of taste."""
    if GapType.no_studies not in cell.gaps:
        return "a card with no placed effect may belong here"
    answered = cell.sources_answered
    if answered is not None and answered < MIN_SOURCES_FOR_GAP:
        sources = "search source" if answered == 1 else "search sources"
        return f"{answered} {sources} returned results for it, and we need {MIN_SOURCES_FOR_GAP}"
    if cell.unscreened:
        return f"the search returned {cell.unscreened} records for it that were never screened"
    if cell.unextracted:
        return f"{cell.unextracted} included records that may bear on it have no evidence card"
    if cell.search_capped:
        return "a page of its search was full, so records beyond the page were never seen"
    return ""


def gap_reasons(cell: MapCell) -> list[str]:
    """Why a cell or column pair stays open. Every reason is read from the gaps code set."""
    gaps = set(cell.gaps)
    reasons: list[str] = []
    if gaps & {GapType.no_studies, GapType.magnitude_shape} or (
        cell.study_count < MIN_STUDIES_FOR_PRECISION
    ):
        reasons.append("insufficient")
    if gaps & {GapType.high_risk_of_bias, GapType.only_cross_sectional}:
        reasons.append("biased")
    if GapType.conflicting in gaps or cell.study_count == 1:
        reasons.append("inconsistent")
    if GapType.not_in_this_population in gaps:
        reasons.append("not_right")
    return reasons


def contribution_type(cell: MapCell) -> ContributionType:
    """What a study on this cell or column pair would add. True gap: no study, at least two
    sources answered the search, no page of theirs was full, and every record they returned was
    screened. Search limited: no study, but the search did not read the cell's literature - a card
    may belong here, too few sources answered, a full page left records unseen, or records it
    returned were never screened. A study is only absent from what the search read."""
    gaps = set(cell.gaps)
    if GapType.no_studies in gaps or cell.study_count == 0:
        if not_read(cell):
            return ContributionType.search_limited
        return ContributionType.true_gap
    if GapType.conflicting in gaps:
        return ContributionType.conflict_resolution
    weak = {GapType.not_in_this_population, GapType.only_cross_sectional}
    if gaps & (weak | {GapType.high_risk_of_bias}):
        # Evidence that is all high risk cannot be replicated: a new study extends it.
        return ContributionType.extension
    return ContributionType.replication


#: The measures whose sizes can be put side by side, with every spelling the cards use. A measure
#: not listed (a p-value, a test statistic, a share of respondents, a raw mean difference) is
#: "unclear": its direction counts, its number never enters a size figure.
_MEASURE_SPELLINGS: dict[str, tuple[str, ...]] = {
    "correlation": (
        "correlation",
        "correlation coefficient",
        "pearson correlation",
        "pearson correlation coefficient",
        "pearson r",
        "pearson's r",
        "spearman correlation",
        "spearman rho",
        "spearman's rho",
        "r",
    ),
    "standardized mean difference": (
        "standardized mean difference",
        "standardised mean difference",
        "smd",
        "cohen d",
        "cohen's d",
        "cohens d",
        "hedges g",
        "hedges' g",
        "d",
    ),
    "odds ratio": ("odds ratio", "adjusted odds ratio", "or", "aor"),
    "risk ratio": ("risk ratio", "relative risk", "adjusted risk ratio", "rr"),
    "hazard ratio": ("hazard ratio", "adjusted hazard ratio", "hr", "ahr"),
}
_MEASURE_OF = {
    spelling: family for family, names in _MEASURE_SPELLINGS.items() for spelling in names
}
UNCLEAR = "unclear"


def measure_family(measure: str) -> str:
    """The comparable measure a card's free-text measure names, or "unclear" when no fixed
    spelling matches. Nothing is guessed."""
    return _MEASURE_OF.get(" ".join(str(measure).lower().replace("-", " ").split()), UNCLEAR)


def prior_effect_range(
    cards: list[dict[str, Any]],
    card_ids: list[str],
    exposure: str,
    outcome: str,
    supported: set[tuple[str, int]] | None = None,
    exposure_columns: list[str] | None = None,
    indirect_ids: set[str] | None = None,
    *,
    excluded: set[tuple[str, int]] | None = None,
) -> dict[str, Any] | None:
    """The published effects of the cell in the cards a hypothesis cites, as one range, or None
    when no cited card reports a number for the pair in a measure that can be compared. Effects
    of different measures cannot be compared, so the range is that of the measure family most
    cards use (the first by name on a tie); an effect whose measure is not in the allow-list adds
    no number. Every number is one a card quotes; none comes from model text. With ``supported``
    (the card id and 1-based number of each effect whose quote supports the claim), only those
    effects count. With ``exposure_columns``, an effect that names another column is left out; one
    that names no column may be about any of them, so it stays. With ``indirect_ids`` (the cards
    of another population or a narrower construct), the range says which of its cards are indirect
    and is marked ``indirect`` when every one of them is. ``excluded`` holds effects unavailable
    as magnitudes for the question."""
    values: dict[str, list[tuple[float, str]]] = {}
    for card in sorted(cards, key=lambda c: c["card_id"]):
        if card["card_id"] not in card_ids:
            continue
        for number, effect in enumerate(card.get("effects") or [], start=1):
            pair = (effect["exposure"], effect["outcome"]) == (exposure, outcome)
            source = (card["card_id"], number)
            if source in (excluded or ()) or (supported is not None and source not in supported):
                continue
            named = effect.get("exposure_column")
            if exposure_columns is not None and named is not None and named not in exposure_columns:
                continue
            # a number for the low end of the exposure ("failing" against "passing") is a size of
            # the opposite contrast, on its own scale: it guides the direction only
            if effect.get("exposure_low_end"):
                continue
            if pair and effect.get("value") is not None:
                measure = measure_family(effect["measure"])
                if measure != UNCLEAR:
                    values.setdefault(measure, []).append((effect["value"], card["card_id"]))
    if not values:
        return None
    measure = min(values, key=lambda m: (-len({c for _, c in values[m]}), m))
    found = values[measure]
    used = sorted({c for _, c in found})
    out: dict[str, Any] = {
        "measure": measure,
        "low": min(v for v, _ in found),
        "high": max(v for v, _ in found),
        "card_ids": used,
    }
    # the effect nearest zero, with the card that quotes it and whether that card is indirect, so a
    # size taken from the range names its own card and its own standing
    value, card_id = min(found, key=lambda f: (abs(f[0]), f[1]))
    out["smallest"] = {
        "value": value,
        "card_id": card_id,
        "indirect": card_id in (indirect_ids or set()),
    }
    if indirect_ids and (flagged := [c for c in used if c in indirect_ids]):
        out["indirect_card_ids"] = flagged
        out["indirect"] = len(flagged) == len(used)
    return out


def indirect_card_ids(
    appraisals: list[dict[str, Any]] | None, concepts: list[dict[str, Any]] | None
) -> set[str]:
    """The cards that bear on the question only indirectly: the appraisal says the study's
    population is not the review's, or the concept check says an effect measures a narrower
    construct than the concept or the same construct another way (indirect). Code reads both from
    the stored checks; it judges nothing."""
    ids = {a["card_id"] for a in appraisals or [] if not a.get("population_match", True)}
    ids.update(
        s["card_id"]
        for s in concepts or []
        if any(e["verdict"] in ("narrower", "indirect") for e in s.get("effects") or [])
    )
    return ids


def size_exclusions(concepts: list[dict[str, Any]] | None) -> set[tuple[str, int]]:
    """An indirect effect can guide a prediction while its reported size stays at the source."""
    return {
        (row["card_id"], effect["effect"])
        for row in concepts or []
        for effect in row.get("effects") or []
        if effect["verdict"] == "indirect" and effect.get("size_transferable") is False
    }


_WILSON_Z = 1.959964  # 95%


def _wilson(successes: int, total: int) -> tuple[float, float]:
    """The 95% Wilson score interval of a share. It keeps its coverage for the few cards a cell
    holds and never leaves [0, 1], where the Wald interval fails."""
    p = successes / total
    z2 = _WILSON_Z**2
    centre = (p + z2 / (2 * total)) / (1 + z2 / total)
    half = _WILSON_Z * ((p * (1 - p) / total + z2 / (4 * total**2)) ** 0.5) / (1 + z2 / total)
    return max(0.0, centre - half), min(1.0, centre + half)


#: The card directions a prediction counts as "in the planned direction".
_PLANNED: dict[str, tuple[str, ...]] = {
    "> 0": ("positive",),
    "< 0": ("negative",),
    "!= 0": ("positive", "negative"),
    "≈ 0": ("null",),
}


def _planned_on_good_side(prediction: str | None, falling_is_good: bool) -> tuple[str, ...] | None:
    """The card directions a prediction on the outcome column counts as planned. Cards read on the
    good side of the outcome, so where a fall is good a rise of the column is the bad side. None
    when the prediction is not one of the four."""
    planned = _PLANNED.get(prediction or "")
    if planned is not None and falling_is_good:
        flip = {"positive": "negative", "negative": "positive"}
        return tuple(flip.get(d, d) for d in planned)
    return planned


def prediction_is_shared(cell: MapCell, prediction: str | None) -> bool:
    """Whether at least half of the cell's cards with a clear direction point the way a prediction
    on the outcome column says. A prediction that is not one of the four says nothing, so nothing
    opposes it."""
    planned = _planned_on_good_side(prediction, cell.falling_is_good)
    if planned is None:
        return True
    clear = sum(cell.directions.get(d, 0) for d in ("positive", "negative", "null"))
    return clear > 0 and 2 * sum(cell.directions.get(d, 0) for d in planned) >= clear


def literature_summary(
    cards: list[dict[str, Any]],
    exposure: str,
    outcome: str,
    prediction: str | None,
    falling_is_good: bool = False,
    direction_unclear: bool = False,
) -> dict[str, Any]:
    """The direction of each given card that reports the pair, read on the good side of the
    outcome and counted by code (vote counting by direction of effect, with no regard to
    significance). A card whose effects for the pair disagree is "unclear"; a card with only
    descriptive results relates nothing and is not counted. The share in the planned direction is
    over those cards, unclear ones included, with its Wilson interval; both are None when the
    prediction is not one of the four, or when the cell's direction is unclear (the cards' good
    side and the outcome's proposed one disagree, so no share can say which way is planned).
    ``falling_is_good`` is the reading of the hypothesis's cell.
    Size figures are those of ``prior_effect_range`` and are not repeated here."""
    counts = {"positive": 0, "negative": 0, "null": 0, UNCLEAR: 0}
    members: list[str] = []
    for card in sorted(cards, key=lambda c: c["card_id"]):
        direction = _card_direction(
            [
                Effect.model_validate(e)
                for e in card.get("effects") or []
                if (e["exposure"], e["outcome"]) == (exposure, outcome)
            ]
        )
        if direction is None:
            continue
        members.append(card["card_id"])
        counts[direction if direction in counts else UNCLEAR] += 1
    planned = None if direction_unclear else _planned_on_good_side(prediction, falling_is_good)
    share = interval = None
    if planned and members:
        agreeing = sum(counts[d] for d in planned)
        share = agreeing / len(members)
        interval = [round(v, 4) for v in _wilson(agreeing, len(members))]
    return {
        "card_ids": members,
        "counts": counts,
        "prediction": prediction,
        "share_in_planned_direction": share,
        "interval": interval,
        "interval_method": "wilson 95%",
    }


# -- harness: tool and contract check -------------------------------------------------------------


def refuted_effects(
    support: list[dict[str, Any]] | None, concepts: list[dict[str, Any]] | None = None
) -> set[tuple[str, int]]:
    """The effects (card id, position from 1) whose quote the support check judged ``no`` or that
    the concept check judged ``different``."""
    return {
        (s["card_id"], e["effect"])
        for s in support or []
        for e in s.get("effects") or []
        if e["verdict"] == "no"
    } | {
        (s["card_id"], e["effect"])
        for s in concepts or []
        for e in s.get("effects") or []
        if e["verdict"] == "different"
    }


def placed_effects(
    cards: list[Card],
    support: list[dict[str, Any]] | None,
    concepts: list[dict[str, Any]] | None = None,
) -> list[Card]:
    """``cards`` without the effects whose quote the support check judged ``no`` and without the
    effects the concept check judged ``different``: a quote that says nothing of the claim, or a
    result about another construct than the concept, places no study in a cell. The card keeps
    its effects; a card left with none is unplaced. A partial or narrower verdict and an unchecked
    effect stay."""
    refuted = refuted_effects(support, concepts)
    return [
        c.model_copy(
            update={
                "effects": [
                    e for n, e in enumerate(c.effects, start=1) if (c.card_id, n) not in refuted
                ]
            }
        )
        for c in cards
    ]


def related_cards(
    cards: list[Card],
    support: list[dict[str, Any]] | None,
    concepts: list[dict[str, Any]] | None,
) -> dict[tuple[str, str], list[str]]:
    """For each (exposure, outcome) pair, the ids of the cards with an effect the concept check
    judged ``different`` whose quote the support check did not refute. The effect stays out of
    every count (``placed_effects``); the card is kept as a related study, with the judge's reason
    in the stored check."""
    refuted = {
        (s["card_id"], e["effect"])
        for s in support or []
        for e in s.get("effects") or []
        if e["verdict"] == "no"
    }
    different = {
        (s["card_id"], e["effect"])
        for s in concepts or []
        for e in s.get("effects") or []
        if e["verdict"] == "different"
    }
    found: dict[tuple[str, str], set[str]] = {}
    for card in cards:
        for n, effect in enumerate(card.effects, start=1):
            if (card.card_id, n) in different and (card.card_id, n) not in refuted:
                found.setdefault((effect.exposure, effect.outcome), set()).add(card.card_id)
    return {pair: sorted(ids) for pair, ids in found.items()}


def indirect_cards(
    cards: list[Card],
    support: list[dict[str, Any]] | None,
    concepts: list[dict[str, Any]] | None,
) -> dict[tuple[str, str], list[str]]:
    """For each (exposure, outcome) pair, the ids of the cards with an effect the concept check
    judged ``indirect`` whose quote the support check did not refute: the same construct, measured
    another way or by an intervention. The effect stays placed in the cell; the card is labelled."""
    refuted = {
        (s["card_id"], e["effect"])
        for s in support or []
        for e in s.get("effects") or []
        if e["verdict"] == "no"
    }
    judged = {
        (s["card_id"], e["effect"])
        for s in concepts or []
        for e in s.get("effects") or []
        if e["verdict"] == "indirect"
    }
    found: dict[tuple[str, str], set[str]] = {}
    for card in cards:
        for n, effect in enumerate(card.effects, start=1):
            if (card.card_id, n) in judged and (card.card_id, n) not in refuted:
                found.setdefault((effect.exposure, effect.outcome), set()).add(card.card_id)
    return {pair: sorted(ids) for pair, ids in found.items()}


def _from_workspace(ws: Workspace, *, partial: bool = False) -> EvidenceMap | str:
    protocol, cards, appraisals = ws.get("protocol"), ws.get("cards"), ws.get("appraisals")
    missing = [
        name
        for name, value in (("protocol", protocol), ("cards", cards), ("appraisals", appraisals))
        if value is None and (not partial or name == "protocol")
    ]
    if missing:
        return "Cannot build the map: " + ", ".join(missing) + " not stored yet."
    # a card whose findings the researcher set aside at a check is read by no cell
    aside = set_aside_cards(ws)
    all_cards = [Card.model_validate(c) for c in cards or [] if c["card_id"] not in aside]
    card_models = placed_effects(all_cards, ws.get("quote_support"), ws.get(CONCEPT_MATCH))
    related = related_cards(all_cards, ws.get("quote_support"), ws.get(CONCEPT_MATCH))
    # A check sees no settings, so the build stores the share it used.
    share = (ws.get("map_rules") or {}).get(
        "conflict_minority_share", HypothesisSettings().conflict_minority_share
    )
    extracted = {c.record_id for c in all_cards}
    screening = ws.get("screening") or []
    return build_map(
        Protocol.model_validate(protocol),
        card_models,
        [Appraisal.model_validate(a) for a in appraisals or []],
        ws.get("snapshot"),
        share,
        ws.get("search_log"),
        ws.get("outcome_sides"),
        {s["record_id"] for s in screening},
        related,
        indirect_cards(all_cards, ws.get("quote_support"), ws.get(CONCEPT_MATCH)),
        {
            s["record_id"]: kept_for(s)[0]
            for s in screening
            if s["include"] and s["record_id"] not in extracted
        },
        lifted_downgrades(ws),
    )


#: The workspace object of the researcher's checks: ``screening`` (one entry per check put),
#: ``set_aside`` (card id -> the researcher's note), ``confirmed`` (card ids whose findings they
#: confirmed), ``findings_asked`` (card ids shown), ``lifted`` (``"exposure x outcome"`` -> domain
#: -> note) and ``certainty_asked`` (the downgrades shown, ``"exposure x outcome|domain"``).
CHECKS = "researcher_checks"


def set_aside_cards(ws: Workspace) -> dict[str, str]:
    """The cards whose findings the researcher said do not match the paper, with their note."""
    return dict((ws.get(CHECKS) or {}).get("set_aside") or {})


def lifted_downgrades(ws: Workspace) -> dict[tuple[str, str], dict[str, str]]:
    """The downgrades the researcher judged not serious, by (exposure, outcome) and domain."""
    found: dict[tuple[str, str], dict[str, str]] = {}
    for cell, domains in ((ws.get(CHECKS) or {}).get("lifted") or {}).items():
        exposure, _, outcome = cell.partition(" x ")
        found[(exposure, outcome)] = dict(domains)
    return found


def keep_partial_map(ws: Workspace) -> None:
    """Give later work the evidence stored so far, without guessing outcome directions."""
    if check_map(ws).ok:
        return
    found = _from_workspace(ws, partial=True)
    if not isinstance(found, str):
        ws.put("evidence_map", found.model_dump(mode="json"), Actor.code)


class OutcomeSide(BaseModel):
    outcome: str  # a key of an outcome concept of the protocol
    #: Which way of the outcome column is good for those studied.
    good: Literal["up", "down", "neither"]


class BuildMapArgs(BaseModel):
    #: The good side of each outcome concept, written once from the dictionary meaning of the
    #: column. It is a proposal: the cards' own side is used when they agree with it.
    outcome_sides: list[OutcomeSide] = Field(default_factory=list)


def _side_problem(ws: Workspace, args: BuildMapArgs) -> str | None:
    """A side for a concept the protocol lacks, or the first build that leaves an outcome concept
    without a side (when no complete set is stored)."""
    known = {o["key"] for o in (ws.get("protocol") or {}).get("outcomes") or []}
    if unknown := sorted({s.outcome for s in args.outcome_sides} - known):
        return f"these are not outcome concepts of the protocol: {', '.join(unknown)}"
    given = {s.outcome for s in args.outcome_sides} | set(ws.get("outcome_sides") or {})
    if missing := sorted(known - given):
        return (
            f"no side was given for these outcome concepts: {', '.join(missing)}. Call build_map "
            "again with outcome_sides holding one entry for each outcome concept of the protocol: "
            "up, down or neither is good for those studied, read from the meaning of the column."
        )
    return None


def _build_map_tool(ctx: Any, args: BuildMapArgs) -> dict[str, Any]:
    ws = current_workspace()
    if problem := _side_problem(ws, args):
        return {"error": problem}
    if args.outcome_sides:
        # A later call adds to or changes the stored sides; it never drops the others.
        sides = dict(ws.get("outcome_sides") or {})
        sides.update({s.outcome: s.good for s in args.outcome_sides})
        ws.put("outcome_sides", sides, Actor.agent)
    ws.put(
        "map_rules",
        {"conflict_minority_share": ctx.settings.conflict_minority_share},
        Actor.code,
    )
    evidence_map = _from_workspace(ws)
    if isinstance(evidence_map, str):
        return {"error": evidence_map}
    ws.put("evidence_map", evidence_map.model_dump(mode="json"), Actor.agent)
    live_events.emit_evidence_map(ctx, ws, evidence_map)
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


async def _build_map_checked(ctx: Any, args: BuildMapArgs) -> dict[str, Any]:
    """``build_map``, then the researcher's check of each new downgrade of a cell's certainty; the
    map is built again when they lift one."""
    from logos_hypothesis.evidence import researcher_checks

    built = _build_map_tool(ctx, args)
    if "error" in built:
        return built
    ws = current_workspace()
    checked = await researcher_checks.certainty_check(ctx, ws)
    if checked.get("lifted_by_researcher"):
        built = _build_map_tool(ctx, BuildMapArgs())
        checked.pop("next", None)
    return {**built, **({"researcher_certainty_check": checked} if checked else {})}


def map_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "build_map",
                "Build the evidence map from the protocol, cards and appraisals. Counts, gaps, "
                "risk-of-bias counts and population mismatch come from code; call it again after "
                "the cards change. Give outcome_sides once: for each outcome concept, whether up, "
                "down or neither is good for those studied; the sides stay proposals.",
                BuildMapArgs,
                _build_map_checked,
            ),
            BUILD_MAP.name,
        )
    ]


def thin_cells(ws: Workspace) -> list[dict[str, Any]]:
    """Report evidence gaps against the protocol's coverage reference."""
    rule = (ws.get("protocol") or {}).get("stop_rule")
    reference = (rule or {}).get("min_studies_per_cell", 1)
    return [
        {
            "exposure": c["exposure"],
            "outcome": c["outcome"],
            "status": "evidence_gap",
            "study_count": c["study_count"],
            "related_count": len(c.get("related_card_ids") or []),
            "coverage_reference": reference,
        }
        for c in (ws.get("evidence_map") or {}).get("cells", [])
        if c.get("testable") is not False and c["study_count"] < reference
    ]


def check_cell_support(ws: Workspace) -> CheckResult:
    """List thin cells as gaps against the protocol's reference count or the default."""
    thin = thin_cells(ws)
    if not thin:
        return CheckResult(True)
    reference = thin[0]["coverage_reference"]
    named = "; ".join(
        f"{c['exposure']} x {c['outcome']} holds {c['study_count']} "
        f"(and {c['related_count']} related, not counted)"
        for c in thin
    )
    backlog = sum(1 for n in ws.get("not_screened") or [] if n["reason"] == "round_cap")
    left = f"; {backlog} records the round cap left are not screened" if backlog else ""
    return CheckResult(
        False,
        f"cells below the coverage reference of {reference} placed studies: {named}{left}",
    )


def check_map(ws: Workspace) -> CheckResult:
    stored = ws.get("evidence_map")
    if stored is None:
        return CheckResult(False, "the evidence map is not built; call build_map")
    # a map kept after a cut holds no side an agent gave: it stays open until one is
    if problem := _side_problem(ws, BuildMapArgs()):
        return CheckResult(False, problem)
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
