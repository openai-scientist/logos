"""The exposure screen: after the unseal, code fits every plan outcome on every other measured
column with one fixed adjustment, on the exploration rows, controls the false discovery rate of
the tests with the Benjamini-Hochberg step-up, and proposes what stays under it as candidates. The
reserve rows and the validation source then decide their tier (``tools.exploration``). The method
is the exposure-wide association study of Patel, Bhattacharya and Butte (2010, PLoS ONE): every
exposure gets the same test and the same adjustment, the false discovery rate is controlled, and a
finding is validated on separate data.

The screen reads no model text and needs no choice of the agent, so one table gives one result."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from logos_analysis.program import significant
from logos_contract.artifacts import IndexedExperiment
from logos_contract.artifacts.dataset import NUMERIC_MEASURES
from logos_contract.handoff import AnalysisPlan, DatasetSnapshot
from logos_contract.handoff_dataset import NEAR_COPY, TIME_TIERS
from logos_tables.firewall import WITHHELD, screened_call
from logos_tables.harmonise import is_numeric, normalise_text
from scipy import stats

from logos_execution.data.subgroups import snapshot_order, unit_column
from logos_execution.data.tables import column_facts

SCREEN = "exposure_scan"
KIND = "screen"
RESERVE_TIER = "reserve"
REPLICATED_TIER = "replicated"
#: The refit of a candidate adds at most this many columns, each tied to the exposure and to the
#: outcome by at least this absolute correlation. A column above the last value is nearly a copy of
#: one side, and adjusting for a copy removes any effect, so it stays out. So does a column filled
#: on too few rows. An estimate at this share of itself or less counts as weakened, and only this
#: many of the strongest candidates get a refit.
WIDER_COLUMNS = 5
WIDER_MIN_R = 0.1
WIDER_MAX_R = 0.9
WIDER_MIN_FILLED = 0.8
WIDER_KEPT = 0.5
WIDER_REFITS = 20


def programs_of(plan: AnalysisPlan, *, comparisons: bool = True) -> list[IndexedExperiment]:
    """The main program of each hypothesis and each robustness fork, in plan order. A comparison
    fork (the key ``comparison``) is left out when ``comparisons`` is false."""
    found = [IndexedExperiment.model_validate(h["program"]) for h in plan.hypotheses]
    for hypothesis in plan.hypotheses:
        for fork in (plan.robustness.get(hypothesis["id"]) or {}).get("forks") or []:
            if comparisons or "comparison" not in fork:
                found.append(IndexedExperiment.model_validate(fork["program"]))
    return found


def _sources(program: IndexedExperiment, names: list[str]) -> set[str]:
    """``names`` and the columns that the program's transforms made them from."""
    found = set(names)
    for transform in program.transforms:
        if transform.into in found:
            found |= set(transform.variables)
    return found


def plan_pairs(plan: AnalysisPlan) -> set[tuple[str, str]]:
    """The (exposure column, outcome column) pairs that a program of the plan already tests."""
    pairs: set[tuple[str, str]] = set()
    for program in programs_of(plan):
        for outcome in _sources(program, program.outcome):
            for exposure in _sources(program, program.exposure):
                pairs.add((exposure, outcome))
    return pairs


def adjustment(plan: AnalysisPlan, frame: pd.DataFrame) -> dict[str, list[str]]:
    """For each outcome column of the plan's main programs, the union of the covariates of every
    program of the plan with that outcome, in plan order, as far as the table has them. The
    comparison forks are left out: their wide set holds nearly every column, a copy of the
    outcome among them, and an exposure adjusted for that loses its effect."""
    found: dict[str, list[str]] = {}
    mains = [IndexedExperiment.model_validate(h["program"]) for h in plan.hypotheses]
    for outcome in dict.fromkeys(o for p in mains for o in p.outcome):
        covariates = [
            c
            for p in programs_of(plan, comparisons=False)
            if outcome in p.outcome
            for c in p.covariates
            if c in frame.columns and c != outcome
        ]
        found[outcome] = list(dict.fromkeys(covariates))
    return found


def event_levels(plan: AnalysisPlan) -> dict[str, str]:
    """For each outcome column of the plan's main programs, the level that the first main program
    with that one outcome and an ``event_level`` counts as the event."""
    found: dict[str, str] = {}
    for hypothesis in plan.hypotheses:
        program = IndexedExperiment.model_validate(hypothesis["program"])
        if len(program.outcome) == 1 and program.event_level is not None:
            found.setdefault(program.outcome[0], program.event_level)
    return found


def near_copy_pairs(snapshot: DatasetSnapshot) -> set[frozenset[str]]:
    """The pairs of columns that the snapshot's facts of kind ``near_copy`` call a near copy of
    each other: one is derived from the other or recorded after it."""
    return {
        frozenset(fact["columns"])
        for fact in column_facts(snapshot)
        if fact.get("kind") == NEAR_COPY and len(fact.get("columns") or []) == 2
    }


def categorical_columns(snapshot: DatasetSnapshot) -> set[str]:
    """The columns the dictionary calls nominal: their digits are codes, not numbers."""
    return {
        str(r["column"])
        for r in snapshot.dictionary
        if r.get("column") and r.get("measure") == "nominal"
    }


def typed(series: pd.Series, categorical: bool) -> pd.Series:
    """The column as the screen reads it: numbers where every present cell is a number and the
    dictionary does not call the column nominal, otherwise as it is."""
    if not categorical and is_numeric(series):
        return pd.to_numeric(series, errors="coerce").astype(float)
    return series


def _one(series: pd.Series) -> Any:
    """The value an exposure of two values counts as 1: the larger, by order."""
    value = sorted(series.dropna().unique())[1]
    return value.item() if hasattr(value, "item") else value


def outcome_side(snapshot: DatasetSnapshot) -> set[str]:
    """The columns that may be a consequence of an outcome: those the dictionary calls an outcome
    and those the timeline places on its last tier, at or after the outcome, whether the claim is
    confirmed or only proposed. A proposal may bar a column; it never lets one in."""
    late = TIME_TIERS[-1]
    return {
        *(str(r["column"]) for r in snapshot.dictionary if r.get("role") == "outcome"),
        *(c for c, (tier, _) in snapshot_order(snapshot).items() if tier == late),
    }


def confirmed_before_outcome(snapshot: DatasetSnapshot) -> set[str]:
    """The columns a confirmed claim of the timeline places on a tier before the last one: the
    only columns whose order lets them stand in an adjustment as a possible common cause."""
    late = TIME_TIERS[-1]
    return {
        c
        for c, (tier, status) in snapshot_order(snapshot).items()
        if status == "confirmed" and tier != late
    }


def order_of(snapshot: DatasetSnapshot, exposure: str) -> str:
    """How sure the order of ``exposure`` before the outcome is: ``confirmed`` (a confirmed
    claim), ``proposed`` (only a proposal places it) or ``unknown`` (no claim places it)."""
    found = snapshot_order(snapshot).get(exposure)
    return "unknown" if found is None else found[1]


def order_words(exposure: str, outcome: str, order: str | None) -> str:
    """The caution an unconfirmed order puts before any word about a screen candidate: the
    association may run from the outcome to the column. Empty for a confirmed order."""
    if order == "confirmed":
        return ""
    if order == "proposed":
        return (
            f"The order is not confirmed (the timeline only proposes that {exposure} came first): "
            f"{outcome} may have acted on {exposure}, so this association may run the other way."
        )
    return (
        f"The order of {exposure} and {outcome} is unknown: {outcome} may have acted on "
        f"{exposure}, so this association may run the other way."
    )


def candidate_exposures(
    snapshot: DatasetSnapshot, frame: pd.DataFrame, outcomes: list[str], cluster: str | None
) -> dict[str, Any]:
    """The columns that may be an exposure, each with the value it counts as 1 when it is read as
    groups (None for a column the dictionary measures as a number): not an outcome, not the
    identifier or cluster column, and not a column that may be a consequence of an outcome
    (``outcome_side``). The dictionary's measure decides whether a column is a number; a column
    read as levels is an exposure only when it has two."""
    rows = {str(r["column"]): r for r in snapshot.dictionary if r.get("column")}
    later = outcome_side(snapshot)
    nominal = categorical_columns(snapshot)
    found: dict[str, Any] = {}
    for name in frame.columns:
        row = rows.get(str(name), {})
        if name in outcomes or name == cluster:
            continue
        if row.get("role") == "key" or str(name) in later:
            continue
        series = typed(frame[name], str(name) in nominal)
        if row.get("measure") in NUMERIC_MEASURES and pd.api.types.is_numeric_dtype(series):
            found[str(name)] = None
        elif series.dropna().nunique() == 2:
            found[str(name)] = _one(series)
    return found


def coded(series: pd.Series, one: Any) -> pd.Series:
    """The exposure as numbers: a column of two values as 1 where it is ``one``, 0 elsewhere and
    missing where it is missing; a column of numbers as it is."""
    if one is None:
        return series
    out = (series == one).astype(float)
    return out.where(series.notna())


def event_coded(series: pd.Series, event: str | None) -> pd.Series:
    """The outcome as the screen fits it. An outcome that is not numbers and has an event level is
    1 at that level, 0 at its other levels and missing where it is missing, so least squares on it
    is the linear probability model; any other outcome stays as it is."""
    if event is None or pd.api.types.is_numeric_dtype(series):
        return series
    text = series.map(lambda v: v if pd.isna(v) else normalise_text(str(v)))
    return coded(text, normalise_text(event))


def _frame(
    frame: pd.DataFrame,
    keep: np.ndarray,
    columns: list[str],
    exposures: Mapping[str, Any],
    categorical: set[str],
    cluster: str | None,
    events: Mapping[str, str | None] | None = None,
) -> pd.DataFrame:
    part = frame.loc[keep, list(dict.fromkeys(columns))].copy()
    for name in part.columns:
        if name != cluster:
            part[name] = typed(part[name], name in categorical)
    for name, one in exposures.items():
        part[name] = coded(part[name], one)
    for name, event in (events or {}).items():
        if name in part.columns:
            part[name] = event_coded(part[name], event)
    return part


def _signed(estimate: Mapping[str, Any]) -> float:
    return -float(estimate["abs"]) if estimate["negative"] else float(estimate["abs"])


def _scan(frame: pd.DataFrame, args: dict[str, Any]) -> dict[str, Any]:
    """The ``exposure_scan`` answer over ``frame`` after the output firewall. ``ValueError`` when
    the firewall withheld it, so each caller records a screen that cannot run."""
    answer = screened_call(frame, "exposure_scan", args)
    if answer == {"error": WITHHELD}:
        raise ValueError(WITHHELD)
    return answer["exposure_scan"]


def fit_pair(
    frame: pd.DataFrame,
    *,
    exposure: str,
    outcome: str,
    one: Any,
    adjust: list[str],
    categorical: set[str],
    cluster: str | None,
    min_rows: int,
    min_cell: int,
    event: str | None = None,
) -> dict[str, Any] | None:
    """The one test of ``outcome`` on ``exposure`` on the rows of ``frame``, or None when the
    pair cannot be fitted on them. ``categorical`` names the columns whose digits are codes;
    ``event`` is the outcome's event level (``event_coded``)."""
    names = list(dict.fromkeys([exposure, outcome, *adjust, *([cluster] if cluster else [])]))
    answer = _scan(
        _frame(
            frame,
            np.ones(len(frame), dtype=bool),
            names,
            {exposure: one},
            categorical,
            cluster,
            {outcome: event},
        ),
        {
            "outcomes": [outcome],
            "exposures": [exposure],
            "adjust": {outcome: adjust},
            "cluster": cluster,
            "min_rows": min_rows,
            "min_cell": min_cell,
        },
    )
    if not answer["tests"]:
        return None
    test = answer["tests"][0]
    return {
        "estimate": _signed(test["estimate"]),
        "se": test["se"],
        "p_value": test["p_value"],
        "n": test["n"],
        "effect": test["effect"],
    }


def one_sided(test: Mapping[str, Any], direction: str) -> dict[str, Any]:
    """``test`` read in the direction the screen saw: its sign, its z and its one-sided p."""
    sign = 1 if direction == "positive" else -1
    agrees = test["estimate"] * sign > 0
    half = test["p_value"] / 2
    # the 95% interval, as the margin check reads it
    reach = float(stats.norm.ppf(0.975)) * test["se"]
    return {
        "computed": True,
        "n": test["n"],
        "estimate": significant(test["estimate"]),
        "ci_low": significant(test["estimate"] - reach),
        "ci_high": significant(test["estimate"] + reach),
        "z": significant(test["estimate"] / test["se"]),
        "sign_agrees": agrees,
        "p_one_sided": significant(half if agrees else 1 - half),
    }


def reaches_margin(row: Mapping[str, Any], margin: float) -> bool:
    """Whether the 95% interval of the effect, in standard deviations, reaches ``margin``. Only an
    effect whose whole interval lies below the margin is ruled out: a cut on the estimate alone
    keeps or drops a real effect near the margin by chance."""
    if not row["estimate"]:
        return row["effect"] > margin
    return row["effect"] * (1 + 1.96 * row["se"] / abs(row["estimate"])) > margin


def tied_columns(part: pd.DataFrame, exposure: str, outcome: str, others: list[str]) -> list[str]:
    """Up to ``WIDER_COLUMNS`` of ``others`` tied to both ``exposure`` and ``outcome``: filled on at
    least ``WIDER_MIN_FILLED`` of the rows, with an absolute correlation from ``WIDER_MIN_R`` to
    ``WIDER_MAX_R`` with each, the strongest first. Such a column may be a common cause that the
    one fixed adjustment of the screen left out."""
    ties = part[others].corrwith(part[exposure]).abs().fillna(0.0)
    outcome_ties = part[others].corrwith(part[outcome]).abs().fillna(0.0)
    filled = part[others].notna().mean()
    tied = [
        c
        for c in others
        if filled[c] >= WIDER_MIN_FILLED
        and WIDER_MIN_R <= ties[c] <= WIDER_MAX_R
        and WIDER_MIN_R <= outcome_ties[c] <= WIDER_MAX_R
    ]
    return sorted(tied, key=lambda c: (-ties[c] * outcome_ties[c], c))[:WIDER_COLUMNS]


def attenuation(
    frame: pd.DataFrame,
    candidate: Mapping[str, Any],
    *,
    adjust: list[str],
    others: list[str],
    exposures: Mapping[str, Any],
    categorical: set[str],
    cluster: str | None,
    min_rows: int,
    min_cell: int,
    event: str | None = None,
) -> dict[str, Any] | None:
    """What adjusting also for the columns tied to both sides does to ``candidate``, when the sign
    turns or the estimate falls to at most ``WIDER_KEPT`` of itself. Both fits use the same rows,
    so a loss of rows cannot look like a loss of the effect. None when no column is tied, a fit
    cannot run, or the estimate holds. ``event`` is the outcome's event level (``event_coded``)."""
    exposure, outcome = candidate["exposure"], candidate["outcome"]
    usable = [c for c in others if c != exposure]
    part = _frame(
        frame,
        np.ones(len(frame), dtype=bool),
        [exposure, outcome, *usable],
        {c: exposures[c] for c in [exposure, *usable]},
        categorical,
        None,
        {outcome: event},
    )
    tied = tied_columns(part, exposure, outcome, usable)
    if not tied:
        return None
    rows = frame.loc[part[tied].notna().all(axis=1)]
    before, after = (
        fit_pair(
            rows,
            exposure=exposure,
            outcome=outcome,
            one=exposures[exposure],
            adjust=names,
            categorical=categorical,
            cluster=cluster,
            min_rows=min_rows,
            min_cell=min_cell,
            event=event,
        )
        for names in (adjust, [*adjust, *tied])
    )
    if before is None or after is None:
        return None
    holds = after["estimate"] * before["estimate"] > 0
    if holds and abs(after["estimate"]) > WIDER_KEPT * abs(before["estimate"]):
        return None
    return {
        "columns": tied,
        "before": significant(before["estimate"]),
        "after": significant(after["estimate"]),
        "n": after["n"],
    }


def level_of(fdr: float, prior_scans: int) -> float:
    """The false discovery level of this screen. Each procedure (a screen or a scan, however many
    tests it held) that the project already tried on the same snapshot and rows divides the level,
    as the noise bar of the subgroup scan is divided (``bar_quantile``). This is a conservative
    bar, a heuristic that lowers false findings; it does not keep the false discovery rate of the
    project, because which procedures were tried can depend on earlier results."""
    return fdr / (1 + max(prior_scans, 0))


def screen(
    frame: pd.DataFrame,
    keep: np.ndarray,
    plan: AnalysisPlan,
    snapshot: DatasetSnapshot,
    *,
    fdr: float,
    margin: float,
    min_rows: int,
    min_cell: int,
    prior_scans: int,
) -> dict[str, Any]:
    """The screen on the rows ``keep`` selects: its record, with the tests run and skipped, the
    pairs of the plan (listed, never candidates), the pairs of an outcome and its near copy (listed
    under ``near_copy_pairs``, never candidates) and the candidates, strongest first. A candidate
    is a pair outside the plan, and not a near copy, whose Benjamini-Hochberg adjusted p is at
    most the level and whose interval reaches ``margin`` standard deviations (``reaches_margin``).
    A column that may be a consequence of an outcome (``outcome_side``) is never tested, so it is
    neither a candidate nor an adjustment of one; the record lists it under ``outcome_side``. Each
    candidate carries how sure the order of its exposure is (``order``, from ``order_of``).
    A candidate that the columns tied to both sides weaken says so under ``attenuated``
    (``attenuation``), and stays a candidate; only a column that a confirmed claim places before
    the outcome may be such a column, since adjusting for a consequence of the outcome would take
    the effect away for the wrong reason. A candidate's ``one`` is the value of a two-valued
    exposure that it counts as 1 (None for a column of numbers). An outcome of text with an event
    level in the plan is fitted as 1 at that level (``event_coded``); one of text without it is
    skipped, and ``gaps`` says so. The record names columns, signs and sizes; it holds no row."""
    cluster = unit_column(frame)
    categorical = categorical_columns(snapshot)
    adjust = adjustment(plan, frame)
    outcomes = [o for o in adjust if o in frame.columns]
    exposures = candidate_exposures(snapshot, frame, outcomes, cluster)
    later = sorted(c for c in outcome_side(snapshot) if c in frame.columns and c not in outcomes)
    placed = confirmed_before_outcome(snapshot)
    events = {o: e for o, e in event_levels(plan).items() if o in outcomes}
    gaps = [
        f"{o} is text with no event level, so its {len(exposures)} pairs were skipped"
        for o in outcomes
        if o not in events
        and not pd.api.types.is_numeric_dtype(typed(frame.loc[keep, o], o in categorical))
    ]
    needed = [*outcomes, *exposures, *(c for a in adjust.values() for c in a)]
    answer = _scan(
        _frame(
            frame,
            keep,
            [*needed, *([cluster] if cluster else [])],
            exposures,
            categorical,
            cluster,
            events,
        ),
        {
            "outcomes": outcomes,
            "exposures": list(exposures),
            "adjust": adjust,
            "cluster": cluster,
            "min_rows": min_rows,
            "min_cell": min_cell,
        },
    )
    tests = answer["tests"]
    level = level_of(fdr, prior_scans)
    q = (
        stats.false_discovery_control([t["p_value"] for t in tests], method="bh")
        if tests
        else np.empty(0)
    )
    listed = plan_pairs(plan)
    rows = [
        {
            "exposure": test["exposure"],
            "outcome": test["outcome"],
            "estimate": significant(_signed(test["estimate"])),
            "se": significant(test["se"]),
            "p_value": significant(test["p_value"]),
            "q_value": significant(float(adjusted)),
            "n": test["n"],
            "effect": significant(test["effect"]),
        }
        for test, adjusted in zip(tests, q, strict=True)
    ]
    copies = near_copy_pairs(snapshot)
    in_plan = [r for r in rows if (r["exposure"], r["outcome"]) in listed]
    near_copies = [
        r
        for r in rows
        if frozenset((r["exposure"], r["outcome"])) in copies
        and (r["exposure"], r["outcome"]) not in listed
    ]
    found = sorted(
        (
            {**r, "one": exposures[r["exposure"]], "order": order_of(snapshot, r["exposure"])}
            for r in rows
            if (r["exposure"], r["outcome"]) not in listed
            and frozenset((r["exposure"], r["outcome"])) not in copies
            and r["q_value"] <= level
            and reaches_margin(r, margin)
        ),
        key=lambda r: (r["p_value"], r["exposure"], r["outcome"]),
    )
    for candidate in found[:WIDER_REFITS]:
        fixed = adjust[candidate["outcome"]]
        near = {
            c
            for c in exposures
            if frozenset((c, candidate["exposure"])) in copies
            or frozenset((c, candidate["outcome"])) in copies
        }
        weakened = attenuation(
            frame.loc[keep],
            candidate,
            adjust=fixed,
            others=[c for c in exposures if c not in fixed and c not in near and c in placed],
            exposures=exposures,
            categorical=categorical,
            cluster=cluster,
            min_rows=min_rows,
            min_cell=min_cell,
            event=events.get(candidate["outcome"]),
        )
        if weakened is not None:
            candidate["attenuated"] = weakened
    return {
        "ran": True,
        "fdr": fdr,
        "prior_scans": prior_scans,
        "level": significant(level),
        "margin": margin,
        "rows": int(keep.sum()),
        "outcomes": outcomes,
        "adjusted_for": adjust,
        "cluster": cluster,
        "exposures": len(exposures),
        "tests": len(tests),
        "skipped": answer["skipped"],
        "in_plan": in_plan,
        "near_copy_pairs": near_copies,
        "outcome_side": later,
        "candidates": found,
        **({"gaps": gaps} if gaps else {}),
    }
