"""Missing data before the rows are reduced to complete cases: how many rows of each exposure arm
have a missing cell, and how the rows with a missing cell differ from the complete rows on the
exposure and the covariates (Sterne et al. 2009, BMJ). The fact holds counts, shares and gaps in
standard deviations or shares, never an outcome value, an estimate or a row, so the agent can read
it before the unseal."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from logos_analysis.frame import build_analysis
from logos_analysis.registry import NotComputedError
from logos_contract.artifacts import AnalysisFamily, DataCard, IndexedExperiment
from logos_tables.firewall import WITHHELD, screened_call
from logos_tables.imputation import CATEGORICAL_MISSING

from logos_execution.data.results import rounded

FLAG = "differential_missingness"
SURVEY_GAP = "sensitivity not available under a survey design"
FAMILY_GAP = "sensitivity not available for this family"


def _shown(n: int, min_cell: int) -> int | str:
    return n if n >= min_cell else f"<{min_cell}"


def _share(n: int, rows: int, min_cell: int) -> float | None:
    """The share, or None when the count or the arm is under ``min_cell`` and must stay hidden."""
    if rows < min_cell or n < min_cell:
        return None
    return round(n / rows, 4)


def _groups(column: pd.Series, levels: list[str] | None) -> tuple[list[tuple[str, pd.Series]], str]:
    """The arms of the exposure as masks, and how they were made."""
    if pd.api.types.is_numeric_dtype(column):
        median = float(column.dropna().median())
        low = column.le(median)
        high = column.gt(median)
        return (
            [
                (f"at or below the median ({median:g})", low),
                (f"above the median ({median:g})", high),
            ],
            "median",
        )
    names = [lv for lv in (levels or sorted(column.dropna().unique())) if (column == lv).any()]
    return [(str(name), column == name) for name in names], "level"


def _gap(inside: pd.Series, outside: pd.Series) -> float:
    """How far the observed values of one variable in two groups of rows lie apart: for a number,
    the absolute difference of the means in standard deviations (the standardised mean
    difference); for a category, the largest difference of a level's share."""
    if pd.api.types.is_numeric_dtype(inside) and pd.api.types.is_numeric_dtype(outside):
        spread = float(np.sqrt((inside.var(ddof=1) + outside.var(ddof=1)) / 2))
        return abs(float(inside.mean() - outside.mean())) / spread if spread > 0 else 0.0
    levels = set(inside.astype(str)) | set(outside.astype(str))
    return max(
        abs(float((inside.astype(str) == level).mean() - (outside.astype(str) == level).mean()))
        for level in levels
    )


def complete_vs_incomplete(
    prepared: pd.DataFrame, program: IndexedExperiment, min_cell: int, flag_at: float
) -> dict[str, Any]:
    """The rows with a missing cell against the complete rows, on the exposure and each covariate
    (the outcome is left out: its values are results). ``gap`` is the standardised mean difference
    of a number or the largest difference of a level's share; it is None when either group has
    fewer than ``min_cell`` observed values. A variable ``differs`` when its gap is at least
    ``flag_at``."""
    incomplete = prepared.isna().any(axis=1)
    rows: list[dict[str, Any]] = []
    for name in dict.fromkeys([*program.exposure, *program.covariates]):
        column = prepared[name]
        inside, outside = column[incomplete].dropna(), column[~incomplete].dropna()
        gap = None if min(len(inside), len(outside)) < min_cell else _gap(inside, outside)
        rows.append(
            {
                "variable": name,
                "kind": "numeric" if pd.api.types.is_numeric_dtype(column) else "categorical",
                "gap": None if gap is None else round(gap, 4),
                "differs": gap is not None and gap >= flag_at - 1e-12,
            }
        )
    return {
        "incomplete_rows": _shown(int(incomplete.sum()), min_cell),
        "complete_rows": _shown(int((~incomplete).sum()), min_cell),
        "variables": rows,
        "differs": [r["variable"] for r in rows if r["differs"]],
    }


def _covariate_sentence(experiment_id: str, differs: list[str]) -> str:
    named = ", ".join(f"'{name}'" for name in differs)
    return (
        f"In {experiment_id}, the rows with a missing value differ from the complete rows on "
        f"{named}. The estimate uses only the complete rows, so it describes people who are not "
        "like those left out on these variables. This check cannot tell whether the outcome of "
        "the rows left out differs too."
    )


def _percent(share: float) -> str:
    return f"{share * 100:.0f}%"


def _sentence(experiment_id: str, arms: list[dict[str, Any]], measure: str, how: str) -> str:
    key = "outcome_share" if measure == "outcome" else "any_share"
    exact = {a["arm"]: a["_" + key] for a in arms}
    high = max(exact, key=lambda arm: exact[arm])
    low = min(exact, key=lambda arm: exact[arm])
    what = (
        "the outcome"
        if measure == "outcome"
        else "the outcome or a covariate (a value used by the analysis)"
    )
    shown = {a["arm"]: a[key] for a in arms}
    if shown[high] is not None and shown[low] is not None:
        numbers = f" ({_percent(shown[high])} against {_percent(shown[low])})"
    else:
        numbers = " (a share from a small count is not shown)"
    split = (
        " The exposure is a number, so the two arms are split at its median."
        if how == "median"
        else ""
    )
    return (
        f"In {experiment_id}, {what} is missing more often in the arm '{high}' than in the arm "
        f"'{low}'{numbers}.{split} The estimate uses only the rows with no missing value. If the "
        "reason a value is missing is linked to the exposure, the estimate can be biased. This "
        "check cannot tell why the values are missing or by how much the estimate would change."
    )


def missingness_by_arm(
    prepared: pd.DataFrame,
    program: IndexedExperiment,
    levels: list[str] | None,
    min_cell: int,
    flag_at: float,
    experiment_id: str,
) -> dict[str, Any]:
    """The share of rows with a missing cell in each exposure arm of ``program``.

    ``prepared`` is the frame of the program's variables before incomplete rows are dropped. A
    numeric exposure is split at its median. Rows whose exposure is missing form
    ``exposure_missing`` and belong to no arm. The flag ``differential_missingness`` is set when
    the largest difference between arms, in the share of rows with any missing cell or with a
    missing outcome, is at least ``flag_at``; it is computed from the exact counts. A count under
    ``min_cell`` shows as ``"<min_cell"`` and its share is hidden."""
    exposure = program.exposure[0]
    arms_of, how = _groups(prepared[exposure], levels)
    any_missing = prepared.isna().any(axis=1)
    outcome_missing = prepared[list(program.outcome)].isna().any(axis=1)
    arms: list[dict[str, Any]] = []
    for name, mask in arms_of:
        rows, anyn, outn = (
            int(mask.sum()),
            int((mask & any_missing).sum()),
            int((mask & outcome_missing).sum()),
        )
        arms.append(
            {
                "arm": name,
                "rows": _shown(rows, min_cell),
                "any_missing": _shown(anyn, min_cell),
                "outcome_missing": _shown(outn, min_cell),
                "any_share": _share(anyn, rows, min_cell),
                "outcome_share": _share(outn, rows, min_cell),
                "_rows": rows,
                "_any_share": anyn / rows if rows else 0.0,
                "_outcome_share": outn / rows if rows else 0.0,
            }
        )
    compared = [a for a in arms if a["_rows"] > 0]
    spread = {
        measure: max(a["_" + measure + "_share"] for a in compared)
        - min(a["_" + measure + "_share"] for a in compared)
        for measure in ("any", "outcome")
        if compared
    }
    flagged = len(compared) >= 2 and max(spread.values()) >= flag_at - 1e-12
    entry: dict[str, Any] = {
        "experiment_id": experiment_id,
        "exposure": exposure,
        "arms_by": how,
        "arms": [{k: v for k, v in a.items() if not k.startswith("_")} for a in arms],
        "exposure_missing": _shown(int(prepared[exposure].isna().sum()), min_cell),
        "flag_at": flag_at,
        "flag": FLAG if flagged else None,
        "sentence": None,
        "complete_vs_incomplete": None,
        "covariate_sentence": None,
    }
    entry["complete_vs_incomplete"] = complete_vs_incomplete(prepared, program, min_cell, flag_at)
    if entry["complete_vs_incomplete"]["differs"]:
        entry["covariate_sentence"] = _covariate_sentence(
            experiment_id, entry["complete_vs_incomplete"]["differs"]
        )
    if flagged:
        measure = max(spread, key=lambda m: spread[m])
        entry["sentence"] = _sentence(experiment_id, compared, measure, how)
    return entry


def _plain(signed: dict[str, Any]) -> float:
    """A size and a sign from the table operation, as the number they stand for."""
    return -signed["abs"] if signed["negative"] else signed["abs"]


def _row(found: dict[str, Any], sd: float) -> dict[str, Any]:
    row = {
        "estimate": _plain(found["estimate"]),
        "ci_low": _plain(found["ci_low"]),
        "ci_high": _plain(found["ci_high"]),
        "p_value": found["p_value"],
    }
    if "delta" in found:
        shift = _plain(found["delta"])
        row = {
            "delta_sd": shift,
            "delta": shift * sd,
            **row,
            "df": found["df"],
            "fmi": found["fmi"],
        }
    return row


#: Which imputed outcomes the shift moves, as the report says it.
SHIFTED_WHO = (
    "the imputed outcomes of the arm that is not the reference (for an exposure that is a number, "
    "in proportion to the exposure, per standard deviation of it)"
)


def _tipping_text(shift: float, reaches: bool) -> str:
    side = "no longer reaches" if reaches else "reaches"
    return (
        f"the estimate {side} the smallest effect of interest when {SHIFTED_WHO} are shifted by "
        f"{shift:g} standard deviations of the outcome"
    )


def sensitivity_result(
    program: IndexedExperiment,
    card: DataCard,
    frame: pd.DataFrame,
    keep: np.ndarray,
    seed: int,
    *,
    share_at: float,
    imputations: int,
    deltas: list[float],
    min_cell: int,
) -> dict[str, Any]:
    """The missing-data sensitivity analysis of ``program`` on the rows ``keep`` selects.

    The complete-case estimate stays the program's own result; this one is beside it. When the
    share of rows with a missing cell on the program's variables is above ``share_at``, the table
    operation ``impute_sensitivity`` imputes the missing cells under missing at random,
    ``imputations`` times with ``seed``, shifts the imputed outcome of the arm that is not the
    reference (or in proportion to an exposure that is a number) by each of ``deltas`` standard
    deviations of the outcome and pools with Rubin's rules. A shift of every imputed outcome
    alike would move a contrast only through how missingness differs by arm. ``status`` is
    ``not_needed``, ``done`` or ``gap``. A ``gap`` names why in ``gap``; ``limitation`` is set
    when the analysis found a tipping point or failed, and is what costs a grade point. The
    program's sesoi is the bound the tipping point is measured against."""
    result: dict[str, Any] = {
        "status": "gap",
        "gap": None,
        "limitation": None,
        "incomplete_share": None,
        "share_at": share_at,
        "imputations": imputations,
        "deltas_sd": deltas,
        "sesoi": program.sesoi,
        "se_method": "hc3",
        "method": (
            "chained equations with predictive mean matching under missing at random, a shift of "
            f"{SHIFTED_WHO} in standard deviations of the observed outcome, Rubin's rules"
        ),
        "shift": "by_exposure",
    }
    prepared: list[pd.DataFrame] = []
    try:
        analysis = build_analysis(frame, card, program, keep, seed, prepared=prepared)
    except NotComputedError as error:
        result["gap"] = f"the program does not build ({error.reason}), so no sensitivity ran"
        return result
    table = prepared[0]
    share = float(table.isna().any(axis=1).mean()) if len(table) else 0.0
    result["incomplete_share"] = round(share, 4)
    if share <= share_at:
        result["status"] = "not_needed"
        return result
    if analysis.design is not None:
        result["gap"] = SURVEY_GAP
        return result
    if analysis.row.family != AnalysisFamily.linear_regression:
        result["gap"] = FAMILY_GAP
        return result
    args = {
        "outcome": program.outcome[0],
        "exposure": program.exposure[0],
        "covariates": list(program.covariates),
        "reference_level": analysis.row.reference_level,
        "seed": seed,
        "imputations": imputations,
        "deltas": deltas,
        "sesoi": program.sesoi,
        "min_cell": min_cell,
        "by_exposure": True,
    }
    try:
        answer = screened_call(table, "impute_sensitivity", args)
        found = (
            {"status": "fail", "reason": WITHHELD}
            if answer == {"error": WITHHELD}
            else answer["imputed"]
        )
    except Exception as error:  # noqa: BLE001 - a failed imputation is a gap, never a failed run
        found = {"status": "fail", "reason": type(error).__name__}
    if found["status"] != "pass":
        result["gap"] = f"the imputation failed ({found['reason']})"
        if found["reason"] != CATEGORICAL_MISSING:
            result["limitation"] = result["gap"]
        return result
    sd = found["outcome_sd"]
    result.update(
        status="done",
        rows=found["rows"],
        outcome_sd=sd,
        complete_case=_row(found["complete_case"], sd),
        grid=[_row(row, sd) for row in found["grid"]],
        estimate_reaches_sesoi=found["reaches"],
        tipping_point_sd=None if found["tipping"] is None else _plain(found["tipping"]),
    )
    if program.sesoi is None:
        result["gap"] = "no smallest effect of interest in the plan, so no tipping point"
    elif result["tipping_point_sd"] is not None:
        result["limitation"] = _tipping_text(result["tipping_point_sd"], bool(found["reaches"]))
    return rounded(result)


def limitation_of(result: dict[str, Any] | None) -> str | None:
    """The limitation a sensitivity result records, which costs the grade one point, or None."""
    return ((result or {}).get("sensitivity") or {}).get("limitation")


def unseen_level_reasons(result: dict[str, Any] | None) -> list[str]:
    """The limit a result states when the pipeline dropped rows only because a categorical level
    was unseen in the exploration release (``Analysis.dropped_unseen_level``); none otherwise."""
    k = (result or {}).get("dropped_unseen_level") or 0
    return [f"{k} rows dropped: level unseen in exploration"] if k else []


def incomplete_rows_notes(dry_run: dict[str, Any] | None) -> list[str]:
    """A note on the grade of a main program when the rows its dry run left out for a missing
    value differ from the complete rows on a variable (``complete_vs_incomplete``): the estimate
    then describes the complete rows only. It names the counts and the variables, costs no point
    and gates nothing; nothing when no variable differs or the dry run has no check."""
    found = ((dry_run or {}).get("missingness") or {}).get("complete_vs_incomplete") or {}
    if not found.get("differs"):
        return []
    return [
        f"{found['incomplete_rows']} rows with a missing value were left out, and they differ "
        f"from the {found['complete_rows']} complete rows on {', '.join(found['differs'])}: the "
        "estimate describes the complete rows and may not hold for the rows left out"
    ]
