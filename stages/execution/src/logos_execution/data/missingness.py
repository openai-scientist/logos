"""Missing data by exposure arm: how many rows of each arm have a missing cell before the rows are
reduced to complete cases. The fact holds counts and shares of rows, never an outcome value, an
estimate or a row, so the agent can read it before the unseal."""

from __future__ import annotations

from typing import Any

import pandas as pd
from logos_contract.artifacts import IndexedExperiment

FLAG = "differential_missingness"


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
    }
    if flagged:
        measure = max(spread, key=lambda m: spread[m])
        entry["sentence"] = _sentence(experiment_id, compared, measure, how)
    return entry
