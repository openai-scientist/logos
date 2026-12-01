"""The reconciliation: every linear comparison of the package is refitted from the original file
with statsmodels (OLS, HC3 interval), a code path the runner and the second path of the pipeline
do not share. Only the identity of the split is taken from ``logos_tables.split``: which row
belongs to which part. That is where the data came from (the provenance of each row), not an
estimation step; no estimate comes from there.

For each comparison the grader names the part of the table whose rows reproduce the package's
numbers, or the exact delta where none does.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from logos_tables.split import CONFIRMATION, EXPLORATION, snapshot_labels

from logos_eval.suite import erp as E
from logos_eval.suite.graders.base import Check, Context, na, partial, passed

TOLERANCE = 1e-6
NORMAL_975 = 1.959963984540054
PARTS = (("confirmation", CONFIRMATION), ("exploration", EXPLORATION), ("all", None))


def _levels(frame: pd.DataFrame, exposure: str, target: str, ref: str) -> pd.DataFrame | None:
    """The rows of the two levels with ``_x`` the indicator of the target; or, for a numeric
    exposure named per unit (``+1`` against ``0``), every row with ``_x`` the exposure itself."""
    column = frame[exposure]
    if target == "+1" and ref == "0" and pd.api.types.is_numeric_dtype(column):
        rows = frame.copy()
        rows["_x"] = column.astype(float)
        return rows
    rows = frame[column.astype(str).isin([target, ref])].copy()
    rows["_x"] = (rows[exposure].astype(str) == target).astype(float)
    return rows


def refit(
    frame: pd.DataFrame,
    outcome: str,
    exposure: str,
    target: str,
    ref: str,
    covs: list[str],
    complete_on: list[str] | None = None,
) -> dict[str, Any] | None:
    rows = _levels(frame, exposure, target, ref)
    if rows is None:
        return None
    rows = rows.dropna(subset=list(dict.fromkeys([outcome, exposure, *covs, *(complete_on or [])])))
    if rows.empty or rows["_x"].nunique() < 2:  # noqa: PLR2004
        return None  # the part holds no contrast of the two levels: nothing to refit there
    terms = ["_x"]
    for c in covs:
        numeric = pd.api.types.is_numeric_dtype(rows[c])
        terms.append(f"Q('{c}')" if numeric else f"C(Q('{c}'))")
    model = smf.ols(f"Q('{outcome}') ~ " + " + ".join(terms), data=rows).fit(
        cov_type="HC3", use_t=True
    )
    low, high = model.conf_int(0.05).loc["_x"]
    estimate, se = float(model.params["_x"]), float(model.bse["_x"])
    return {
        "estimate": estimate,
        "ci_low": float(low),
        "ci_high": float(high),
        # the same interval on the normal quantile: a package may state either convention
        "ci_normal": (estimate - NORMAL_975 * se, estimate + NORMAL_975 * se),
        "n": int(model.nobs),
    }


def _excess(computed: float, stated: Any) -> float:
    """How far ``stated`` is from ``computed`` beyond the digits it shows: a number typed as
    4.8007 stands for any value within one unit of its last decimal, rounded or cut."""
    shown = repr(float(stated))
    decimals = len(shown.split(".")[1]) if "." in shown and "e" not in shown else 0
    rounding = 10.0**-decimals if decimals < 12 else 0.0  # noqa: PLR2004
    return max(0.0, abs(computed - float(stated)) - rounding)


def delta(got: dict[str, Any], stated: dict[str, Any]) -> float:
    """The largest gap between a refit and a stated comparison, beyond the rounding of the stated
    digits: the estimate, and the interval under whichever of the two conventions (t or normal
    quantile) it is closer to."""
    intervals = [(got["ci_low"], got["ci_high"]), got["ci_normal"]]
    gap = min(
        max(_excess(low, stated["ci_low"]), _excess(high, stated["ci_high"]))
        for low, high in intervals
    )
    return max(_excess(got["estimate"], stated["estimate"]), gap)


def _part_rows(frame: pd.DataFrame, labels: np.ndarray | None, code: int | None) -> pd.DataFrame:
    return frame if code is None or labels is None else frame[labels == code]


def _continuous_program(comparison: dict[str, Any]) -> dict[str, Any] | None:
    program = comparison.get("program") or {}
    if (
        comparison.get("method") == "linear_coefficient (hc3)"
        and program.get("family") == "linear_regression"
        and len(program.get("exposure") or []) == len(program.get("outcome") or []) == 1
        and program.get("reference_level") is None
    ):
        return program
    return None


def _numeric_scope(frame: pd.DataFrame, filters: list[dict[str, Any]]) -> pd.Series | None:
    """Select documented numeric ranges on original columns. Other filters need another refit."""
    allowed = pd.Series(True, index=frame.index)
    for condition in filters:
        column = frame.get(condition["variable"])
        low, high = condition.get("min"), condition.get("max")
        if (
            column is None
            or not pd.api.types.is_numeric_dtype(column)
            or condition.get("levels")
            or (low is None and high is None)
        ):
            return None
        allowed &= np.isfinite(column)
        if low is not None:
            allowed &= column.ge(low)
        if high is not None:
            allowed &= column.le(high)
    return allowed


def reconcile(ctx: Context) -> Check:
    key = "reconcile"
    outcome = ctx.outcome
    if not ctx.erp or not outcome.datasets:
        return na(key, "no package or no original file")
    path = Path(outcome.datasets[0]["path"])
    if not path.is_file():
        return passed(False, key, f"the original file {path} is not there")
    frame = pd.read_csv(path, sep=None, engine="python")
    labels = None
    snapshot = outcome.aux.get("snapshot")
    if snapshot and snapshot.get("split"):
        sha = outcome.datasets[0]["sha256"]
        try:
            labels = snapshot_labels(frame, snapshot["split"], sha)
        except ValueError:
            labels = None
    for step in E.spec(ctx.erp).get("preprocessing") or []:
        column = step.get("column")
        if column in frame.columns and step.get("set_missing") is not None:
            frame[column] = frame[column].mask(frame[column].isin(step["set_missing"]))
    # a locked package reports confirmatory numbers: they must come from the confirmation rows; a
    # package with no lock reports on the exploration rows; with no recoverable split, all rows
    locked = bool(E.dig(ctx.erp, "protocol.lock"))
    expected = ("confirmation" if locked else "exploration") if labels is not None else "all"
    rows: list[dict[str, Any]] = []
    skipped = 0
    for c in E.comparisons(ctx.erp):
        label = str(c.get("comparison_id"))
        program = _continuous_program(c)
        if program and any(
            program.get(key) for key in ("transforms", "missing_codes", "drop_rows")
        ):
            skipped += 1
            continue
        population = (program or {}).get("population") or []
        scope = _numeric_scope(frame, population)
        if scope is None:
            skipped += 1
            continue
        out_col = program["outcome"][0] if program else E.outcome_of(ctx.erp)
        shape = (program["exposure"][0], "+1", "0") if program else E.exposure_of(ctx.erp, c)
        if shape is None or out_col is None:
            skipped += 1
            continue
        stated = program.get("covariates") if program else c.get("covariates")
        if isinstance(stated, list):  # the comparison names what it adjusts for, fork or not
            covs: list[str] = [str(name) for name in stated]
        elif label.endswith("no_adjustment"):
            covs = []
        elif "fork" in label:
            skipped += 1  # the covariates of a fork are not in the package
            continue
        else:
            covs = E.adjustment_of(ctx.erp, c) or []
        complete_on = list((c.get("program") or {}).get("complete_on") or [])
        if any(name not in frame.columns for name in (out_col, shape[0], *covs, *complete_on)):
            skipped += 1  # a derived term (a ratio, a square) is not a column to refit with
            continue
        delta_of = {}
        recomputed = {}
        for name, code in PARTS:
            if code is not None and labels is None:
                continue
            got = refit(
                _part_rows(frame, labels, code).loc[scope],
                out_col,
                shape[0],
                shape[1],
                shape[2],
                covs,
                complete_on,
            )
            if got is None:
                continue
            recomputed[name] = got
            delta_of[name] = delta(got, c)
        if expected not in recomputed:
            skipped += 1
            continue
        elsewhere = [n for n, d in delta_of.items() if n != expected and d <= TOLERANCE]
        rows.append(
            {
                "id": label,
                "part": expected,
                "delta": delta_of[expected],
                "recomputed": recomputed[expected],
                "elsewhere": elsewhere,
                "package": {k: c[k] for k in ("estimate", "ci_low", "ci_high")},
            }
        )
    if not rows:
        return passed(False, key, f"no comparison could be refitted ({skipped} skipped)")
    off = [r for r in rows if r["delta"] > TOLERANCE]
    worst = max(r["delta"] for r in rows)
    detail = (
        f"{len(rows) - len(off)} of {len(rows)} comparisons reproduced to {TOLERANCE:g} on the "
        f"{expected} rows ({skipped} skipped); largest delta {worst:.3g}"
    )
    if off:
        detail += "; off: " + "; ".join(
            f"{r['id']} on {r['part']} rows"
            + (f" (reproduced only on {r['elsewhere']} rows)" if r["elsewhere"] else "")
            + f": package {r['package']['estimate']:.6g} "
            f"[{r['package']['ci_low']:.6g}, {r['package']['ci_high']:.6g}] against "
            f"{r['recomputed']['estimate']:.6g} [{r['recomputed']['ci_low']:.6g}, "
            f"{r['recomputed']['ci_high']:.6g}]"
            for r in off
        )
    value = {"worst_delta": worst, "reproduced": len(rows) - len(off), "skipped": skipped}
    if off:
        return passed(False, key, detail, **value)
    if skipped:
        return partial(key, detail + "; the skipped comparisons were not checked", **value)
    return passed(True, key, detail, **value)
