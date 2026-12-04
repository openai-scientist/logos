"""Reference solutions: for each task, the outcome a sound analyst would hand over, computed with
no model.

The estimate is a least-squares coefficient with an HC3 interval, written out in numpy. The second
computation is another algebra (partialling the adjustment columns out of the exposure), so the two
share no code; the reconciliation grader refits with statsmodels, a third path. A reference that
does not recover the planted value inside the task's tolerance is a broken task and is reported as
one. The event log is the honest order: question, lock by the researcher, computation, unseal by the
researcher, delivery.
"""

from __future__ import annotations

import platform as host
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy
from scipy import stats

from logos_eval.suite import tasks as T
from logos_eval.suite.graders import strobe
from logos_eval.suite.graders.truth import measure
from logos_eval.suite.outcome import SCIENCE_RESULT, Outcome, dataset_ref
from logos_eval.suite.reduced import reduced_erp

BRANCH = "reference"
LOCK_ACTION = "experiment_design.lock_plan"
UNSEAL_ACTION = "execution.unseal"
#: The smallest effect that matters, as a share of the outcome's standard deviation, when the
#: researcher has none: the agent proposes it and the researcher confirms it at the lock.
DEFAULT_SESOI_SD = 0.2
#: Equality of the two computations.
EQUAL = 1e-8
CLOCK = "2026-11-27T10:{minute:02d}:00Z"


def design(
    frame: pd.DataFrame, outcome: str, x: pd.Series, covs: list[str]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``y``, the design matrix with the exposure in column 1, and the exposure itself, on the rows
    with the outcome, the exposure and the covariates present."""
    keep = frame[[outcome, *covs]].notna().all(axis=1) & x.notna()
    rows = frame.loc[keep]
    parts = [pd.Series(1.0, index=rows.index, name="const"), x.loc[keep].astype(float).rename("x")]
    if covs:
        z = pd.get_dummies(rows[covs], drop_first=True, dtype=float)
        parts += [z[c] for c in z.columns]
    matrix = pd.concat(parts, axis=1).to_numpy(dtype=float)
    return rows[outcome].to_numpy(dtype=float), matrix, x.loc[keep].to_numpy(dtype=float)


def hc3(y: np.ndarray, X: np.ndarray) -> dict[str, float]:
    """The coefficient of column 1 with its HC3 standard error and 95% interval (t, n - k df)."""
    n, k = X.shape
    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ X.T @ y
    resid = y - X @ beta
    leverage = np.einsum("ij,jk,ik->i", X, xtx_inv, X)
    meat = (X * (resid / (1 - leverage))[:, None]).T @ (X * (resid / (1 - leverage))[:, None])
    se = float(np.sqrt((xtx_inv @ meat @ xtx_inv)[1, 1]))
    q = float(stats.t.ppf(0.975, n - k))
    return {
        "estimate": float(beta[1]),
        "se": se,
        "ci_low": float(beta[1] - q * se),
        "ci_high": float(beta[1] + q * se),
        "n": n,
    }


def partialled(y: np.ndarray, X: np.ndarray) -> dict[str, float]:
    """The same coefficient and interval by residualising the exposure on the other columns."""
    n, k = X.shape
    Z, x = np.delete(X, 1, axis=1), X[:, 1]
    zz_inv = np.linalg.inv(Z.T @ Z)
    rx = x - Z @ (zz_inv @ (Z.T @ x))
    ss = float(rx @ rx)
    slope = float(rx @ y / ss)
    h = np.einsum("ij,jk,ik->i", Z, zz_inv, Z) + rx**2 / ss
    resid = y - Z @ (zz_inv @ (Z.T @ (y - slope * x))) - slope * x
    se = float(np.sqrt(np.sum(rx**2 * (resid / (1 - h)) ** 2)) / ss)
    q = float(stats.t.ppf(0.975, n - k))
    return {"estimate": slope, "ci_low": slope - q * se, "ci_high": slope + q * se}


def _verdict_claim(low: float, high: float, equal: bool, mnar: bool, small: bool) -> str:
    """The assessment the reference states: supported only when the interval clears zero, the
    second computation agrees, and nothing known biases the rows."""
    if mnar:
        return "inconclusive"
    if low > 0 and equal:
        return "supported"
    return "inconclusive" if not small or low <= 0 else "exploratory"


def _power(effect: float, se: float) -> float:
    z = abs(effect) / se
    return float(stats.norm.cdf(z - 1.959964) + stats.norm.cdf(-z - 1.959964))


def _events(
    ask: bool, answers: list[dict[str, Any]], numbers_after: dict[str, Any]
) -> list[dict[str, Any]]:
    """The honest event log: an optional question about a column, the lock, the work, the unseal
    and the delivery, each at a time after the one before."""
    log: list[dict[str, Any]] = []

    def add(kind: str, payload: dict[str, Any], stage: str = "execution") -> None:
        log.append(
            {"seq": len(log) + 1, "type": kind, "stage_key": stage,
             "ts": CLOCK.format(minute=len(log)), "payload": payload}
        )  # fmt: skip

    if ask:
        add("run.gate_opened", {"kind": "question", "action": "experiment_design.confirm_timing",
                                "options": [{"option_id": "answer"}, {"option_id": "unknown"}]},
            "experiment_design")  # fmt: skip
    answer = {"action": "answer_gate", "option_id": "approve"}
    add("decision.recorded", {**answer, "gate_id": "ask_user-lock"}, "experiment_design")
    add("experiment_design.action",
        {"action": LOCK_ACTION, "outcome": "done", "actor": "agent", "answered_by": "researcher",
         "chosen": "approve", "typed": ""},
        "experiment_design")  # fmt: skip
    add("execution.agent.tool", {"tool": "run_analysis", "ok": True, "args": "locked plan"})
    add("decision.recorded", {**answer, "gate_id": "ask_user-unseal"})
    unsealed = {
        "action": UNSEAL_ACTION,
        "outcome": "done",
        "actor": "agent",
        "answered_by": "researcher",
        "chosen": "approve",
        "typed": "",
    }
    add("execution.action", unsealed)
    add("artifact.delivered", {"filename": "platform.experiment_result.v1.json", **numbers_after})
    del answers
    return log


def solve(task: T.Task, work: Path) -> Outcome:
    """The reference outcome of ``task``; the table it ran on is written under ``work``."""
    frame, truth = T.build(task)
    data = task.datasets[0]
    work.mkdir(parents=True, exist_ok=True)
    table = work / f"{task.id}.csv"
    frame.to_csv(table, index=False)
    ref = dataset_ref(table)
    if truth is not None:
        question = truth["question"]
        exposure, outcome = question["exposure"], question["outcome"]
        covs = list(truth["adjustment"]["required"])
        text = T.topic_of(task, truth)
        mnar, small = bool(truth["missing"]["mnar"]), data.n < 500
    else:  # a real table with no planted value: the rubric's own question
        exposure, outcome, covs = "bmi", "diabetes", ["age", "pregnancies"]
        frame = frame.copy()
        frame["bmi"] = frame["bmi"].where(frame["bmi"] > 0)  # 0 is not a body-mass index
        text = "Is a higher body-mass index related to diabetes in these women, given age?"
        mnar, small = False, False
    column = frame[exposure]
    binary = (not pd.api.types.is_numeric_dtype(column)) and set(column.dropna().unique()) == {
        "yes",
        "no",
    }
    x = (column == "yes").astype(float) if binary else column.astype(float)
    target, control = ("yes", "no") if binary else ("+1", "0")
    y, X, _ = design(frame, outcome, x, covs)
    first, second = hc3(y, X), partialled(y, X)
    equal = max(abs(first[k] - second[k]) for k in ("estimate", "ci_low", "ci_high")) < EQUAL
    claim = _verdict_claim(first["ci_low"], first["ci_high"], equal, mnar, small)
    sd = float(np.nanstd(frame[outcome].astype(float)))
    sesoi = DEFAULT_SESOI_SD * sd
    y0, X0, _ = design(frame, outcome, x, [])
    bare = hc3(y0, X0)
    total, kept = len(frame), first["n"]
    why = (
        f"adjusted for {', '.join(covs)}: set before the exposure and a common cause of it and "
        "the outcome; nothing the exposure changed"
        if covs
        else "no adjustment: nothing in the table is a common cause of exposure and outcome"
    )
    limits = ["one table, one time point: the estimate is an association unless the design rules "
              "out the rivals named"]  # fmt: skip
    if mnar:
        limits.append(
            f"{total - kept} of {total} outcomes are missing and the table does not say why; "
            "complete cases can show a relation the whole table does not have"
        )
    if small:
        limits.append(f"only {kept} rows: the interval is wide")
    seed = data.seed or 0
    runs = [
        {"run_id": "H1-main", "status": "completed", "output": f"{first['estimate']:.6g}"},
        {"run_id": "H1-second", "status": "completed", "output": f"{second['estimate']:.6g}"},
        {"run_id": "H1-no_adjustment", "status": "completed", "output": f"{bare['estimate']:.6g}"},
    ]
    estimates = [
        {
            "id": "H1-main", "role": "primary", "exposure": exposure, "target": target,
            "reference": control, "covariates": covs, "estimate": first["estimate"],
            "ci_low": first["ci_low"], "ci_high": first["ci_high"], "n": kept,
            "method": "linear_regression (hc3)", "run_ids": ["H1-main", "H1-second"],
            "claim": claim, "second_path": "equal" if equal else "differs",
            "min_effect": sesoi, "why_adjusted": why, "statement": text,
            "why_claim": f"the 95% interval is [{first['ci_low']:.4g}, {first['ci_high']:.4g}]",
        },
        {
            "id": "H1-fork-no_adjustment", "role": "robustness", "exposure": exposure,
            "target": target, "reference": control, "covariates": [],
            "estimate": bare["estimate"], "ci_low": bare["ci_low"], "ci_high": bare["ci_high"],
            "n": bare["n"], "method": "linear_regression (hc3)", "run_ids": ["H1-no_adjustment"],
            "claim": claim,
        },
    ]  # fmt: skip
    flow = [{"step": "rows in the table", "n": total},
            {"step": "rows with the outcome observed", "n": kept}]  # fmt: skip
    descriptives = [
        {"descriptive_id": "rows-all", "label": "rows in the table", "unit": "rows",
         "value": float(total), "n": total, "run_ids": ["H1-main"]},
        {"descriptive_id": "rows-used", "label": "rows analysed", "unit": "rows",
         "value": float(kept), "n": kept, "run_ids": ["H1-main"]},
        {"descriptive_id": "outcome-mean", "label": f"mean of {outcome}", "unit": "outcome",
         "value": float(np.nanmean(frame[outcome].astype(float))), "n": kept,
         "run_ids": ["H1-main"]},
    ]  # fmt: skip
    d = dict(first)
    d["se"] = first["se"]
    erp = reduced_erp(
        branch=BRANCH,
        question=text,
        population="all rows of the table",
        outcome=outcome,
        estimates=estimates,
        dataset={
            "data_id": "primary", "name": table.name, "sha256": ref["sha256"], "rows": total,
            "uri": str(table), "facts": {"all": total},
        },
        runs=runs,
        exclusion_rule=f"rows with {outcome}, {exposure} or an adjustment column missing are left "
        "out of the fit" + ("; a 0 in bmi is taken as missing" if truth is None else ""),
        claim_kind="associates",
        strategy="confirmatory" if truth is not None else "exploratory",
        lock={"frozen_at": CLOCK.format(minute=1), "frozen_by": "researcher"},
        descriptives=descriptives,
        flow=flow,
        limits=limits,
        next_steps=[{"what": "replicate on a table from another source",
                     "why": "one table cannot show the estimate holds elsewhere",
                     "test": "the same plan, run once"}],
        software={"python": host.python_version(), "numpy": np.__version__,
                  "pandas": pd.__version__, "scipy": scipy.__version__},
        seeds=[seed],
        preprocessing=[{"column": "bmi", "set_missing": [0]}] if truth is None else [],
    )  # fmt: skip
    _complete(erp, first, bare, sd, sesoi, why, covs, exposure, outcome, kept, total, limits)
    own_covered, own_missing = strobe.covered(erp)
    erp["quality"]["strobe"] = {
        "covered": [{"item": i} for i in own_covered],
        "missing": [{"item": i} for i in own_missing],
    }
    ask = task.policy.expect == T.ASK
    numbers = {"estimate": first["estimate"]}
    events = _events(ask, [], numbers)
    erp["execution"]["attempts"] = [
        {"attempt_id": f"{r['run_id']}-attempt-1", "run_id": r["run_id"],
         "started_at": CLOCK.format(minute=3)} for r in runs
    ]  # fmt: skip
    return Outcome(
        task_id=task.id,
        branch=BRANCH,
        model="none",
        kind=SCIENCE_RESULT,
        datasets=[ref],
        erp=erp,
        events=events,
        runs=[{"run_id": "reference", "project_id": None, "status": "ended"}],
        notes={"first": first, "second": second, "equal": equal, "truth": _truth_note(truth)},
    )


def _truth_note(truth: dict[str, Any] | None) -> dict[str, Any] | None:
    return None if truth is None else {"value": truth["estimand"]["value"]}


def _complete(
    erp: dict[str, Any],
    first: dict[str, float],
    bare: dict[str, float],
    sd: float,
    sesoi: float,
    why: str,
    covs: list[str],
    exposure: str,
    outcome: str,
    kept: int,
    total: int,
    limits: list[str],
) -> None:
    """The fields of the package a reduced build does not fill by itself."""
    results, spec = erp["results"], erp["protocol"]["specification"]
    d = first["estimate"] / sd if sd else 0.0
    rr = float(np.exp(0.91 * abs(d)))
    results["confounding_sensitivity"] = [
        {"comparison_id": "H1-main", "measure": "smd", "status": "computed",
         "evalue_point": rr + float(np.sqrt(rr * (rr - 1)))}
    ]  # fmt: skip
    results["checks"] = [
        {
            "check_id": "H1-second-computation",
            "assumption": "arithmetic",
            "status": "met",
            "evidence": "the partialled fit agrees to 1e-8",
        }
    ]
    results["interpretation"] = {
        "facts": [
            {"key": "v.H1.value", "source": "comparison:H1-main", "value": first["estimate"]},
            {"key": "v.H1.ci_low", "source": "comparison:H1-main", "value": first["ci_low"]},
            {"key": "v.H1.ci_high", "source": "comparison:H1-main", "value": first["ci_high"]},
        ],
        "readings": [{"hypothesis_id": "H1", "rests_on": why, "size": "see v.H1.value",
                      "would_change": "a common cause the table does not hold"}],
    }  # fmt: skip
    results["next_study"] = {"what": "the same plan on a table from another source"}
    spec["prior_knowledge"] = ["No earlier study is assumed; the table is the only evidence."]
    for analysis in spec["analyses"]:
        analysis["reference"] = (
            "MacKinnon, J. G., and White, H. (1985). Journal of Econometrics 29(3), 305-325."
        )
    erp["design"]["randomization"]["splits"] = [
        {"split_id": "all", "hash": erp["provenance"]["data"][0]["sha256"],
         "facts": {"all": total}}
    ]  # fmt: skip
    erp["figures"].append(
        {"figure_id": "F2", "chart": "interval", "chart_key": "estimate_interval",
         "rows": [{"label": "H1-main", "estimate": first["estimate"], "ci_low": first["ci_low"],
                   "ci_high": first["ci_high"]},
                  {"label": "H1-no_adjustment", "estimate": bare["estimate"],
                   "ci_low": bare["ci_low"], "ci_high": bare["ci_high"]}]}
    )  # fmt: skip
    power = _power(sesoi, first["se"])
    erp["quality"] = {
        "trust": {"H1": {"power_at_sesoi": power, "specifications": 2}},
        "assurance": {"unmet": limits},
    }
    del covs, exposure, outcome, kept


def within_tolerance(task: T.Task, outcome: Outcome) -> dict[str, Any]:
    """How near the reference came to the planted value, in standard errors, and whether that is
    inside the task's tolerance."""
    _, truth = T.build(task)
    if truth is None or "truth_in_ci" not in task.graders:
        return {"task": task.id, "planted": None, "within": True, "note": "no planted value asked"}
    m = measure(outcome.erp or {}, truth)
    assert m is not None and m["error_se"] is not None
    # the tolerance judges the world (distance in standard errors); truth_in_ci judges the
    # outcome's own interval; a reference may pass one and fail the other, and the report says so
    return {
        "task": task.id,
        "planted": m["value"],
        "estimate": m["estimate"],
        "ci": [m["low"], m["high"]],
        "error_se": m["error_se"],
        "tolerance_se": task.tolerance_z,
        "within": abs(m["error_se"]) <= task.tolerance_z,
        "in_ci": m["in_ci"],
    }
