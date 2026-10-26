"""Calibration of a coding agent's bundle, by fixed rules over three runner trials.

The trials run on the synthetic copy. The planted effect must be found in the predicted
direction, the reversed plant must come out reversed, and with no plant the permuted-exposure
runs may be significant in at most ``max_share`` of the cases. The checks cover direction and
detection, not the scale of the estimate.
"""

from __future__ import annotations

from logos_contract import Calibration, CalibrationCheck, JobResult
from logos_contract.artifacts import Hypothesis
from logos_contract.jobs import RowResult

CHECKS_ARE = "direction and detection only; the scale of the estimate is not checked"


def predicted_sign(hypothesis: Hypothesis | None) -> int:
    """The sign the hypothesis predicts; a two-sided or equivalence prediction plants +1."""
    return -1 if hypothesis is not None and hypothesis.prediction == "< 0" else 1


def _row(job: JobResult, experiment_id: str) -> tuple[RowResult | None, str | None]:
    """The computed row of the trial, or why there is none."""
    if job.status != "done":
        return None, f"the trial job ended {job.status}" + (f" ({job.error})" if job.error else "")
    row = next((r for r in job.rows if r.experiment_id == experiment_id), None)
    if row is None:
        return None, "the trial returned no row"
    if row.status != "computed" or row.estimate is None:
        return None, f"the bundle was not computed: {row.reason}"
    return row, None


def _sign(value: float) -> int:
    return (value > 0) - (value < 0)


def evaluate(
    experiment_id: str,
    sign: int,
    alpha: float,
    planted: JobResult,
    reverse: JobResult,
    null: JobResult,
    max_share: float,
    required_k: int,
) -> Calibration:
    """The calibration of one bundle. ``required_k`` is the number of permuted runs the null trial
    must have made."""
    checks: list[CalibrationCheck] = []

    row, why = _row(planted, experiment_id)
    estimate = row.estimate if row else None
    ok = estimate is not None and _sign(estimate.value) == sign and estimate.p_value < alpha
    checks.append(
        CalibrationCheck(
            name="planted",
            passed=ok,
            estimate=estimate.value if estimate else None,
            p_value=estimate.p_value if estimate else None,
            detail=why or (None if ok else "the planted effect was not found in its direction"),
        )
    )

    row, why = _row(reverse, experiment_id)
    estimate = row.estimate if row else None
    ok = estimate is not None and _sign(estimate.value) == -sign
    checks.append(
        CalibrationCheck(
            name="reversed",
            passed=ok,
            estimate=estimate.value if estimate else None,
            p_value=estimate.p_value if estimate else None,
            detail=why or (None if ok else "the reversed plant did not give the opposite sign"),
        )
    )

    row, why = _row(null, experiment_id)
    estimate = row.estimate if row else None
    control = row.negative_control if row else None
    detail = why
    ok = False
    if row is not None:
        if control is None or control.k < required_k:
            detail = f"the null trial made fewer than {required_k} permuted runs"
        elif control.n_significant / control.k > max_share:
            detail = f"{control.n_significant} of {control.k} permuted runs were significant"
        else:
            ok = True
    checks.append(
        CalibrationCheck(
            name="null",
            passed=ok,
            estimate=estimate.value if estimate else None,
            p_value=estimate.p_value if estimate else None,
            detail=detail,
        )
    )
    return Calibration(
        experiment_id=experiment_id, passed=all(c.passed for c in checks), checks=checks
    )
