"""The verdict of each analysis row, by fixed rules over the runner's numbers.

Every function here is pure: it reads numbers and returns a verdict with a fixed reason code. No
statistic is computed except the Holm adjustment.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from logos_contract.artifacts import Hypothesis
from logos_contract.artifacts.execution import Flag, JudgedRow, Verdict
from logos_contract.artifacts.experiment_design import AnalysisFamily, IndexedExperiment
from logos_contract.jobs import Estimate, NegativeControl, NotComputed, RowResult

# Metrics that carry a direction (the sign of the estimate means something).
SIGNED_METRICS = frozenset(
    {
        "mean_difference",
        "a12_minus_half",
        "pearson_r",
        "spearman_rho",
        "linear_coefficient",
        "log_odds_ratio",
        "difference_of_proportions",
        "log_discordant_ratio",
    }
)
# Metrics that are zero or above: a direction cannot be judged on them. A metric in neither set is
# judged as unsigned.
UNSIGNED_METRICS = frozenset({"eta_squared", "epsilon_squared", "cramers_v", "likelihood_ratio"})


def is_agent_row(experiment: IndexedExperiment) -> bool:
    """An analysis row the registry has no family for: a coding agent writes its code."""
    return (
        experiment.type == "analysis"
        and experiment.family is None
        and experiment.method is not None
    )


def holm(p_values: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p-values, in the order of the input."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted


def negative_control_complete(control: NegativeControl | None, required_k: int) -> bool:
    """Whether the permuted runs reach the number the settings ask for."""
    return required_k <= 0 or (control is not None and control.k >= required_k)


def negative_control_failed(
    control: NegativeControl | None, max_share: float, required_k: int = 0
) -> bool:
    """A control that ran fewer permutations than ``required_k`` is incomplete and never fails
    the row; it is reported as a gap."""
    return (
        control is not None
        and control.k > 0
        and control.k >= required_k
        and control.n_significant / control.k > max_share
    )


def hypothesis_for(
    experiment: IndexedExperiment, hypotheses: Sequence[Hypothesis]
) -> Hypothesis | None:
    """The first hypothesis of the row that the run holds."""
    by_id = {h.id: h for h in hypotheses}
    return next((by_id[i] for i in experiment.hypothesis_ids if i in by_id), None)


def _sign(value: float) -> int:
    return (value > 0) - (value < 0)


def _in_zone(value: float, zone: Sequence[float | None]) -> bool:
    low, high = zone
    return (low is None or low <= value) and (high is None or value <= high)


def _conclusion(estimate: Estimate, alpha: float) -> int:
    """The direction of a significant estimate; 0 when it is not significant, whatever its sign."""
    return _sign(estimate.value) if estimate.p_value < alpha else 0


def _flags(
    experiment: IndexedExperiment, result: RowResult, estimate: Estimate, no_sesoi: bool
) -> list[Flag]:
    flags: list[Flag] = []
    primary = _conclusion(estimate, experiment.alpha)
    if any(
        v.status == "computed"
        and v.estimate is not None
        and _conclusion(v.estimate, experiment.alpha) != primary
        for v in result.variants
    ):
        flags.append("not_robust")
    if any(d.bad for d in result.diagnostics):
        flags.append("bad_diagnostic")
    if no_sesoi:
        flags.append("no_sesoi")
    if result.fallback is not None:
        flags.append("fallback_used")
    return flags


def _equivalence(
    estimate: Estimate, margin: float | None, p_adj: float, alpha: float
) -> tuple[Verdict, str]:
    if margin is None:
        return "insufficient", "no_margin"
    if -margin < estimate.ci90_low and estimate.ci90_high < margin:
        return "supported", "equivalent_within_margin"
    if p_adj < alpha:
        return "not_supported", "differs_from_zero"
    return "insufficient", "inconclusive"


def _directional(
    estimate: Estimate,
    prediction: str,
    hypothesis: Hypothesis,
    sesoi: float | None,
    p_adj: float,
    alpha: float,
) -> tuple[Verdict, str]:
    side = 1 if prediction == "> 0" else -1
    value = side * estimate.value
    low, high = sorted((side * estimate.ci_low, side * estimate.ci_high))
    significant = p_adj < alpha
    if significant and low > 0 and (sesoi is None or value >= sesoi):
        return "supported", "p_and_direction"
    if sesoi is not None and low > -sesoi and high < sesoi:
        return "trivial", "interval_inside_sesoi"
    if _in_zone(estimate.ci_low, hypothesis.falsify.zone) and _in_zone(
        estimate.ci_high, hypothesis.falsify.zone
    ):
        return "not_supported", "falsify_zone"
    if significant and value < 0:
        return "not_supported", "opposite_direction"
    return "insufficient", "inconclusive"


def _nonzero(
    estimate: Estimate, signed: bool, sesoi: float | None, p_adj: float, alpha: float
) -> tuple[Verdict, str]:
    if signed:
        size = abs(estimate.value)
        upper = max(abs(estimate.ci_low), abs(estimate.ci_high))
    else:
        size, upper = estimate.value, estimate.ci_high
    if p_adj < alpha and (sesoi is None or size >= sesoi):
        return "supported", "p_and_size"
    if sesoi is not None and upper < sesoi:
        return "trivial", "interval_below_sesoi"
    return "insufficient", "inconclusive"


def judge_row(
    experiment: IndexedExperiment,
    hypothesis: Hypothesis | None,
    result: RowResult | None,
    p_adjusted: float | None,
    max_share: float,
    required_k: int = 0,
) -> tuple[Verdict, str, list[Flag]]:
    """Verdict, reason code and flags of one row. ``p_adjusted`` is the Holm value for a primary
    row and None for any other row, which keeps its plain p-value."""
    if result is None:
        return "not_tested", "no_result", []
    estimate = result.estimate
    if result.status != "computed" or estimate is None:
        return "not_tested", "not_computed", []
    if negative_control_failed(result.negative_control, max_share, required_k):
        return "not_tested", "negative_control_failed", []
    if hypothesis is None:
        return "not_tested", "no_hypothesis", []
    prediction = hypothesis.prediction
    p_adj = estimate.p_value if p_adjusted is None else p_adjusted
    alpha = experiment.alpha
    signed = estimate.metric in SIGNED_METRICS
    if prediction == "≈ 0":
        margin = hypothesis.equivalence_margin
        verdict, reason = _equivalence(estimate, margin, p_adj, alpha)
        no_sesoi = margin is None
    else:
        if prediction in ("> 0", "< 0"):
            if signed:
                verdict, reason = _directional(
                    estimate, prediction, hypothesis, experiment.sesoi, p_adj, alpha
                )
            else:
                verdict, reason = "insufficient", "no_direction"
        else:
            verdict, reason = _nonzero(estimate, signed, experiment.sesoi, p_adj, alpha)
        no_sesoi = experiment.sesoi is None
    return verdict, reason, _flags(experiment, result, estimate, no_sesoi)


def _holm_by_row(experiments: Sequence[IndexedExperiment], by_id: dict[str, RowResult]):
    """Adjusted p-value of each computed primary row, by experiment id."""
    ids: list[str] = []
    p_values: list[float] = []
    for experiment in experiments:
        result = by_id.get(experiment.experiment_id)
        if (
            experiment.role == "primary"
            and result is not None
            and result.status == "computed"
            and result.estimate is not None
        ):
            ids.append(experiment.experiment_id)
            p_values.append(result.estimate.p_value)
    return dict(zip(ids, holm(p_values), strict=True))


def judge_all(
    experiments: Sequence[IndexedExperiment],
    hypotheses: Sequence[Hypothesis],
    results: Sequence[RowResult],
    max_share: float,
    required_k: int = 0,
    split_mismatch: bool = False,
    unsealed: Mapping[str, str] | None = None,
) -> list[JudgedRow]:
    """Judge every analysis row of the index, in index order. Holm runs over the computed
    primary rows; the other roles keep their plain p-value. With ``split_mismatch`` the runner
    split the data differently from the seal, so no row is tested. ``unsealed`` maps an agent row
    with no sealed code to the reason it was not computed; the runner's row, if any, is ignored."""
    rows = [e for e in experiments if e.family is not None or is_agent_row(e)]
    by_id = {r.experiment_id: r for r in results}
    for experiment_id, reason in (unsealed or {}).items():
        by_id[experiment_id] = _agent_result(experiment_id, reason)
    adjusted = _holm_by_row(rows, by_id)
    judged: list[JudgedRow] = []
    for experiment in rows:
        result = by_id.get(experiment.experiment_id)
        p_adj = adjusted.get(experiment.experiment_id)
        if split_mismatch:
            verdict, reason, flags = "not_tested", "split_mismatch", []
        else:
            verdict, reason, flags = judge_row(
                experiment,
                hypothesis_for(experiment, hypotheses),
                result,
                p_adj,
                max_share,
                required_k,
            )
        computed = result is not None and result.status == "computed" and result.estimate
        judged.append(
            JudgedRow(
                experiment_id=experiment.experiment_id,
                hypothesis_ids=list(experiment.hypothesis_ids),
                role=experiment.role or "exploratory",
                verdict=verdict,
                reason=reason,
                p_adjusted=(
                    (result.estimate.p_value if p_adj is None else p_adj) if computed else None
                ),
                flags=flags,
                result=result or _without_result(experiment),
            )
        )
    return judged


def incomplete_control_gaps(rows: Sequence[JudgedRow], required_k: int) -> list[str]:
    """One gap per computed primary row whose negative control is missing or ran too few
    permutations."""
    return [
        f"judge: {r.experiment_id} negative control incomplete"
        for r in rows
        if r.role == "primary"
        and r.reason != "split_mismatch"
        and r.result.status == "computed"
        and not negative_control_complete(r.result.negative_control, required_k)
    ]


def _without_result(experiment: IndexedExperiment) -> RowResult:
    """A placeholder for a row the runner returned nothing for."""
    return _agent_result(experiment.experiment_id, "error", experiment.family)


def _agent_result(
    experiment_id: str, reason: NotComputed, family: AnalysisFamily | None = None
) -> RowResult:
    """A row with no number; an agent row has no registry family."""
    return RowResult(
        experiment_id=experiment_id,
        status="not_computed",
        reason=reason,
        family=family,
        computed_by="registry" if family else "sealed_agent_code",
    )
