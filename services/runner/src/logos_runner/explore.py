"""The exploration screen: one registry estimate for each variable pair of the card a family
fits, on the exploration rows only, with the p-values adjusted across the screen."""

from __future__ import annotations

from pathlib import Path

from logos_contract import JobRequest, JobResult
from logos_contract.artifacts import AnalysisFamily, DataCard, IndexedExperiment, Variable
from logos_contract.jobs import Estimate, Pattern
from logos_tables.reading import read_table

from logos_runner import __version__
from logos_runner.execute import _try_estimate, file_sha256
from logos_runner.frame import SplitMismatch, build_analysis, card_levels, rebuild_split
from logos_runner.registry import NotComputedError

# The fit table of the experiment-design validator (`_FITS` in
# `logos_experiment_design/packs/validators.py`), as data: the families that fit an outcome of
# each measurement level, in the order the screen tries them. The runner does not import a stage.
_FITS: dict[str, tuple[str, ...]] = {
    "scale": (
        "mean_difference",
        "rank_difference",
        "anova",
        "kruskal",
        "linear_regression",
        "pearson",
        "spearman",
    ),
    "ordinal": ("rank_difference", "kruskal", "spearman", "ordinal_regression", "chi_square"),
    "nominal, 2 levels": (
        "chi_square",
        "fisher_exact",
        "logistic_regression",
        "two_proportion",
        "mcnemar",
    ),
    "nominal": ("chi_square", "multinomial_regression"),
}
# The validator's rule: these families take a scale exposure, every other family compares groups
# (and pearson and spearman take no group exposure).
_SCALE_EXPOSURE = frozenset(
    {
        "pearson",
        "spearman",
        "linear_regression",
        "logistic_regression",
        "ordinal_regression",
        "multinomial_regression",
    }
)
_CORRELATIONS = frozenset({"pearson", "spearman"})
# The measure the screen prefers as the outcome of a pair.
_OUTCOME_RANK = {"scale": 0, "ordinal": 1, "nominal": 2}


def _fit_key(variable: Variable) -> str:
    if variable.measure != "nominal":
        return variable.measure
    return "nominal, 2 levels" if len(card_levels(variable)) == 2 else "nominal"


def _usable(variable: Variable) -> bool:
    return (
        variable.kind == "single"
        and "possible_pii" not in variable.flags
        and variable.type != "date"
        and variable.measure in _OUTCOME_RANK
    )


def _families(outcome: Variable, exposure: Variable) -> list[AnalysisFamily]:
    fits = _FITS.get(_fit_key(outcome), ())
    if exposure.measure == "scale":
        names = [f for f in fits if f in _SCALE_EXPOSURE]
    else:
        names = [f for f in fits if f not in _CORRELATIONS]
    return [AnalysisFamily(name) for name in names]


def candidate_pairs(card: DataCard) -> list[tuple[Variable, Variable]]:
    """The (outcome, exposure) pairs a registry family fits, one per variable pair, in the
    order of the variables' positions."""
    variables = sorted((v for v in card.variables if _usable(v)), key=lambda v: v.position)
    pairs = []
    for i, first in enumerate(variables):
        for second in variables[i + 1 :]:
            outcome, exposure = sorted(
                (first, second), key=lambda v: (_OUTCOME_RANK[v.measure], v.position)
            )
            if _families(outcome, exposure):
                pairs.append((outcome, exposure))
    return pairs


def holm(p_values: list[float]) -> list[float]:
    """Holm step-down adjustment, in the order of ``p_values``."""
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    adjusted = [0.0] * len(p_values)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted


def _row(
    outcome: Variable, exposure: Variable, family: AnalysisFamily, alpha: float
) -> IndexedExperiment:
    levels = card_levels(exposure)
    outcome_levels = card_levels(outcome)
    return IndexedExperiment(
        experiment_id=f"pat-{outcome.name}-{exposure.name}",
        type="analysis",
        hypothesis_ids=["screen"],
        datasets=[],
        baselines=[],
        metrics=[],
        controls=[],
        plan_section="screen",
        outcome=[outcome.name],
        exposure=[exposure.name],
        reference_level=levels[0] if exposure.measure != "scale" and levels else None,
        event_level=outcome_levels[-1] if _fit_key(outcome) == "nominal, 2 levels" else None,
        rows="exploration",
        family=family,
        alpha=alpha,
    )


def _screen(table, split, request: JobRequest) -> list[tuple[IndexedExperiment, Estimate]]:
    """Each pair's estimate with the first family, in table order, that computes it."""
    ask = request.explore
    done = []
    for outcome, exposure in candidate_pairs(request.card)[: ask.max_pairs]:
        for family in _families(outcome, exposure):
            row = _row(outcome, exposure, family, ask.alpha)
            try:
                analysis = build_analysis(table, request.card, row, split.exploration, request.seed)
            except NotComputedError:
                break
            result = _try_estimate(analysis, family)
            if isinstance(result, Estimate):
                done.append((row, result))
                break
    return done


def explore(request: JobRequest, path: Path) -> JobResult:
    """The patterns the screen finds in the file at ``path``, sorted by adjusted p-value.

    An unreadable file raises ``TableError``."""
    if file_sha256(path) != request.snapshot_sha256:
        return JobResult(status="snapshot_changed", runner_version=__version__)
    table = read_table(path, request.card.source.filename)
    try:
        split = rebuild_split(len(table.frame), request.card)
    except SplitMismatch:
        return JobResult(status="not_computed", runner_version=__version__)
    done = _screen(table.frame, split, request)
    adjusted = holm([estimate.p_value for _, estimate in done])
    patterns = [
        Pattern(
            pattern_id=row.experiment_id,
            outcome=row.outcome[0],
            exposure=row.exposure[0],
            family=row.family,
            estimate=estimate,
            p_adjusted=p,
        )
        for (row, estimate), p in zip(done, adjusted, strict=True)
    ]
    patterns.sort(key=lambda p: (p.p_adjusted, p.pattern_id))
    return JobResult(
        status="done",
        patterns=patterns,
        runner_version=__version__,
        split_mask_sha256=split.digest,
    )
