"""Run a job: check the file, prepare each analysis row, estimate it and add the checks that
only a primary row gets (negative control and sensitivity variants)."""

from __future__ import annotations

import dataclasses
import hashlib
import time
from pathlib import Path

import numpy as np
from logos_analysis.frame import (
    SplitMismatch,
    build_analysis,
    not_computed_reason,
    rebuild_split,
)
from logos_analysis.registry import Analysis, NotComputedError, diagnose, estimate
from logos_analysis.sandbox import Sandbox
from logos_contract import JobRequest, JobResult
from logos_contract.artifacts import AnalysisFamily, IndexedExperiment
from logos_contract.jobs import (
    DiagnosticResult,
    Estimate,
    NegativeControl,
    NotComputed,
    RowResult,
    Variant,
    VariantResult,
)
from logos_tables.reading import read_table

from logos_runner import __version__
from logos_runner.agent import bundle_matches, is_agent_row, plant_effect, run_row
from logos_runner.synthetic import synthesize

_HASH_CHUNK = 1024 * 1024
#: The family a rank-based variant uses in place of the row's family.
RANK_FAMILY: dict[AnalysisFamily, AnalysisFamily] = {
    AnalysisFamily.mean_difference: AnalysisFamily.rank_difference,
    AnalysisFamily.anova: AnalysisFamily.kruskal,
    AnalysisFamily.pearson: AnalysisFamily.spearman,
}
_WINSOR_TAIL = 0.01


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_HASH_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _all_not_computed(request: JobRequest, reason: NotComputed) -> list[RowResult]:
    return [
        RowResult(
            experiment_id=row.experiment_id,
            status="not_computed",
            reason=reason,
            family=row.family,
        )
        for row in _analysis_rows(request)
    ]


def _analysis_rows(request: JobRequest, *, agents: bool = True) -> list[IndexedExperiment]:
    """The rows the runner computes: the analyses that name a family and, with ``agents``, the
    ones an agent wrote code for."""
    return [
        e
        for e in request.spec.experiments
        if e.type == "analysis" and (e.family is not None or (agents and is_agent_row(e)))
    ]


def execute(request: JobRequest, path: Path, sandbox: Sandbox | None = None) -> JobResult:
    """The result of ``request`` on the file at ``path``.

    A failure of one row never ends the job. An unreadable file raises ``TableError``. An agent
    row runs in ``sandbox``; without one it is not computed."""
    if file_sha256(path) != request.snapshot_sha256:
        return JobResult(
            status="snapshot_changed",
            rows=_all_not_computed(request, "snapshot_changed"),
            runner_version=__version__,
        )
    table = read_table(path, request.card.source.filename)
    try:
        split = rebuild_split(len(table.frame), request.card, table.frame)
    except SplitMismatch:
        return JobResult(
            status="not_computed",
            rows=_all_not_computed(request, "split_mismatch"),
            runner_version=__version__,
        )
    return _run_rows(table.frame, split, request, dry=False, sandbox=sandbox)


def dry_run(request: JobRequest) -> JobResult:
    """The result of ``request`` on a synthetic copy of the card's data.

    No file is read. Negative control and variants are left out: a dry run only shows whether
    each row can run."""
    table = synthesize(request.card, request.seed)
    try:
        split = rebuild_split(len(table), request.card)
    except SplitMismatch:
        return JobResult(
            status="not_computed",
            rows=_all_not_computed(request, "split_mismatch"),
            runner_version=__version__,
        )
    return _run_rows(table, split, request, dry=True)


def agent_trial(request: JobRequest, sandbox: Sandbox | None) -> JobResult:
    """Run each bundle of ``request`` on a synthetic copy of the card's data, with the effect
    ``request.plant`` names planted in it. Every number comes from synthetic data.

    ``error`` holds the first bundle failure as ``'<ExceptionType> in <phase>'``."""
    table = synthesize(request.card, request.seed)
    try:
        split = rebuild_split(len(table), request.card)
    except SplitMismatch:
        return JobResult(
            status="not_computed",
            rows=_all_not_computed(request, "split_mismatch"),
            runner_version=__version__,
        )
    deadline = time.monotonic() + request.limits.max_seconds
    rows: list[RowResult] = []
    failure = None
    rows_by_id = {e.experiment_id: e for e in _analysis_rows(request)}
    for bundle in request.bundles:
        row = rows_by_id.get(bundle.experiment_id)
        if row is None or not is_agent_row(row):
            raise ValueError(f"bundle names {bundle.experiment_id}, which is not an agent row")
        if not bundle_matches(bundle):
            rows.append(_failed(row, "bundle_mismatch"))
            continue
        try:
            analysis = build_analysis(table, request.card, row, split.keep(row.rows), request.seed)
        except NotComputedError as error:
            rows.append(_failed(row, error.reason))
            continue
        if request.plant is not None:
            analysis = dataclasses.replace(analysis, frame=plant_effect(analysis, request.plant))
        result, error = run_row(
            sandbox,
            row,
            bundle,
            analysis,
            request,
            k=request.limits.negative_control_k,
            seed=request.seed,
            deadline=deadline,
        )
        rows.append(result)
        failure = failure or error
    return JobResult(
        status=_status(rows),
        rows=rows,
        error=failure,
        runner_version=__version__,
        split_mask_sha256=split.digest,
    )


def _status(rows: list[RowResult]):
    computed = any(r.status == "computed" for r in rows)
    return "done" if computed or not rows else "not_computed"


def _run_rows(
    table, split, request: JobRequest, *, dry: bool, sandbox: Sandbox | None = None
) -> JobResult:
    deadline = time.monotonic() + request.limits.max_seconds
    rows = []
    for index, row in enumerate(_analysis_rows(request, agents=not dry)):
        if time.monotonic() > deadline:
            rows.append(_failed(row, "error"))
            continue
        keep = split.keep(row.rows)
        try:
            rows.append(_run_row(table, keep, row, index, request, deadline, dry, sandbox))
        except Exception as error:  # one row never ends the job
            rows.append(_failed(row, not_computed_reason(error)))
    return JobResult(
        status=_status(rows),
        rows=rows,
        runner_version=__version__,
        split_mask_sha256=split.digest,
    )


def _failed(row: IndexedExperiment, reason: NotComputed) -> RowResult:
    return RowResult(
        experiment_id=row.experiment_id, status="not_computed", reason=reason, family=row.family
    )


def _run_agent_row(table, keep, row, index, request, deadline, sandbox) -> RowResult:
    """Run the sealed bundle of an agent row on the declared columns of the kept rows."""
    bundle = next((b for b in request.bundles if b.experiment_id == row.experiment_id), None)
    if bundle is None or not bundle_matches(bundle):
        return _failed(row, "bundle_mismatch")
    try:
        analysis = build_analysis(table, request.card, row, keep, request.seed)
    except NotComputedError as error:
        return _failed(row, error.reason)
    result, _ = run_row(
        sandbox,
        row,
        bundle,
        analysis,
        request,
        k=request.limits.negative_control_k,
        seed=request.seed + index,
        deadline=deadline,
    )
    return result


def _run_row(table, keep, row, index, request, deadline, dry, sandbox=None) -> RowResult:
    if row.family is None:
        return _run_agent_row(table, keep, row, index, request, deadline, sandbox)
    try:
        analysis = build_analysis(table, request.card, row, keep, request.seed)
    except NotComputedError as error:
        return _failed(row, error.reason)
    ran, fallback, result, diagnostics = _estimate_with_fallback(analysis, row)
    if isinstance(result, NotComputedError):
        return RowResult(
            experiment_id=row.experiment_id,
            status="not_computed",
            reason=result.reason,
            family=ran,
            fallback=fallback,
            diagnostics=diagnostics,
        )
    out = RowResult(
        experiment_id=row.experiment_id,
        status="computed",
        family=ran,
        fallback=fallback,
        estimate=result,
        diagnostics=diagnostics,
    )
    if row.role == "primary" and not dry:
        out.negative_control = _negative_control(analysis, ran, index, request, deadline)
        out.variants = _variants(table, keep, request, analysis, ran)
    return out


def _try_estimate(analysis: Analysis, name: AnalysisFamily | None) -> Estimate | NotComputedError:
    try:
        return estimate(analysis, name)
    except NotComputedError as error:
        return error
    except Exception:  # a library failure on this data is a row that cannot be computed
        return NotComputedError("error")


def _try_diagnose(analysis: Analysis, name: AnalysisFamily | None) -> list[DiagnosticResult]:
    try:
        return diagnose(analysis, name)
    except Exception:  # a diagnostic that cannot run is not a finding
        return []


def _estimate_with_fallback(analysis: Analysis, row: IndexedExperiment):
    """Estimate with the row's family; when a declared fallback's condition holds (the estimate
    failed for that reason, or the diagnostic is bad) estimate with the fallback's family."""
    ran = row.family
    result = _try_estimate(analysis, ran)
    diagnostics = _try_diagnose(analysis, ran)
    for fallback in row.fallbacks:
        failed = isinstance(result, NotComputedError) and result.reason == fallback.when
        bad = any(d.check == fallback.when and d.bad for d in diagnostics)
        if failed or bad:
            ran = fallback.use
            return (
                ran,
                fallback.when,
                _try_estimate(analysis, ran),
                _try_diagnose(analysis, ran),
            )
    return ran, None, result, diagnostics


def _negative_control(
    analysis: Analysis, name: AnalysisFamily, index: int, request: JobRequest, deadline: float
) -> NegativeControl | None:
    """Permute the exposure rows ``k`` times; an analysis that tracks the exposure finds almost
    none of the permuted ones significant."""
    k = request.limits.negative_control_k
    exposure = analysis.row.exposure
    if k == 0 or not exposure or analysis.frame.empty:
        return None
    rng = np.random.default_rng([request.seed, index])
    done = significant = 0
    for _ in range(k):
        if time.monotonic() > deadline:
            break
        order = rng.permutation(len(analysis.frame))
        permuted = analysis.frame.copy()
        for column in exposure:
            permuted[column] = analysis.frame[column].to_numpy()[order]
        outcome = _try_estimate(dataclasses.replace(analysis, frame=permuted), name)
        done += 1
        if isinstance(outcome, Estimate) and outcome.p_value < analysis.row.alpha:
            significant += 1
    if done < k:  # the deadline cut it short: a partial control is not reported
        return None
    return NegativeControl(k=done, n_significant=significant)


def _variants(
    table, keep, request, analysis: Analysis, name: AnalysisFamily
) -> list[VariantResult]:
    results: list[VariantResult] = []
    row = analysis.row
    if row.covariates:
        bare = row.model_copy(update={"covariates": []})
        results.append(
            _variant("no_covariates", lambda: _estimate_on(table, keep, request, bare, name))
        )
    outcome = row.outcome[0] if row.outcome else None
    if outcome is not None and outcome in analysis.frame and _numeric(analysis, outcome):
        results.append(_variant("winsorized", lambda: _winsorized(analysis, outcome, name)))
    if name in RANK_FAMILY:
        results.append(_variant("rank_family", lambda: estimate(analysis, RANK_FAMILY[name])))
    return results


def _numeric(analysis: Analysis, column: str) -> bool:
    return analysis.frame[column].dtype.kind in "fi"


def _estimate_on(table, keep, request, row, name) -> Estimate:
    return estimate(build_analysis(table, request.card, row, keep, request.seed), name)


def _winsorized(analysis: Analysis, outcome: str, name: AnalysisFamily) -> Estimate:
    values = analysis.frame[outcome]
    low, high = values.quantile([_WINSOR_TAIL, 1 - _WINSOR_TAIL])
    frame = analysis.frame.assign(**{outcome: values.clip(low, high)})
    return estimate(dataclasses.replace(analysis, frame=frame), name)


def _variant(variant: Variant, run) -> VariantResult:
    try:
        return VariantResult(variant=variant, status="computed", estimate=run())
    except Exception as error:
        return VariantResult(
            variant=variant, status="not_computed", reason=not_computed_reason(error)
        )
