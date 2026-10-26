"""Evidence records: one record per judged row, graded by code, and the job attempts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from logos_contract import Attempt, EvidenceRecord, EvidenceRecords
from logos_contract.artifacts import Hypothesis, claim_key
from logos_contract.artifacts.execution import ExecutionRun, JudgedRow
from logos_contract.artifacts.experiment_design import IndexedExperiment

from logos_execution import grade_rules, judge_rules
from logos_execution.next_step import suggest

_DONE_STATUSES = frozenset({"done", "not_computed"})
_KAPPA = 0.5


def _claim_key(hypothesis: Hypothesis | None) -> str | None:
    """The key of the claim the row tests; ``None`` without a hypothesis or a named side."""
    if hypothesis is None:
        return None
    named = hypothesis.variables
    exposure = named.exposure if named else [hypothesis.exposure]
    outcome = named.outcome if named else [hypothesis.outcome]
    if not any(n.strip() for n in exposure) or not any(n.strip() for n in outcome):
        return None
    return claim_key(exposure, outcome, hypothesis.prediction)


def _e_value(p: float | None, confirmatory: bool) -> float | None:
    """The calibrator ``kappa * p^(kappa - 1)``; only a confirmatory row on rows not used before
    carries one, and the run says so in ``confirmatory``."""
    return _KAPPA * p ** (_KAPPA - 1) if confirmatory and p is not None and p > 0 else None


def _record(
    engine_run_id: str,
    run: ExecutionRun,
    row: JudgedRow,
    experiment: IndexedExperiment,
    hypotheses: Sequence[Hypothesis],
    snapshot_sha256: str,
    runner_version: str | None,
    round: int,
    bundle_sha256: str | None,
) -> EvidenceRecord:
    result = row.result
    estimate = result.estimate
    agent_code = result.computed_by == "sealed_agent_code"
    hypothesis = judge_rules.hypothesis_for(experiment, hypotheses)
    if row.verdict == "not_tested":
        grade, reasons = grade_rules.NOT_TESTED
    else:
        grade, reasons = grade_rules.grade(
            experiment,
            hypothesis,
            row.flags,
            run.confirmatory,
            agent_code,
        )
    return EvidenceRecord(
        record_id=f"{engine_run_id}/{row.experiment_id}",
        analysis_id=row.experiment_id,
        round=round,
        hypothesis_ids=row.hypothesis_ids,
        role=row.role,
        family=None if agent_code else result.family,
        metric=estimate.metric if estimate else None,
        estimate=estimate.value if estimate else None,
        ci_low=estimate.ci_low if estimate else None,
        ci_high=estimate.ci_high if estimate else None,
        n=estimate.n_used if estimate else None,
        p=estimate.p_value if estimate else None,
        p_adj=row.p_adjusted,
        claim_key=_claim_key(hypothesis),
        e_value=_e_value(estimate.p_value if estimate else None, run.confirmatory),
        sesoi=experiment.sesoi,
        verdict=row.verdict,
        reason=row.reason,
        flags=row.flags,
        negative_control=result.negative_control,
        diagnostics=result.diagnostics,
        confirmatory=run.confirmatory,
        computed_by=result.computed_by,
        bundle_sha256=bundle_sha256 if agent_code else None,
        deviations=[f"fallback: {result.fallback}"] if result.fallback else [],
        grade=grade,
        grade_reasons=reasons,
        seal_id=run.seal_id,
        spec_sha256=run.spec_sha256,
        snapshot_sha256=snapshot_sha256,
        runner_version=runner_version,
    )


def build(
    engine_run_id: str,
    run: ExecutionRun,
    experiments: Sequence[IndexedExperiment],
    hypotheses: Sequence[Hypothesis],
    history: Sequence[dict],
    snapshot_sha256: str,
    runner_version: str | None,
    round: int,
    bundle_shas: Mapping[str, str] | None = None,
) -> EvidenceRecords:
    """The records and attempts of a run: every judged row is a record, a row without numbers
    too (it is `not_tested` and must still be reported). ``bundle_shas`` maps an agent row to the
    digest of its sealed code."""
    by_id = {e.experiment_id: e for e in experiments}
    last_done = max(
        (i for i, entry in enumerate(history) if entry["status"] in _DONE_STATUSES), default=None
    )
    # Only a technical failure is worth running again; a changed snapshot needs a new seal.
    job_failed = bool(history) and all(e["status"] == "failed_technical" for e in history)
    records = [
        _record(
            engine_run_id,
            run,
            row,
            by_id[row.experiment_id],
            hypotheses,
            snapshot_sha256,
            runner_version,
            round,
            (bundle_shas or {}).get(row.experiment_id),
        )
        for row in run.rows
    ]
    attempts = []
    for index, entry in enumerate(history):
        status = entry["status"]
        done = status in _DONE_STATUSES
        attempts.append(
            Attempt(
                attempt_id=f"{engine_run_id}/job-{index + 1}",
                number=index + 1,
                status="done" if done else "failed",
                reason=None if done else (entry.get("error") or status),
                record_ids=[r.record_id for r in records] if index == last_done else [],
            )
        )
    return EvidenceRecords(
        engine_run_id=engine_run_id,
        records=records,
        attempts=attempts,
        next_step=suggest(records, job_failed=job_failed),
    )
