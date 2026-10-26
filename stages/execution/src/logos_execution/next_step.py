"""The step code suggests after a round of evidence: the first rule that fires wins."""

from __future__ import annotations

from collections.abc import Sequence

from logos_contract import EvidenceRecord, NextStep

_NOT_RUN_REASONS = frozenset({"not_computed", "no_result"})


def _ids(records: Sequence[EvidenceRecord]) -> list[str]:
    return [r.record_id for r in records]


def _could_not_run(record: EvidenceRecord) -> bool:
    # A fallback the plan declared is not a departure from the plan, so deviations do not count.
    return record.verdict == "not_tested" and record.reason in _NOT_RUN_REASONS


def _too_imprecise(record: EvidenceRecord) -> bool:
    if (
        record.verdict != "insufficient"
        or record.sesoi is None
        or record.ci_low is None
        or record.ci_high is None
    ):
        return False
    return record.ci_high - record.ci_low > 2 * record.sesoi


def suggest(records: Sequence[EvidenceRecord], job_failed: bool) -> NextStep:
    """The next step from the records of a round; `job_failed` means no attempt finished."""
    if job_failed:
        return NextStep(suggestion="rerun", action="rerun", rule="the job failed on every attempt")
    primary = [r for r in records if r.role == "primary"]
    if hit := [r for r in primary if _could_not_run(r)]:
        return NextStep(
            suggestion="refine",
            action="send_back",
            target_stage_key="experiment_design",
            rule="the plan could not run as written",
            record_ids=_ids(hit),
        )
    if hit := [r for r in primary if r.verdict == "not_supported"]:
        return NextStep(
            suggestion="pivot",
            action="send_back",
            target_stage_key="hypothesis",
            rule="a primary hypothesis is not supported",
            record_ids=_ids(hit),
        )
    if hit := [r for r in primary if _too_imprecise(r)]:
        return NextStep(
            suggestion="underpowered",
            action="accept",
            rule="a primary result is too imprecise to decide; close as not enough, or add data",
            record_ids=_ids(hit),
        )
    return NextStep(
        suggestion="proceed",
        action="accept",
        rule="every primary result has a verdict",
        record_ids=_ids(primary),
    )
