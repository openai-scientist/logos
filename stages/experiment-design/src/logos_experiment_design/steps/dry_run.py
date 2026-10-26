"""Dry run: the analysis spec runs on a synthetic copy of the data before the plan is sealed.

The runner returns the run status of each row only. A row that cannot run becomes a code
finding. A dry run that fails, times out or finds no runner never fails the step: it leaves one
MINOR finding that says the check did not happen.
"""

import zlib

from logos_contract import JobLimits, JobRequest, JobResult, RowResult
from logos_contract.artifacts import ExperimentIndex
from logos_engine import RunContext
from logos_engine.publish import PlatformError

from logos_experiment_design.contracts import Finding
from logos_experiment_design.data_card import stored_card
from logos_experiment_design.packs.validators import _anchor, is_agent_row
from logos_experiment_design.publication.experiment_index import rebind_index
from logos_experiment_design.workspace import Run

UNAVAILABLE_ID = "dry-run-unavailable"
AGENT_NOTE = "computed by sealed agent code in execution; checked by calibration there"
# A row the plan cannot fix by luck: the spec asks for something the data or the runner lacks.
MAJOR_REASONS = frozenset(
    {
        "missing_variable",
        "levels",
        "unsupported",
        "design_unsupported",
        "design_invalid",
        "error",
    }
)
# A row that failed for a size or numeric reason the synthetic copy may not share with the data.
MINOR_REASONS = frozenset({"too_few_rows", "not_converged", "separation", "disclosure"})
_SYNTHETIC = (
    " on a synthetic copy that keeps no relation between variables; the real data may differ"
)


def _registry_rows(index: ExperimentIndex) -> ExperimentIndex:
    """``index`` without the agent rows: the registry cannot run them."""
    rows = [e for e in index.experiments if not is_agent_row(e)]
    return index.model_copy(update={"experiments": rows})


def _agent_notes(index: ExperimentIndex) -> list[Finding]:
    return [
        Finding(
            id=f"dry-run-agent-{e.experiment_id}",
            severity="MINOR",
            category="reproducibility",
            anchor=_anchor(e),
            issue=f"Analysis {e.experiment_id} was not dry-run: {AGENT_NOTE}.",
            consequence="The registry dry run does not try this analysis.",
            suggestion="No change needed.",
            kind="needs_evidence",
        )
        for e in index.experiments
        if is_agent_row(e)
    ]


def _request(card, index: ExperimentIndex, max_seconds: int) -> JobRequest:
    source = card.source
    return JobRequest(
        kind="dry_run",
        dataset_version_id=source.dataset_version_id or "",
        snapshot_sha256=source.sha256,
        spec=index,
        card=card,
        seed=zlib.crc32(index.model_dump_json(by_alias=True).encode()),
        limits=JobLimits(negative_control_k=0, max_seconds=max_seconds),
    )


def _unavailable(reason: str) -> Finding:
    return Finding(
        id=UNAVAILABLE_ID,
        severity="MINOR",
        category="reproducibility",
        anchor="Experiment index",
        issue=f"The dry run of the analysis spec did not finish ({reason}).",
        consequence="The spec was not tried on any data, so a row that cannot run is not found.",
        suggestion="Run the dry run again, or check the spec against the data card by hand.",
        kind="needs_evidence",
    )


def _row_finding(row: RowResult, index: ExperimentIndex) -> Finding | None:
    if row.status != "not_computed" or row.reason is None:
        return None
    major = row.reason in MAJOR_REASONS
    if not major and row.reason not in MINOR_REASONS:
        return None
    experiment = next((e for e in index.experiments if e.experiment_id == row.experiment_id), None)
    if experiment is None:
        return None
    issue = (
        f"The dry run could not compute analysis {row.experiment_id} "
        f"(family {row.family}): reason {row.reason}."
    )
    if not major:
        issue = issue.rstrip(".") + "," + _SYNTHETIC + "."
    return Finding(
        id=f"dry-run-{row.experiment_id}",
        severity="MAJOR" if major else "MINOR",
        category="reproducibility",
        anchor=_anchor(experiment),
        issue=issue,
        consequence=(
            "The analysis would not produce an estimate when the plan is executed."
            if major
            else "The analysis may not produce an estimate on the real data."
        ),
        suggestion=(
            "Change the analysis so the runner can compute it: check its variables, levels, "
            "family and the survey design on the data card."
            if major
            else "Check that the analysis has enough rows and a stable model, or disclose the risk."
        ),
    )


def dry_run_findings(run: Run, ctx: RunContext, index: ExperimentIndex) -> list[Finding]:
    """Findings from a dry run of ``index``; none when the run has no data card or the
    ``dry_run`` setting is off."""
    settings = ctx.settings
    if not settings.dry_run or run.store.state.role != "analysis":
        return []
    notes = _agent_notes(index)
    registry = _registry_rows(index)
    if not registry.experiments:
        return notes
    request = _request(stored_card(run.store.path), registry, settings.dry_run_timeout_seconds)
    try:
        result: JobResult = ctx.run_job_blocking(
            request, timeout_seconds=settings.dry_run_timeout_seconds
        )
    except PlatformError as exc:
        return [*notes, _unavailable(str(exc))]
    if result.status == "failed_technical":
        return [*notes, _unavailable(result.error or "the runner failed")]
    return [*notes, *(f for row in result.rows if (f := _row_finding(row, index)) is not None)]


def plan_dry_run(run: Run, stage: int, plan_name: str) -> list[Finding]:
    """``dry_run_findings`` for the index stored with the plan of ``stage``."""
    store = run.store
    if not run.ctx.settings.dry_run or store.state.role != "analysis":
        return []
    index = rebind_index(
        ExperimentIndex.model_validate_json(store.read(stage, "index.json")),
        store.read(stage, plan_name),
    )
    return dry_run_findings(run, run.ctx, index)
