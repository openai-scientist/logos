"""The dry run before the seal: one runner job per index, a code finding per row that cannot run."""

import hashlib
import zlib

import pytest
from logos_contract import JobResult
from logos_contract.artifacts import ExperimentIndex
from logos_engine import TokenBudget
from logos_engine.publish import PlatformError

from logos_experiment_design.config import ExperimentDesignSettings
from logos_experiment_design.contracts import AgentOutput
from logos_experiment_design.data_card import stored_card
from logos_experiment_design.steps.common import major_fix, merge_deterministic
from logos_experiment_design.steps.dry_run import dry_run_findings, plan_dry_run
from logos_experiment_design.steps.routing import critic_options, final_options
from tests.support.data_card import card_body
from tests.support.steps import WITH_CARD, open_run

PLAN = "## Experiment E1: Comparison\nProtocol.\n## Experiment E2: Second\nMore.\n"


def _experiment(identifier: str, heading: str) -> dict:
    return {
        "experiment_id": identifier,
        "type": "analysis",
        "hypothesis_ids": ["H1"],
        "datasets": ["D1"],
        "baselines": [],
        "metrics": [],
        "controls": [],
        "plan_section": heading,
        "outcome": ["satisfaction"],
        "exposure": ["group"],
        "reference_level": "office",
        "role": "primary",
        "family": "mean_difference",
        "rows": "confirmation",
    }


def index() -> ExperimentIndex:
    return ExperimentIndex.model_validate(
        {
            "plan_sha256": hashlib.sha256(PLAN.encode()).hexdigest(),
            "experiments": [
                _experiment("E1", "## Experiment E1: Comparison"),
                _experiment("E2", "## Experiment E2: Second"),
            ],
        }
    )


def row(identifier: str, status: str = "not_computed", reason: str | None = None) -> dict:
    return {
        "experiment_id": identifier,
        "status": status,
        "reason": reason,
        "family": "mean_difference",
    }


def result(*rows: dict, status: str = "done", error: str | None = None) -> JobResult:
    return JobResult.model_validate(
        {"status": status, "rows": list(rows), "error": error, "runner_version": "1"}
    )


class FakeJobs:
    """A ``run_job_blocking`` that answers with a result (or raises) and keeps the requests."""

    def __init__(self, answer):
        self.answer = answer
        self.requests = []
        self.timeouts = []

    def __call__(self, request, *, timeout_seconds, **_):
        self.requests.append(request)
        self.timeouts.append(timeout_seconds)
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


def run_with(tmp_path, answer, documents=WITH_CARD, **settings):
    ctx, run = open_run(tmp_path, documents)
    ctx.settings = ExperimentDesignSettings(**settings)
    ctx.run_job_blocking = FakeJobs(answer)
    return ctx, run


def test_the_request_is_a_dry_run_of_the_index_on_the_stored_card(tmp_path):
    ctx, run = run_with(tmp_path, result(row("E1", "computed"), row("E2", "computed")))
    assert dry_run_findings(run, ctx, index()) == []
    (request,) = ctx.run_job_blocking.requests
    assert request.kind == "dry_run" and request.seal_id is None and request.spec_sha256 is None
    assert request.spec == index()
    assert request.card == stored_card(run.store.path)
    assert request.snapshot_sha256 == card_body()["source"]["sha256"]
    assert request.seed == zlib.crc32(index().model_dump_json(by_alias=True).encode())
    assert request.limits.negative_control_k == 0 and request.limits.max_seconds == 600
    assert ctx.run_job_blocking.timeouts == [600]


def test_the_timeout_setting_bounds_the_job_and_the_wait(tmp_path):
    ctx, run = run_with(tmp_path, result(), dry_run_timeout_seconds=30)
    dry_run_findings(run, ctx, index())
    assert ctx.run_job_blocking.requests[0].limits.max_seconds == 30
    assert ctx.run_job_blocking.timeouts == [30]


@pytest.mark.parametrize(
    "reason",
    ["missing_variable", "levels", "unsupported", "design_unsupported", "design_invalid", "error"],
)
def test_a_row_that_cannot_run_is_a_major_fix(tmp_path, reason):
    ctx, run = run_with(tmp_path, result(row("E1", "computed"), row("E2", reason=reason)))
    (finding,) = dry_run_findings(run, ctx, index())
    assert (finding.id, finding.severity, finding.kind) == ("dry-run-E2", "MAJOR", "fix")
    assert finding.category == "reproducibility"
    assert finding.anchor == "Experiment E2: Second"
    assert "E2" in finding.issue and "mean_difference" in finding.issue and reason in finding.issue
    assert "synthetic" not in finding.issue
    assert major_fix(finding)


@pytest.mark.parametrize("reason", ["too_few_rows", "not_converged", "separation", "disclosure"])
def test_a_row_the_synthetic_copy_may_misjudge_is_a_minor_fix(tmp_path, reason):
    ctx, run = run_with(tmp_path, result(row("E1", reason=reason)))
    (finding,) = dry_run_findings(run, ctx, index())
    assert (finding.id, finding.severity, finding.kind) == ("dry-run-E1", "MINOR", "fix")
    assert reason in finding.issue
    assert "synthetic copy that keeps no relation between variables" in finding.issue
    assert "the real data may differ" in finding.issue


def test_no_request_when_the_setting_is_off(tmp_path):
    ctx, run = run_with(tmp_path, result(row("E1", reason="levels")), dry_run=False)
    assert dry_run_findings(run, ctx, index()) == []
    assert ctx.run_job_blocking.requests == []


def test_no_request_for_a_run_without_a_data_card(tmp_path):
    ctx, run = run_with(tmp_path, result(row("E1", reason="levels")), documents=WITH_CARD[:1])
    assert run.store.state.role != "analysis"
    assert dry_run_findings(run, ctx, index()) == []
    assert ctx.run_job_blocking.requests == []


@pytest.mark.parametrize(
    "answer",
    [
        result(status="failed_technical", error="timeout in poll"),
        PlatformError("Platform request POST /jobs failed: ConnectError"),
    ],
)
def test_a_dry_run_that_did_not_finish_leaves_one_minor_finding(tmp_path, answer):
    ctx, run = run_with(tmp_path, answer)
    (finding,) = dry_run_findings(run, ctx, index())
    assert (finding.id, finding.severity, finding.kind) == (
        "dry-run-unavailable",
        "MINOR",
        "needs_evidence",
    )
    assert not major_fix(finding)


def test_the_stored_index_of_a_plan_is_the_one_that_runs(tmp_path):
    ctx, run = run_with(tmp_path, result(row("E2", reason="levels")))
    run.store.write(3, "draft_plan.md", PLAN)
    run.store.write(3, "index.json", index().model_dump_json(by_alias=True))
    ((found),) = plan_dry_run(run, 3, "draft_plan.md")
    assert found.id == "dry-run-E2"
    assert ctx.run_job_blocking.requests[0].spec.experiments[1].experiment_id == "E2"


def test_a_major_dry_run_finding_routes_the_final_check_and_the_critics_to_a_revision(tmp_path):
    ctx, run = run_with(tmp_path, result(row("E1", reason="levels")))
    run.cfg.budget = TokenBudget(5_000_000, name="stage")  # room for a revision
    deterministic = dry_run_findings(run, ctx, index())
    final = AgentOutput(markdown="ok", findings=[])
    final.findings = merge_deterministic(final.findings, deterministic)
    options, forced = final_options(run, final)
    assert "REVISE" in options and "PRESENT" not in options and not forced
    clean = AgentOutput(markdown="ok", findings=[])
    critic_choices, _ = critic_options(run, clean, clean, False, deterministic)
    assert "REVISE" in critic_choices


def test_agent_rows_skip_the_registry_and_leave_a_note(tmp_path):
    agent = _experiment("E2", "## Experiment E2: Second") | {
        "family": None,
        "method": "A trajectory model",
        "metric": "slope",
    }
    mixed = ExperimentIndex.model_validate(
        index().model_dump(by_alias=True) | {"experiments": [index().experiments[0], agent]}
    )
    ctx, run = run_with(tmp_path, result(row("E1", "computed")))
    (note,) = dry_run_findings(run, ctx, mixed)
    (request,) = ctx.run_job_blocking.requests
    assert [e.experiment_id for e in request.spec.experiments] == ["E1"]
    assert note.id == "dry-run-agent-E2" and "calibration" in note.issue


def test_an_index_of_agent_rows_sends_no_job(tmp_path):
    agent = _experiment("E1", "## Experiment E1: Comparison") | {
        "family": None,
        "method": "A trajectory model",
        "metric": "slope",
    }
    only = ExperimentIndex.model_validate(
        index().model_dump(by_alias=True) | {"experiments": [agent]}
    )
    ctx, run = run_with(tmp_path, result())
    (note,) = dry_run_findings(run, ctx, only)
    assert ctx.run_job_blocking.requests == [] and note.id == "dry-run-agent-E1"
