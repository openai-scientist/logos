"""The execution engine end to end through the HTTP app, a FakePlatform and scripted job results."""

import hashlib
import json
from contextlib import asynccontextmanager

import pytest
from logos_contract import (
    EVIDENCE_RECORDS,
    EXECUTION_RESULTS,
    EXECUTION_RUN,
    HYPOTHESIS_HYPOTHESES,
    EvidenceRecords,
    JobResult,
)
from logos_contract.artifacts import (
    DATASET_DATA_CARD,
    EXPERIMENT_DESIGN_EXPERIMENT_INDEX,
    ExecutionRun,
)
from logos_engine.testing import EngineHarness, FakeLLMFactory
from logos_engine.testing.fake_llm import tool_reply

from logos_execution.engine import build_spec
from tests import builders as b
from tests.fakes import JobScript

SEAL_ID = "seal-1"


def index_bytes(experiments=None) -> bytes:
    experiments = experiments or [
        b.experiment("E1"),
        b.experiment("E2", role="secondary", hypothesis_ids=["H2"]),
    ]
    index = {
        "schema": EXPERIMENT_DESIGN_EXPERIMENT_INDEX,
        "plan_sha256": "p" * 64,
        "experiments": [e.model_dump(mode="json") for e in experiments],
    }
    return json.dumps(index).encode()


def hypotheses_bytes() -> bytes:
    hyps = [b.hypothesis("H1", "> 0"), b.hypothesis("H2", "!= 0")]
    return json.dumps({"hypotheses": [h.model_dump(mode="json") for h in hyps]}).encode()


def seal(index: bytes, **over) -> dict:
    return {
        "seal_id": SEAL_ID,
        "research_run_id": "rr-1",
        "plan_sha256": "p" * 64,
        "spec_sha256": hashlib.sha256(index).hexdigest(),
        "case_version": 1,
        "dataset_version_id": "dv-1",
        "snapshot_sha256": "s" * 64,
        "card_sha256": "c" * 64,
        "split_mask_sha256": None,
        "confirmatory": True,
        "created_at": "2026-10-25T00:00:00Z",
        **over,
    }


def done(*rows) -> JobResult:
    return JobResult(status="done", rows=list(rows), runner_version="r-1")


def failed(error="timeout in poll") -> JobResult:
    return JobResult(status="failed_technical", error=error, runner_version="r-1")


async def start(h, *, params, index=None, design=None, **extra):
    index = index_bytes() if index is None else index
    card = b.card(design).model_dump_json().encode()
    refs = [
        h.platform.add_input(EXPERIMENT_DESIGN_EXPERIMENT_INDEX, index, "in-index"),
        {**h.platform.add_input(DATASET_DATA_CARD, card, "in-card"), "primary": False},
        {
            **h.platform.add_input(HYPOTHESIS_HYPOTHESES, hypotheses_bytes(), "in-hyp"),
            "primary": False,
        },
    ]
    return await h.create("auto", inputs={"artifacts": refs, "params": params}, **extra)


def published(h, schema_id):
    return [c for m, c in h.platform.artifacts.values() if m.schema_id == schema_id][-1]


async def finish(h, run_id):
    await h.wait_phase(run_id, "published")
    await h.wait_delivered(run_id)


def run_of(h) -> ExecutionRun:
    return ExecutionRun.model_validate_json(published(h, EXECUTION_RUN))


def records_of(h) -> EvidenceRecords:
    return EvidenceRecords.model_validate_json(published(h, EVIDENCE_RECORDS))


def sealed_params(index=None, **over):
    return {"seal": seal(index_bytes() if index is None else index, **over)}


@asynccontextmanager
async def engine(tmp_path, results, **kwargs):
    """A started harness whose Platform answers job calls from ``results``, and the job script."""
    h = EngineHarness(build_spec(), tmp_path / "runs", **kwargs)
    jobs = JobScript(h.platform, results)
    async with h:
        yield h, jobs


async def test_a_sealed_run_publishes_judged_rows_and_a_results_table(tmp_path):
    results = [
        b.row("E1", b.estimate(0.5, 0.3, 0.7, 0.001), negative_control=b.control()),
        b.row("E2", b.estimate(0.5, 0.3, 0.7, 0.001), fallback="not_converged"),
    ]
    async with engine(tmp_path, [done(*results)]) as (h, jobs):
        await finish(h, await start(h, params=sealed_params()))
    run = run_of(h)
    assert run.seal_id == SEAL_ID and run.confirmatory and run.attempts == 1
    assert [(r.experiment_id, r.verdict) for r in run.rows] == [
        ("E1", "supported"),
        ("E2", "supported"),
    ]
    assert run.rows[1].flags == ["fallback_used"]
    assert run.gaps == []
    table = published(h, EXECUTION_RESULTS).decode()
    assert "| E1 | primary | mean_difference |" in table
    assert "supported (p_and_direction)" in table
    request = jobs.requests[0]
    assert request.kind == "execute" and request.seal_id == SEAL_ID
    assert request.snapshot_sha256 == "s" * 64 and request.dataset_version_id == "dv-1"
    assert request.limits.negative_control_k == 20 and request.limits.min_residual_df == 10
    assert request.spec_sha256 == hashlib.sha256(index_bytes()).hexdigest()


async def test_the_negative_control_seed_is_the_same_for_the_same_seal(tmp_path):
    seeds = []
    for name in ("a", "b"):
        async with engine(tmp_path / name, [done(b.row("E1"))]) as (h, jobs):
            await finish(h, await start(h, params=sealed_params()))
        seeds.append(jobs.requests[0].seed)
    assert seeds[0] == seeds[1]


async def test_a_technical_failure_is_tried_again_as_a_new_job(tmp_path):
    second = done(b.row("E1", negative_control=b.control()), b.row("E2"))
    async with engine(tmp_path, [failed(), second]) as (h, jobs):
        await finish(h, await start(h, params=sealed_params()))
        events = h.platform.of_type("execution.job_attempt")
    run = run_of(h)
    assert len(jobs.requests) == 2 and run.attempts == 2
    assert run.gaps == [] and run.rows[0].verdict == "supported"
    assert len(events) == 2


async def test_every_row_is_not_tested_after_the_last_failed_attempt(tmp_path):
    async with engine(
        tmp_path, [failed(), failed("ValueError in execute")], settings={"job_attempts": 2}
    ) as (h, jobs):
        await finish(h, await start(h, params=sealed_params()))
    run = run_of(h)
    assert len(jobs.requests) == 2 and run.attempts == 2
    assert [(r.verdict, r.reason) for r in run.rows] == [("not_tested", "no_result")] * 2
    assert len(run.gaps) == 1 and "2 attempt" in run.gaps[0] and "ValueError" in run.gaps[0]


async def test_a_row_the_runner_could_not_compute_is_not_tested(tmp_path):
    async with engine(tmp_path, [done(b.row("E1"), b.not_computed("E2", "disclosure"))]) as (
        h,
        jobs,
    ):
        await finish(h, await start(h, params=sealed_params()))
    run = run_of(h)
    assert [r.verdict for r in run.rows] == ["supported", "not_tested"]
    assert run.rows[1].result.reason == "disclosure"


async def test_a_changed_snapshot_is_kept_as_a_gap(tmp_path):
    changed = JobResult(status="snapshot_changed", runner_version="r-1")
    async with engine(tmp_path, [changed]) as (h, jobs):
        await finish(h, await start(h, params=sealed_params()))
    run = run_of(h)
    assert all(r.verdict == "not_tested" for r in run.rows)
    assert any("snapshot" in g for g in run.gaps)


async def test_primary_rows_are_adjusted_by_holm_in_the_published_run(tmp_path):
    raw = index_bytes([b.experiment("E1"), b.experiment("E2")])
    rows = [
        b.row("E1", b.estimate(0.5, 0.3, 0.7, 0.03)),
        b.row("E2", b.estimate(0.5, 0.3, 0.7, 0.04)),
    ]
    async with engine(tmp_path, [done(*rows)]) as (h, jobs):
        await finish(h, await start(h, params=sealed_params(raw), index=raw))
    run = run_of(h)
    assert [r.p_adjusted for r in run.rows] == pytest.approx([0.06, 0.06])
    assert [r.verdict for r in run.rows] == ["insufficient", "insufficient"]


async def test_a_run_without_a_seal_queues_no_job_and_records_a_gap(tmp_path):
    async with engine(tmp_path, []) as (h, jobs):
        await finish(h, await start(h, params={}))
    run = run_of(h)
    assert jobs.requests == [] and run.rows == [] and run.attempts == 0
    assert run.seal_id == "" and not run.confirmatory
    assert run.gaps == ["prepare: no sealed spec; nothing was run"]


async def test_an_index_that_the_seal_does_not_name_fails_the_run(tmp_path):
    async with engine(tmp_path, []) as (h, jobs):
        run_id = await start(h, params=sealed_params(b"another index"))
        state = await h.wait_phase(run_id, "failed")
    assert jobs.requests == []
    assert state["failure"]["code"] == "SEAL_MISMATCH"


async def test_a_malformed_seal_fails_the_run(tmp_path):
    async with engine(tmp_path, []) as (h, jobs):
        run_id = await start(h, params={"seal": {"seal_id": "x"}})
        state = await h.wait_phase(run_id, "failed")
    assert jobs.requests == []
    assert state["failure"]["code"] == "SEAL_INVALID"


async def test_a_runner_split_that_differs_from_the_seal_makes_every_row_not_tested(tmp_path):
    result = done(b.row("E1"), b.row("E2")).model_copy(update={"split_mask_sha256": "b" * 64})
    async with engine(tmp_path, [result]) as (h, jobs):
        params = sealed_params(split_mask_sha256="a" * 64)
        await finish(h, await start(h, params=params))
    run = run_of(h)
    assert [(r.verdict, r.reason) for r in run.rows] == [("not_tested", "split_mismatch")] * 2
    assert any("split" in g for g in run.gaps)


async def test_a_matching_runner_split_is_judged_normally(tmp_path):
    result = done(b.row("E1"), b.row("E2")).model_copy(update={"split_mask_sha256": "a" * 64})
    async with engine(tmp_path, [result]) as (h, jobs):
        await finish(h, await start(h, params=sealed_params(split_mask_sha256="a" * 64)))
    assert [r.verdict for r in run_of(h).rows] == ["supported", "supported"]


async def test_an_incomplete_negative_control_is_kept_as_a_gap(tmp_path):
    rows = [b.row("E1", negative_control=b.control(k=3, n_significant=3)), b.row("E2")]
    async with engine(tmp_path, [done(*rows)]) as (h, jobs):
        await finish(h, await start(h, params=sealed_params()))
    run = run_of(h)
    assert run.rows[0].verdict == "supported"
    assert run.gaps == ["judge: E1 negative control incomplete"]


async def test_the_engine_waits_longer_than_the_time_it_gives_the_runner(tmp_path, monkeypatch):
    waits = []
    from logos_engine import context

    original = context.run_job

    async def spy(*args, timeout_seconds, **kwargs):
        waits.append(timeout_seconds)
        return await original(*args, timeout_seconds=timeout_seconds, **kwargs)

    monkeypatch.setattr(context, "run_job", spy)
    timeout, margin = 900, 123
    settings = {"job_timeout_seconds": timeout, "job_wait_margin_seconds": margin}
    async with engine(tmp_path, [done(b.row("E1"), b.row("E2"))], settings=settings) as (h, jobs):
        await finish(h, await start(h, params=sealed_params()))
    assert jobs.requests[0].limits.max_seconds == timeout
    assert waits == [timeout + margin]


async def test_a_card_with_a_design_gives_a_survey_run_and_a_survey_line(tmp_path):
    design = {"weight": "x", "cluster": "y"}
    async with engine(tmp_path, [done(b.row("E1"), b.row("E2"))]) as (h, jobs):
        await finish(h, await start(h, params=sealed_params(), design=design))
    assert run_of(h).sampling == "survey"
    table = published(h, EXECUTION_RESULTS).decode()
    assert (
        "Sampling: survey design (weight x, cluster y); "
        "estimates and intervals follow the design.\n"
    ) in table
    assert table.index("Sampling:") < table.index("| Analysis |")
    assert jobs.requests[0].card.design.weight == "x"


async def test_a_card_without_a_design_gives_a_simple_random_run_and_line(tmp_path):
    async with engine(tmp_path, [done(b.row("E1"), b.row("E2"))]) as (h, jobs):
        await finish(h, await start(h, params=sealed_params()))
    assert run_of(h).sampling == "simple_random"
    table = published(h, EXECUTION_RESULTS).decode()
    assert (
        "Sampling: simple random sample assumed; the data card records no survey design.\n"
    ) in table


async def test_a_row_with_an_unsupported_design_is_not_tested_with_its_reason(tmp_path):
    rows = [b.row("E1"), b.not_computed("E2", "design_unsupported")]
    async with engine(tmp_path, [done(*rows)]) as (h, jobs):
        await finish(h, await start(h, params=sealed_params(), design={"weight": "x"}))
    run = run_of(h)
    assert run.rows[1].verdict == "not_tested"
    assert run.rows[1].result.reason == "design_unsupported"
    table = published(h, EXECUTION_RESULTS).decode()
    assert "| not_tested (not_computed: design_unsupported) |" in table


async def test_a_sealed_run_publishes_one_graded_record_per_row(tmp_path):
    async with engine(tmp_path, [done(b.row("E1"), b.row("E2"))]) as (h, jobs):
        await finish(h, await start(h, params=sealed_params()))
    out = records_of(h)
    run = run_of(h)
    assert json.loads(published(h, EVIDENCE_RECORDS))["schema"] == EVIDENCE_RECORDS
    assert len(out.records) == len(run.rows) == 2
    assert all(r.grade in "ABCD" for r in out.records)
    first = out.records[0]
    assert first.record_id == f"{out.engine_run_id}/E1" and first.seal_id == SEAL_ID
    assert first.snapshot_sha256 == "s" * 64 and first.runner_version == "r-1"
    [attempt] = out.attempts
    assert attempt.status == "done" and attempt.record_ids == [r.record_id for r in out.records]


async def test_a_run_without_a_seal_publishes_empty_records(tmp_path):
    async with engine(tmp_path, []) as (h, jobs):
        await finish(h, await start(h, params={}))
    out = records_of(h)
    assert out.records == [] and out.attempts == []


async def test_every_failed_attempt_is_kept_with_its_error(tmp_path):
    async with engine(tmp_path, [failed(), failed(), failed()]) as (h, jobs):
        await finish(h, await start(h, params=sealed_params()))
    out = records_of(h)
    assert out.records and {r.verdict for r in out.records} == {"not_tested"}
    assert all(a.record_ids == [] for a in out.attempts)
    assert [a.status for a in out.attempts] == ["failed"] * 3
    assert [a.reason for a in out.attempts] == ["timeout in poll"] * 3
    assert [a.number for a in out.attempts] == [1, 2, 3]


async def test_a_not_tested_row_is_still_a_record(tmp_path):
    async with engine(tmp_path, [done(b.row("E1"), b.not_computed("E2", "disclosure"))]) as (h, _):
        await finish(h, await start(h, params=sealed_params()))
    out = records_of(h)
    second = out.records[1]
    assert second.verdict == "not_tested" and second.estimate is None
    assert second.grade in "ABCD"


async def test_the_results_table_shows_the_grade(tmp_path):
    async with engine(tmp_path, [done(b.row("E1"), b.row("E2"))]) as (h, jobs):
        await finish(h, await start(h, params=sealed_params()))
    lines = published(h, EXECUTION_RESULTS).decode().splitlines()
    header = next(line for line in lines if line.startswith("| Analysis"))
    assert header.endswith("| Flags | Grade |")
    grades = {r.analysis_id: r.grade for r in records_of(h).records}
    row = next(line for line in lines if line.startswith("| E1 |"))
    assert row.endswith(f"| {grades['E1']} |")


async def test_the_records_carry_the_round_of_the_request(tmp_path):
    async with engine(tmp_path, [done(b.row("E1"), b.row("E2"))]) as (h, jobs):
        await finish(h, await start(h, params=sealed_params(), round=2))
    out = records_of(h)
    assert out.records and all(r.round == 2 for r in out.records)


async def test_a_failed_job_suggests_a_rerun(tmp_path):
    async with engine(tmp_path, [failed(), failed(), failed()]) as (h, jobs):
        await finish(h, await start(h, params=sealed_params()))
    step = records_of(h).next_step
    assert (step.suggestion, step.action) == ("rerun", "rerun")


async def test_a_clean_run_suggests_to_proceed(tmp_path):
    async with engine(tmp_path, [done(b.row("E1"), b.row("E2"))]) as (h, jobs):
        await finish(h, await start(h, params=sealed_params()))
    step = records_of(h).next_step
    assert (step.suggestion, step.action) == ("proceed", "accept")


AGENT_CODE = "def analyze(frame):\n    return {}\n"
AGENT_SHA = hashlib.sha256(AGENT_CODE.encode()).hexdigest()


def agent_index() -> bytes:
    return index_bytes([b.experiment("E1", family=None, method="a mean contrast", metric="m")])


def agent_llm(*, submit=True) -> FakeLLMFactory:
    turns = [
        tool_reply(("write_analysis", {"code": AGENT_CODE})),
        tool_reply(("run_on_synthetic", {})),
    ]
    if submit:
        turns.append(tool_reply(("submit", {})))
    return FakeLLMFactory(tool_replies={"stage": turns})


def trial(value, p, control=None) -> JobResult:
    return done(
        b.row("E1", b.estimate(value, value - 0.2, value + 0.2, p), negative_control=control)
    )


def calibration_jobs(planted_p=0.001) -> list[JobResult]:
    """The agent's own trial, then the planted, reversed and null calibration trials."""
    return [
        trial(0.01, 0.9),
        trial(0.5, planted_p),
        trial(-0.5, 0.001),
        trial(0.0, 0.8, b.control(20, 1)),
    ]


EXECUTED = done(
    b.row(
        "E1",
        b.estimate(0.5, 0.3, 0.7, 0.001),
        negative_control=b.control(),
        computed_by="sealed_agent_code",
    )
)


async def test_an_agent_row_is_coded_calibrated_sealed_and_run_with_its_bundle(tmp_path):
    index = agent_index()
    async with engine(tmp_path, [*calibration_jobs(), EXECUTED], client_factory=agent_llm()) as (
        h,
        jobs,
    ):
        await finish(h, await start(h, params=sealed_params(index), index=index))
    assert [r.kind for r in jobs.requests] == ["agent_trial"] * 4 + ["execute"]
    assert [r.plant.direction if r.plant else None for r in jobs.requests[:4]] == [None, 1, -1, 0]
    assert all(r.bundles[0].sha256 == AGENT_SHA for r in jobs.requests)
    assert [e.experiment_id for e in jobs.requests[1].spec.experiments] == ["E1"]
    assert [d["sha256"] for d in jobs.seals[0]["bundles"]] == [AGENT_SHA]
    assert jobs.seals[0]["calibrations"][0]["passed"] is True
    assert "code" not in jobs.seals[0]["bundles"][0]
    [rec] = records_of(h).records
    assert rec.computed_by == "sealed_agent_code" and rec.family is None
    assert (rec.verdict, rec.grade) == ("supported", "B")
    assert "robustness not checked for agent code" in rec.grade_reasons
    assert rec.bundle_sha256 == AGENT_SHA
    table = published(h, EXECUTION_RESULTS).decode()
    assert "| E1 | primary | agent code |" in table
    assert "## Calibration" in table and "- E1: passed" in table


async def test_a_bundle_that_fails_calibration_is_not_sealed_and_its_row_is_not_tested(tmp_path):
    index = agent_index()
    async with engine(
        tmp_path, [*calibration_jobs(planted_p=0.9), EXECUTED], client_factory=agent_llm()
    ) as (h, jobs):
        await finish(h, await start(h, params=sealed_params(index), index=index))
    assert jobs.seals == [] and jobs.requests[-1].bundles == []
    [row] = run_of(h).rows
    assert (row.verdict, row.result.reason) == ("not_tested", "calibration_failed")
    assert any("E1 has no sealed code (calibration_failed)" in g for g in run_of(h).gaps)
    assert "- E1: failed" in published(h, EXECUTION_RESULTS).decode()


async def test_an_agent_that_never_submits_leaves_its_row_without_code(tmp_path):
    index = agent_index()
    async with engine(
        tmp_path,
        [trial(0.01, 0.9), EXECUTED],
        client_factory=agent_llm(submit=False),
        settings={"code_max_turns": 3},
    ) as (h, jobs):
        await finish(h, await start(h, params=sealed_params(index), index=index))
    assert jobs.seals == [] and [r.kind for r in jobs.requests] == ["agent_trial", "execute"]
    [row] = run_of(h).rows
    assert (row.verdict, row.result.reason) == ("not_tested", "unsupported")


async def test_a_refused_bundle_seal_fails_the_run_with_the_platform_code(tmp_path):
    index = agent_index()
    h = EngineHarness(build_spec(), tmp_path / "runs", client_factory=agent_llm())
    jobs = JobScript(
        h.platform, calibration_jobs(), seal_status=409, seal_code="BUNDLE_AFTER_EXECUTE"
    )
    async with h:
        run_id = await start(h, params=sealed_params(index), index=index)
        state = await h.wait_phase(run_id, "failed")
    assert state["failure"]["code"] == "BUNDLE_AFTER_EXECUTE"
    assert [r.kind for r in jobs.requests] == ["agent_trial"] * 4


async def test_a_run_without_an_agent_row_queues_no_trial_and_seals_nothing(tmp_path):
    async with engine(tmp_path, [done(b.row("E1"), b.row("E2"))]) as (h, jobs):
        await finish(h, await start(h, params=sealed_params()))
    assert [r.kind for r in jobs.requests] == ["execute"] and jobs.seals == []
    assert jobs.requests[0].bundles == []
