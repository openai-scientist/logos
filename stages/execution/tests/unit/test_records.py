from logos_contract.artifacts.execution import ExecutionRun, JudgedRow

from logos_execution import records
from tests import builders as b


def judged(experiment_id="E1", result=None, **over) -> JudgedRow:
    fields = {
        "experiment_id": experiment_id,
        "hypothesis_ids": ["H1"],
        "role": "primary",
        "verdict": "supported",
        "reason": "p_and_direction",
        "result": result or b.row(experiment_id),
    }
    return JudgedRow.model_validate({**fields, **over})


def run_of(*rows: JudgedRow, confirmatory=True) -> ExecutionRun:
    return ExecutionRun(
        seal_id="seal-1",
        spec_sha256="s" * 64,
        confirmatory=confirmatory,
        rows=list(rows),
        attempts=1,
    )


def build(rows, history, experiments=None, round=1, confirmatory=True, hypothesis=None):
    return records.build(
        "run-1",
        run_of(*rows, confirmatory=confirmatory),
        experiments or [b.experiment("E1"), b.experiment("E2")],
        [hypothesis or b.hypothesis("H1")],
        history,
        "n" * 64,
        "r-1",
        round,
    )


DONE = {"status": "done", "error": None}


def test_each_row_becomes_one_record_with_its_numbers():
    est = b.estimate(0.5, 0.3, 0.7, 0.01)
    row = judged("E1", b.row("E1", est), p_adjusted=0.02)
    out = build([row], [DONE])
    [rec] = out.records
    assert out.engine_run_id == "run-1" and rec.record_id == "run-1/E1"
    assert rec.analysis_id == "E1" and rec.hypothesis_ids == ["H1"] and rec.role == "primary"
    assert (rec.metric, rec.estimate, rec.ci_low, rec.ci_high) == ("mean_difference", 0.5, 0.3, 0.7)
    assert (rec.n, rec.p, rec.p_adj, rec.sesoi) == (100, 0.01, 0.02, 0.2)
    assert (rec.verdict, rec.reason, rec.confirmatory) == ("supported", "p_and_direction", True)
    assert rec.seal_id == "seal-1" and rec.spec_sha256 == "s" * 64
    assert rec.snapshot_sha256 == "n" * 64 and rec.runner_version == "r-1"
    assert rec.grade == "A" and rec.deviations == []


def test_a_fallback_is_a_deviation():
    row = judged("E1", b.row("E1", fallback="not_converged"), flags=["fallback_used"])
    [rec] = build([row], [DONE]).records
    assert rec.deviations == ["fallback: not_converged"]


def test_a_failed_then_done_job_gives_two_attempts_and_the_done_one_names_the_records():
    history = [{"status": "failed_technical", "error": "timeout in poll"}, DONE]
    out = build([judged("E1"), judged("E2")], history)
    first, second = out.attempts
    assert (first.attempt_id, first.number, first.status) == ("run-1/job-1", 1, "failed")
    assert first.reason == "timeout in poll" and first.record_ids == []
    assert (second.attempt_id, second.number, second.status) == ("run-1/job-2", 2, "done")
    assert second.record_ids == ["run-1/E1", "run-1/E2"]


def test_a_snapshot_change_is_a_failed_attempt():
    out = build([judged("E1")], [{"status": "snapshot_changed", "error": None}])
    [attempt] = out.attempts
    assert attempt.status == "failed" and attempt.reason == "snapshot_changed"
    assert [r.record_id for r in out.records] == ["run-1/E1"] and attempt.record_ids == []


def test_a_snapshot_change_sends_the_plan_back_rather_than_running_again():
    row = judged("E1", verdict="not_tested", reason="no_result")
    out = build([row], [{"status": "snapshot_changed", "error": None}])
    assert (out.next_step.suggestion, out.next_step.target_stage_key) == (
        "refine",
        "experiment_design",
    )


def test_a_row_that_was_not_computed_is_still_a_record():
    row = judged(
        "E1", b.not_computed("E1"), verdict="not_tested", reason="not_computed", role="primary"
    )
    out = build([row], [{"status": "not_computed", "error": None}])
    [rec] = out.records
    assert rec.verdict == "not_tested" and rec.estimate is None
    assert (rec.grade, rec.grade_reasons) == ("D", ["not tested: there is no result to grade"])
    assert out.attempts[0].status == "done" and out.attempts[0].record_ids == ["run-1/E1"]


def test_every_record_carries_the_round_and_the_output_a_next_step():
    out = build([judged("E1"), judged("E2")], [DONE], round=3)
    assert [r.round for r in out.records] == [3, 3]
    assert out.next_step.suggestion == "proceed"
    assert out.next_step.record_ids == ["run-1/E1", "run-1/E2"]


def test_a_history_without_a_finished_attempt_suggests_a_rerun():
    out = build([judged("E1")], [{"status": "failed_technical", "error": "boom"}])
    assert out.next_step.suggestion == "rerun"


def _with_p(p):
    return judged("E1", b.row("E1", b.estimate(p=p)))


def test_a_confirmatory_record_on_new_rows_carries_the_e_value_of_its_p():
    [rec] = build([_with_p(0.04)], [DONE]).records
    assert rec.e_value == 0.5 * 0.04**-0.5


def test_a_record_on_rows_used_before_has_no_e_value():
    [rec] = build([_with_p(0.04)], [DONE], confirmatory=False).records
    assert rec.e_value is None


def test_a_record_with_p_zero_has_no_e_value():
    [zero] = build([_with_p(0.0)], [DONE]).records
    assert zero.e_value is None


def test_the_claim_key_names_exposure_outcome_and_direction():
    h = b.hypothesis("H1", "!= 0", exposure="Sleep Hours", outcome="Grade")
    [rec] = build([judged("E1")], [DONE], hypothesis=h).records
    assert rec.claim_key == "sleep hours|grade|!=0"
    h = b.hypothesis(
        "H1", "> 0", variables={"exposure": ["b", "a"], "outcome": ["y"]}, exposure="ignored"
    )
    [rec] = build([judged("E1")], [DONE], hypothesis=h).records
    assert rec.claim_key == "a+b|y|>0"


def test_a_hypothesis_without_a_named_side_gives_no_claim_key():
    [rec] = build([judged("E1")], [DONE]).records
    assert rec.claim_key is None
