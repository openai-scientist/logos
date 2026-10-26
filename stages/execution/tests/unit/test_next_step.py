from logos_execution.next_step import suggest
from tests import builders as b


def not_tested(record_id, reason="not_computed", **over):
    return b.record(record_id, verdict="not_tested", reason=reason, **over)


def test_a_failed_job_suggests_a_rerun():
    step = suggest([not_tested("R1", "no_result")], job_failed=True)
    assert (step.suggestion, step.action, step.target_stage_key) == ("rerun", "rerun", None)
    assert step.rule == "the job failed on every attempt" and step.record_ids == []


def test_a_primary_that_was_not_computed_sends_back_to_the_plan():
    reasons = ("not_computed", "no_result", "split_mismatch", "negative_control_failed")
    for reason in (*reasons, "no_hypothesis"):
        step = suggest([b.record("R1"), not_tested("R2", reason)], job_failed=False)
        assert (step.suggestion, step.action) == ("refine", "send_back")
        assert step.target_stage_key == "experiment_design"
        assert step.rule == "the plan could not run as written" and step.record_ids == ["R2"]


def test_a_declared_fallback_is_not_a_reason_to_refine_the_plan():
    rec = b.record("R1", deviations=["fallback: not_converged"])
    step = suggest([rec], job_failed=False)
    assert step.suggestion == "proceed" and step.record_ids == ["R1"]


def test_a_not_supported_primary_suggests_a_pivot():
    step = suggest([b.record("R1", verdict="not_supported"), b.record("R2")], job_failed=False)
    assert (step.suggestion, step.action, step.target_stage_key) == (
        "pivot",
        "send_back",
        "hypothesis",
    )
    assert step.rule == "a primary hypothesis is not supported" and step.record_ids == ["R1"]


def test_an_imprecise_insufficient_primary_is_underpowered():
    rec = b.record("R1", verdict="insufficient", sesoi=0.2, ci_low=0.0, ci_high=0.5)
    step = suggest([rec], job_failed=False)
    assert (step.suggestion, step.action, step.target_stage_key) == ("underpowered", "accept", None)
    assert step.rule == (
        "a primary result is too imprecise to decide; close as not enough, or add data"
    )
    assert step.record_ids == ["R1"]


def test_a_precise_insufficient_primary_proceeds():
    rec = b.record("R1", verdict="insufficient", sesoi=0.2, ci_low=0.0, ci_high=0.4)
    assert suggest([rec], job_failed=False).suggestion == "proceed"


def test_an_insufficient_primary_without_a_sesoi_proceeds():
    rec = b.record("R1", verdict="insufficient", sesoi=None, ci_low=-9.0, ci_high=9.0)
    assert suggest([rec], job_failed=False).suggestion == "proceed"


def test_every_primary_with_a_verdict_proceeds():
    records = [b.record("R1"), b.record("R2"), b.record("R3", role="secondary")]
    step = suggest(records, job_failed=False)
    assert (step.suggestion, step.action, step.target_stage_key) == ("proceed", "accept", None)
    assert step.rule == "every primary result has a verdict"
    assert step.record_ids == ["R1", "R2"]


def test_the_first_matching_rule_wins():
    records = [b.record("R1", verdict="not_supported"), not_tested("R2")]
    step = suggest(records, job_failed=False)
    assert step.suggestion == "refine" and step.record_ids == ["R2"]


def test_a_secondary_that_was_not_computed_is_ignored():
    step = suggest([b.record("R1"), not_tested("R2", role="secondary")], job_failed=False)
    assert step.suggestion == "proceed"


def test_no_primary_rows_proceed():
    step = suggest([], job_failed=False)
    assert step.suggestion == "proceed" and step.record_ids == []
