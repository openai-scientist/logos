"""A negative control that gives no estimate is a gap in the bundle and a line in the student
report; the grade is the one of a result with a control that found no association, which is the
grade of a result with no control."""

import pytest

from logos_execution import handoff, programs
from logos_execution.report.student import student_report_md
from logos_execution.workspace import plan_of
from tests.support import world


def finished(folder, monkeypatch=None, lose=False):
    """The bundle of a world run to the end. With ``lose`` the control program is the chi-square
    that the rule derives for a control that is not a count or a scale; with a numeric exposure
    it gives ``levels``, as in the saved runs."""
    if lose:
        real = programs.negative_control_program

        def old_rule(main, variable, card):
            derived, derivation = real(main, variable, card)
            return derived.model_copy(update={"family": "chi_square", "covariates": []}), derivation

        monkeypatch.setattr(programs, "negative_control_program", old_rule)
    ctx, ws = world.prepared(world.build(folder))
    assert world.call(ctx, ws, "request_unseal")["ok"]
    return handoff.build_bundle(ws), plan_of(ws)


def gaps(bundle):
    return [e for e in bundle.robustness if e.get("kind") == "negative_control_gap"]


def test_a_control_with_no_estimate_is_a_gap_a_line_and_the_same_grade(
    tmp_path_factory, monkeypatch
):
    clean, plan = finished(tmp_path_factory.mktemp("clean"))
    assert not gaps(clean)
    assert "- Negative control: p value" in student_report_md(clean, plan, [])
    refused, plan = finished(tmp_path_factory.mktemp("lost"), monkeypatch, lose=True)
    (gap,) = gaps(refused)
    assert gap["hypothesis_id"] == "H1" and gap["variable"] == "w" and gap["reason"] == "levels"
    text = student_report_md(refused, plan, [])
    assert "- Negative control: not computed (levels)." in text
    assert refused.grade == clean.grade


@pytest.mark.parametrize("reason", ["levels", "not_converged"])
def test_a_control_that_ran_and_failed_names_its_reason(reason):
    from logos_execution.report.bundle import _control_gaps

    class Plan:
        hypotheses = [{"id": "H1"}]
        robustness = {"H1": {"negative_control": {"variable": "w"}}}

    failed = {"kind": "negative_control", "hypothesis_id": "H1", "estimate": None}
    (gap,) = _control_gaps(Plan, {"H1-nc": {**failed, "not_computed": reason}})
    assert gap["reason"] == reason
    # positive control: a control with an estimate is no gap
    assert _control_gaps(Plan, {"H1-nc": {**failed, "estimate": {"p_value": 0.5}}}) == []
