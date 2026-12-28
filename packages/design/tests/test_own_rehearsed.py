"""What the way to the lock reads of the methods written for one study."""

from types import SimpleNamespace

import pytest

from logos_design.model import OwnMethod
from logos_design.own import rehearsed

CODE = "def estimate(rows, y, group, adjust_for):\n    return 0.0, 1.0, None\n"


def _plan(status, *, beside):
    way = OwnMethod(
        id="hc3", kind="estimator", label="Straight lines", learns=False, code=CODE,
        why="Another shape of the columns held equal.", beside=beside,
    )  # fmt: skip
    return SimpleNamespace(
        matrix=[], decisions=SimpleNamespace(own_methods=[way]),
        dry_run=status and SimpleNamespace(status=status),
    )  # fmt: skip


@pytest.mark.parametrize("beside", [False, True])
def test_an_estimator_that_passed_its_rehearsal_does_not_hold_the_plan(beside):
    """Live, a way run beside the main one kept two plans from the lock after a rehearsal that
    passed, until the agent dropped the check."""
    assert rehearsed(_plan("passed", beside=beside)) is True
    assert rehearsed(_plan("failed", beside=beside)) is False
    assert rehearsed(_plan(None, beside=beside)) is False


def test_a_way_that_misses_as_it_should_lets_a_study_go_on_without_its_main_number():
    from logos_design import fill
    from logos_design.check import report
    from logos_design.runfn import source
    from tests.fixtures import gpa_data, gpa_decisions, gpa_question

    way = OwnMethod(id="hc3", kind="estimator", label="Straight lines", learns=False, code=CODE,
                    why="Another shape of the columns held equal.", beside=True)  # fmt: skip
    p = fill(gpa_question(), gpa_data(), gpa_decisions(own_methods=[way])).protocol

    def after(missed, **more):
        found = {"no_difference": {"draws": 200, "missed": missed, "half_width": 0.1}, **more}
        said = {"finite": False, "method": "Not computed: an adjusted column tells the outcome",
                "calibration": {"own:hc3": found}}  # fmt: skip
        return report(p, {"rows": 900, "estimate": said}, None, run_source=source(p), sent={},
                      attempt=1)  # fmt: skip

    fair = after(0.05, planted_recovered=0.4)
    assert fair.status == "passed" and not any(x.blocking for x in fair.problems)
    (missing,) = [x.message for x in fair.problems if x.code == "MAIN_NOT_COMPUTED"]
    (ways,) = [x.message for x in fair.problems if x.code == "WAYS_TRIED"]
    assert "main number is not computed" in missing
    assert "(hc3): left out the right answer in 5% of tries, its range reaches 0.1" in ways
    assert "found 0.40 of the added difference" in ways
    wrong = after(0.4)
    assert wrong.status == "failed"
    assert any("no cure" in x.message for x in wrong.problems)
