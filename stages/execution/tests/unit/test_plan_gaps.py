"""The gaps a plan was locked with reach the evidence bundle, so the result carries them."""

from types import SimpleNamespace

from logos_execution.report.bundle import _plan_gaps


def test_each_gap_of_the_plan_is_an_entry_of_the_bundle():
    plan = SimpleNamespace(
        open_gaps=[
            {
                "kind": "review_finding_open",
                "field": "plan.hypotheses",
                "text": "the estimand differs",
            },
            {"kind": "robustness_not_done", "field": "robustness", "text": "no fork was made"},
        ]
    )
    found = _plan_gaps(plan)
    assert [(e["kind"], e["gap_kind"], e["field"]) for e in found] == [
        ("plan_gap", "review_finding_open", "plan.hypotheses"),
        ("plan_gap", "robustness_not_done", "robustness"),
    ]
    assert found[0]["text"] == "the estimand differs"


def test_a_plan_with_no_gap_adds_nothing():
    assert _plan_gaps(SimpleNamespace(open_gaps=[])) == []
