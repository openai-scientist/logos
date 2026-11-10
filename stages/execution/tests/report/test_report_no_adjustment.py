"""The comparison fork that takes every covariate out shows the confounding the planned set
removes: it keeps the adjustment_dependent flag but never costs a grade point, neither as
adjustment_flips nor as an inconsistent fork with the other sign."""

from logos_contract.handoff import AnalysisPlan

from logos_execution import judging
from logos_execution.report.judge import (
    ADJUSTMENT_FLIPS,
    adjustment_flip_note,
    fork_verdict,
    other_sign_forks,
)
from tests.report import support as s

NARROW = s.estimate(0.1, -0.4, 0.4, 0.5)  # inside the margin of 0.5


def plan_with(*names: str) -> AnalysisPlan:
    raw = s.plan_json()
    main = raw["hypotheses"][0]["program"]
    for name in names:
        raw["robustness"]["H1"]["forks"].append(
            {
                "name": name,
                "change": "comparison",
                "program": {**main, "experiment_id": f"H1-fork-{name}", "covariates": []},
                "comparison": "adjustment_set",
            }
        )
    return AnalysisPlan.model_validate(raw)


def results_of(main, **forks):
    found = {
        "H1-main": s.result("H1-main", "H1", main),
        "H2-main": s.result("H2-main", "H2", None),
        "H3-main": s.result("H3-main", "H3", None),
    }
    for name, estimate in forks.items():
        key = f"H1-fork-{name}"
        found[key] = s.result(key, "H1", estimate, kind="fork")
    return found


def judged(monkeypatch, results, plan):
    stored = {}
    monkeypatch.setattr(judging, "plan_of", lambda _ws: plan)
    monkeypatch.setattr(judging, "snapshot_of", lambda _ws: s.snapshot())
    monkeypatch.setattr(judging.handoff, "all_results", lambda _ws: results)
    monkeypatch.setattr(judging, "put", lambda _ws, name, value: stored.update({name: value}))
    judging.judge_results(None)
    h1 = next(v for v in stored["verdicts"] if v["experiment_id"] == "H1-main")
    return h1, stored["grades"]["H1-main"]


def test_a_no_adjustment_fork_outside_the_interval_keeps_dependent_and_costs_no_point(monkeypatch):
    far = s.estimate(-0.4, -0.9, 0.1, 0.2)  # the other sign, outside the planned 0.6 to 1.0
    _, grade0 = judged(monkeypatch, results_of(s.SUPPORTED), plan_with())
    verdict, got = judged(
        monkeypatch, results_of(s.SUPPORTED, no_adjustment=far), plan_with("no_adjustment")
    )
    assert "adjustment_dependent" in verdict["flags"]
    assert ADJUSTMENT_FLIPS not in verdict["flags"] and "adjustment_note" not in verdict
    assert got["points"] == grade0["points"]
    assert not any(r.startswith("inconsistent") for r in got["reasons"])
    # positive control: the same estimate in another comparison fork flags and costs a point
    verdict, got = judged(
        monkeypatch, results_of(s.SUPPORTED, wide_adjustment=far), plan_with("wide_adjustment")
    )
    assert ADJUSTMENT_FLIPS in verdict["flags"]
    assert got["points"] == grade0["points"] - 1


def test_a_no_adjustment_fork_with_the_other_sign_inside_the_interval_costs_no_point(monkeypatch):
    other = s.estimate(-0.05, -0.6, 0.5, 0.5)  # its interval reaches past the margin
    _, grade0 = judged(monkeypatch, results_of(NARROW), plan_with())
    _, got = judged(
        monkeypatch, results_of(NARROW, no_adjustment=other), plan_with("no_adjustment")
    )
    assert got["points"] == grade0["points"]
    assert not any(r.startswith("inconsistent") for r in got["reasons"])
    # positive control: another comparison fork with the same estimate is inconsistent
    _, got = judged(
        monkeypatch, results_of(NARROW, wide_adjustment=other), plan_with("wide_adjustment")
    )
    assert any(r.startswith("inconsistent") and "wide_adjustment" in r for r in got["reasons"])


def test_the_note_and_the_other_sign_list_leave_out_only_no_adjustment():
    far = s.estimate(-0.4, -0.9, 0.1, 0.2)
    plan = plan_with("no_adjustment", "wide_adjustment")
    both = results_of(s.SUPPORTED, no_adjustment=far, wide_adjustment=far)
    assert other_sign_forks(plan, "H1", both) == ["wide_adjustment"]
    note = adjustment_flip_note(plan, "H1", both)
    assert "wide_adjustment" in note and "no_adjustment" not in note
    alone = results_of(s.SUPPORTED, no_adjustment=far)
    assert other_sign_forks(plan, "H1", alone) == []
    assert adjustment_flip_note(plan, "H1", alone) is None


def test_a_result_judged_without_holm_gives_the_plain_reason_and_a_fork_of_the_family_holm():
    result = s.result("H1-main", "H1", NARROW)
    alone = fork_verdict(plan_with(), result, gate="none")
    assert alone["reason"] == "judged by its own p value, with no Holm adjustment"
    assert "Holm across the family" in fork_verdict(plan_with(), result, gate="open")["reason"]
