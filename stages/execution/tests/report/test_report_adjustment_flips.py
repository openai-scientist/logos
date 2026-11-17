"""A comparison adjustment set that places the effect elsewhere against the margin than the
planned set: the flag, its sentence with both estimates, one lost grade point, and a verdict that
stays as the table gave it. A set that moves the estimate and leaves the claim where it was is
stated in words and costs nothing."""

import re
from types import SimpleNamespace

import pytest
from logos_contract.handoff import AnalysisPlan

from logos_execution import judging
from logos_execution.report.grade import grade
from logos_execution.report.judge import (
    ADJUSTMENT_FLIPS,
    adjustment_flip_note,
    adjustment_move_note,
)
from logos_execution.report.render import _adjustment_lines
from tests.report import support as s

CAUSAL = re.compile(
    r"\b(causes?|caused|causing|because of|due to|leads? to|results? in|makes?|drives?)\b", re.I
)
WIDE = ["age", "site", "tenure"]


def plan_with(sesoi=None, **forks) -> AnalysisPlan:
    raw = s.plan_json()
    main = raw["hypotheses"][0]["program"]
    if sesoi is not None:
        main["sesoi"] = sesoi
        raw["hypotheses"][0]["decision_rule"]["sesoi"] = sesoi
    for name, covariates in (("no_adjustment", []), ("wide_adjustment", WIDE)):
        if name in forks:
            raw["robustness"]["H1"]["forks"].append(
                {
                    "name": name,
                    "change": "comparison",
                    "program": {
                        **main,
                        "experiment_id": f"H1-fork-{name}",
                        "covariates": covariates,
                    },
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


def baseline(monkeypatch):
    """The verdict and grade of H1 with no comparison fork at all."""
    return judged(monkeypatch, results_of(s.SUPPORTED), plan_with())


@pytest.mark.parametrize(
    "fork",
    [
        s.estimate(-0.4, -0.9, 0.1, 0.2),  # the other sign, across zero: inconclusive
        s.estimate(0.3, 0.1, 0.5, 0.01),  # the same sign, across the margin: inconclusive
    ],
)
def test_a_fork_that_moves_the_claim_flags_costs_a_point_and_keeps_the_verdict(monkeypatch, fork):
    verdict0, grade0 = baseline(monkeypatch)
    verdict, got = judged(
        monkeypatch, results_of(s.SUPPORTED, wide_adjustment=fork), plan_with(wide_adjustment=1)
    )
    assert ADJUSTMENT_FLIPS in verdict["flags"] and "adjustment_dependent" in verdict["flags"]
    assert verdict["verdict"] == verdict0["verdict"] == "supported"
    assert verdict["next_step"] == verdict0["next_step"]
    assert got["points"] == grade0["points"] - 1
    note = verdict["adjustment_note"]
    assert got["reasons"][-1] == note
    assert "0.8, interval [0.6, 1]" in note
    assert f"{fork['value']:.4g}, interval [{fork['ci_low']:.4g}, {fork['ci_high']:.4g}]" in note
    assert "age, site, tenure" in note and "wide_adjustment" in note
    assert "The planned result may not hold" in note and "measured before" in note
    assert "0.8, interval [0.6, 1] (95% CI), above the margin of 0.5." in note
    assert "it places the effect elsewhere than the planned set" in note
    assert ("the other sign" in note) == (fork["value"] < 0)
    assert not CAUSAL.search(note) and chr(0x2014) not in note


def test_a_fork_further_out_on_the_same_side_states_the_move_and_costs_nothing(monkeypatch):
    verdict0, grade0 = baseline(monkeypatch)
    further = s.estimate(1.5, 1.2, 1.8, 0.001)  # outside the interval 0.6 to 1.0, still beyond
    verdict, got = judged(
        monkeypatch, results_of(s.SUPPORTED, wide_adjustment=further), plan_with(wide_adjustment=1)
    )
    assert ADJUSTMENT_FLIPS not in verdict["flags"] and "adjustment_dependent" in verdict["flags"]
    assert got["points"] == grade0["points"] and verdict["verdict"] == verdict0["verdict"]
    note = verdict["adjustment_note"]
    assert "the estimate moves from 0.8 to 1.5 and stays above the margin of 0.5" in note
    assert "costs no grade point" in note and "may not hold" not in note
    assert note not in got["reasons"]


def test_the_live_numbers_move_the_estimate_and_keep_the_claim(monkeypatch):
    # a log odds ratio of 0.3617 [0.3439, 0.3796] against a margin of 0.2565, and the wide set at
    # 0.3388 [0.3199, 0.3576]: the point leaves the narrow planned interval, both lie beyond
    plan = plan_with(sesoi=0.2565, wide_adjustment=1)
    planned = s.estimate(0.3617, 0.3439, 0.3796, 1e-30)
    wide = s.estimate(0.3388, 0.3199, 0.3576, 1e-30)
    _, grade0 = judged(monkeypatch, results_of(planned), plan_with(sesoi=0.2565))
    verdict, got = judged(monkeypatch, results_of(planned, wide_adjustment=wide), plan)
    assert verdict["verdict"] == "supported"
    assert ADJUSTMENT_FLIPS not in verdict["flags"]
    assert got["points"] == grade0["points"]
    note = verdict["adjustment_note"]
    assert "the estimate moves from 0.3617 to 0.3388 and stays above the margin of 0.2565" in note
    assert "0.3388, interval [0.3199, 0.3576]" in note and "costs no grade point" in note
    # positive control: a wide set whose interval crosses the margin moves the claim
    crossing = s.estimate(0.27, 0.24, 0.30, 1e-20)
    verdict, got = judged(monkeypatch, results_of(planned, wide_adjustment=crossing), plan)
    assert ADJUSTMENT_FLIPS in verdict["flags"]
    assert got["points"] == grade0["points"] - 1
    assert "may not hold" in verdict["adjustment_note"]


def test_a_fork_inside_the_planned_interval_changes_nothing(monkeypatch):
    verdict0, grade0 = baseline(monkeypatch)
    inside = s.estimate(0.7, 0.5, 0.9, 0.001)
    verdict, got = judged(
        monkeypatch, results_of(s.SUPPORTED, wide_adjustment=inside), plan_with(wide_adjustment=1)
    )
    assert verdict["flags"] == verdict0["flags"] and "adjustment_note" not in verdict
    assert got == grade0


def test_a_flip_that_keeps_both_intervals_inside_the_margin_costs_no_point(monkeypatch):
    # the margin of H1 is 0.5; the planned interval and the fork's both lie inside it, on
    # opposite signs and apart, so both sets say the difference is smaller than the margin
    plan = plan_with(wide_adjustment=1)
    inside = s.estimate(-0.3, -0.45, -0.2, 0.001)
    no_fork, grade0 = judged(monkeypatch, results_of(s.EQUIVALENT), plan_with())
    verdict, got = judged(monkeypatch, results_of(s.EQUIVALENT, wide_adjustment=inside), plan)
    assert ADJUSTMENT_FLIPS not in verdict["flags"] and "adjustment_note" not in verdict
    assert "adjustment_dependent" not in verdict["flags"]
    assert got["points"] == grade0["points"]
    assert not any("inconsistent" in r for r in got["reasons"])
    # positive control: the same planned set against a fork whose interval crosses the margin
    crossing = s.estimate(-0.4, -0.7, -0.1, 0.01)
    verdict, got = judged(monkeypatch, results_of(s.EQUIVALENT, wide_adjustment=crossing), plan)
    assert ADJUSTMENT_FLIPS in verdict["flags"]
    assert got["points"] == grade0["points"] - 1
    assert no_fork["verdict"] == "equivalent"


def test_a_flag_of_the_old_kind_alone_costs_no_point(monkeypatch):
    # the fork reaches another verdict (trivial) while its estimate stays inside the interval
    verdict0, grade0 = baseline(monkeypatch)
    inside = s.estimate(0.62, 0.55, 0.99, 0.001)
    fork = results_of(s.SUPPORTED, no_adjustment=inside)
    fork["H1-fork-no_adjustment"]["estimate"] = {**inside, "p_value": 0.9}
    verdict, got = judged(monkeypatch, fork, plan_with(no_adjustment=1))
    assert "adjustment_dependent" in verdict["flags"] and ADJUSTMENT_FLIPS not in verdict["flags"]
    assert got["points"] == grade0["points"]
    assert grade("supported", ["adjustment_dependent"], False, False)["points"] == 4
    assert grade("supported", [ADJUSTMENT_FLIPS], False, False)["points"] == 3


def test_the_saved_h5_numbers_give_the_flag_and_the_no_adjustment_set_does_not(monkeypatch):
    plan = plan_with(no_adjustment=1, wide_adjustment=1)
    main = s.estimate(-1.158379549, -1.728720482, -0.5880386159, 6.9e-05)
    results = results_of(
        main,
        no_adjustment=s.estimate(-1.161574501, -1.731737781, -0.5914112206, 6.6e-05),
        wide_adjustment=s.estimate(2.116640973, 1.71975651, 2.513525436, 2.6e-25),
    )
    verdict, _ = judged(monkeypatch, results, plan)
    assert ADJUSTMENT_FLIPS in verdict["flags"]
    note = verdict["adjustment_note"]
    assert "-1.158, interval [-1.729, -0.588]" in note
    assert "2.117, interval [1.72, 2.514]" in note and "the other sign" in note
    assert "no_adjustment" not in note


def test_no_note_without_a_planned_estimate_or_a_comparison_fork():
    plan = plan_with(wide_adjustment=1)
    far = s.estimate(5.0, 4.0, 6.0, 0.001)
    across = s.estimate(-0.4, -0.9, 0.1, 0.2)
    for note in (adjustment_flip_note, adjustment_move_note):
        assert note(plan, "H1", results_of(None, wide_adjustment=far)) is None
        assert note(plan_with(), "H1", results_of(s.SUPPORTED)) is None
        assert note(plan, "H9", results_of(s.SUPPORTED)) is None
    # positive control: the same forks against a planned estimate speak, each in its own note
    assert adjustment_move_note(plan, "H1", results_of(s.SUPPORTED, wide_adjustment=far))
    assert adjustment_flip_note(plan, "H1", results_of(s.SUPPORTED, wide_adjustment=across))
    assert adjustment_flip_note(plan, "H1", results_of(s.SUPPORTED, wide_adjustment=far)) is None


def test_the_report_states_the_sentence_and_the_record_does_not_carry_the_flag(monkeypatch):
    plan = plan_with(wide_adjustment=1)
    fork = s.estimate(-0.4, -0.9, 0.1, 0.2)
    results = results_of(s.SUPPORTED, wide_adjustment=fork)
    verdict, _ = judged(monkeypatch, results, plan)
    bundle = SimpleNamespace(
        verdicts=[verdict],
        robustness=[{**results["H1-fork-wide_adjustment"], "kind": "fork"}],
    )
    item = next(h for h in plan.hypotheses if h["id"] == "H1")
    text = "\n".join(_adjustment_lines(item, results["H1-main"], plan, bundle))
    assert verdict["adjustment_note"] in text
    quiet = SimpleNamespace(
        verdicts=[{**verdict, "adjustment_note": None}], robustness=bundle.robustness
    )
    assert "may not hold" not in "\n".join(_adjustment_lines(item, results["H1-main"], plan, quiet))
