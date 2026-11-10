"""A fork is compared with the main program by where its verdict places the effect against the
margin, not by the verdict word: trivial and equivalent both say the effect is smaller than the
margin, so neither not_robust nor adjustment_dependent is raised between them."""

from logos_contract.handoff import AnalysisPlan

from logos_execution import judging
from logos_execution.report.judge import depends_on_adjustment, verdict_moves
from tests.report import support as s


def plan_with_no_adjustment() -> AnalysisPlan:
    raw = s.plan_json()
    main = raw["hypotheses"][0]["program"]
    raw["robustness"]["H1"]["forks"].append(
        {
            "name": "no_adjustment",
            "change": "comparison",
            "program": {**main, "experiment_id": "H1-fork-no_adjustment", "covariates": []},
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
    for experiment_id, estimate in forks.items():
        key = experiment_id.replace("_", "-", 2)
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


def test_a_trivial_fork_of_an_equivalent_main_is_robust_and_a_supported_one_is_not(monkeypatch):
    # the margin of H1 is 0.5: the main interval and the trivial fork's both lie inside it
    plan = s.plan()
    alone, grade0 = judged(monkeypatch, results_of(s.EQUIVALENT), plan)
    trivial, got = judged(monkeypatch, results_of(s.EQUIVALENT, H1_fork_1=s.TRIVIAL), plan)
    assert alone["verdict"] == trivial["verdict"] == "equivalent"
    assert "not_robust" not in trivial["flags"]
    assert got["points"] == grade0["points"]
    assert trivial["next_step"] == alone["next_step"]
    # positive control: a fork that places the effect beyond the margin disagrees
    supported, got = judged(monkeypatch, results_of(s.EQUIVALENT, H1_fork_1=s.SUPPORTED), plan)
    assert "not_robust" in supported["flags"]
    assert got["points"] < grade0["points"]


def test_a_comparison_fork_inside_the_margin_with_the_planned_interval_does_not_count():
    # an equivalent main and a trivial comparison fork, each interval inside the margin 0.1112
    main = s.result("H1-main", "H1", s.estimate(0.0104, -0.0122, 0.0330, 0.4))
    inside = [("no_adjustment", s.result("f", "H1", s.estimate(-0.0723, -0.0915, -0.0531, 0.001)))]
    beyond = [("no_adjustment", s.result("f", "H1", s.estimate(-0.15, -0.19, -0.12, 0.001)))]
    assert not depends_on_adjustment(main, inside, 0.1112)
    assert depends_on_adjustment(main, inside)  # without a margin the move outside counts
    assert depends_on_adjustment(main, beyond, 0.1112)


def test_the_adjustment_flag_follows_the_margin_claim_through_the_judge(monkeypatch):
    plan = plan_with_no_adjustment()
    inside = s.estimate(-0.3, -0.45, -0.2, 0.001)
    verdict, _ = judged(monkeypatch, results_of(s.EQUIVALENT, H1_fork_no_adjustment=inside), plan)
    assert "adjustment_dependent" not in verdict["flags"]
    # positive control: a comparison set whose interval lies beyond the margin
    beyond = s.estimate(-0.8, -1.0, -0.6, 0.001)
    verdict, _ = judged(monkeypatch, results_of(s.EQUIVALENT, H1_fork_no_adjustment=beyond), plan)
    assert "adjustment_dependent" in verdict["flags"]


def test_a_comparison_verdict_on_the_other_side_of_the_margin_moves():
    assert verdict_moves("supported", [{"verdict": "contradicted"}])
    assert verdict_moves("inconclusive", [{"verdict": "equivalent"}])
    assert not verdict_moves("equivalent", [{"verdict": "trivial"}])


def test_a_fork_with_another_adjustment_set_raises_no_not_robust_but_adjustment_dependent(
    monkeypatch,
):
    # the fixture's first fork of H1 drops every covariate; the helper's keeps the planned set
    reduced = AnalysisPlan.model_validate(s.fixture_plan_json())
    verdict, got = judged(monkeypatch, results_of(s.EQUIVALENT, H1_fork_1=s.SUPPORTED), reduced)
    assert "not_robust" not in verdict["flags"]
    assert "adjustment_dependent" in verdict["flags"]
    _, alone = judged(monkeypatch, results_of(s.EQUIVALENT), reduced)
    assert got["points"] == alone["points"]
    # positive control: the same disagreeing fork on the planned set is not robust
    kept, _ = judged(monkeypatch, results_of(s.EQUIVALENT, H1_fork_1=s.SUPPORTED), s.plan())
    assert "not_robust" in kept["flags"]
