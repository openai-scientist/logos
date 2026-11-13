import pytest
from logos_contract.handoff import AnalysisPlan

from logos_execution import judging
from logos_execution.report.judge import timing_withheld
from tests.report import support as s

FORK_ID = "H1-fork-timing_unconfirmed_set"
UNCONFIRMED = {"timing_unconfirmed": ["tenure", "income"]}


@pytest.fixture(autouse=True)
def _fit_snapshot(monkeypatch):
    fit = s.snapshot()
    assert not fit.findings and not fit.pair_fitness
    monkeypatch.setattr(judging, "snapshot_of", lambda _ws: fit)


def plan_with(entry):
    raw = s.plan_json()
    main = next(h for h in raw["hypotheses"] if h["id"] == "H1")["program"]
    fork = {
        "name": "timing_unconfirmed_set",
        "change": "adds the unconfirmed columns",
        "comparison": "unconfirmed_timing",
        "program": {**main, "experiment_id": FORK_ID},
    }
    raw["robustness"] = {"H1": {**entry, "forks": [fork]}}
    return AnalysisPlan.model_validate(raw)


def judged(monkeypatch, plan, wide, main=s.SUPPORTED):
    results = {
        "H1-main": s.result("H1-main", "H1", main),
        "H2-main": s.result("H2-main", "H2", None),
        "H3-main": s.result("H3-main", "H3", None),
    }
    if wide is not None:
        results[FORK_ID] = s.result(FORK_ID, "H1", wide, kind="fork")
    stored = {}
    monkeypatch.setattr(judging, "plan_of", lambda _ws: plan)
    monkeypatch.setattr(judging.handoff, "all_results", lambda _ws: results)
    monkeypatch.setattr(judging, "put", lambda _ws, name, value: stored.update({name: value}))
    judging.judge_results(None)
    return next(v for v in stored["verdicts"] if v["experiment_id"] == "H1-main"), stored


def test_a_supported_claim_that_the_unconfirmed_columns_change_is_withheld(monkeypatch):
    verdict, stored = judged(monkeypatch, plan_with(UNCONFIRMED), s.INCONCLUSIVE)
    # the verdict stays the one of the locked table; the claim is withheld
    assert verdict["verdict"] == "supported" and "planned_verdict" not in verdict
    assert verdict["timing_withheld"] == "inconclusive"
    reason = verdict["timing_withheld_reason"]
    assert "tenure, income" in reason
    assert "not confirmed" in reason and "reaches another verdict" in reason
    assert "supported stands and its claim is withheld as inconclusive" in reason
    assert verdict["next_step"] != "write_paper"
    # the grade carries the unconfirmed-label point only once
    assert stored["grades"]["H1-main"]["grade"] != "A"


def test_the_weaker_word_is_the_one_of_the_fork_and_an_opposite_claim_becomes_inconclusive(
    monkeypatch,
):
    verdict, _ = judged(monkeypatch, plan_with(UNCONFIRMED), s.TRIVIAL)
    assert verdict["timing_withheld"] == "trivial"
    verdict, _ = judged(monkeypatch, plan_with(UNCONFIRMED), s.CONTRADICTED)
    assert verdict["timing_withheld"] == "inconclusive"
    assert verdict["verdict"] == "supported"


def test_equal_verdicts_are_unchanged(monkeypatch):
    verdict, _ = judged(monkeypatch, plan_with(UNCONFIRMED), s.SUPPORTED)
    assert verdict["verdict"] == "supported"
    assert "timing_withheld" not in verdict and "timing_withheld_reason" not in verdict


def test_a_plan_without_unconfirmed_columns_does_not_trigger_the_rule(monkeypatch):
    # positive control: the same results withhold the verdict once the plan names the columns
    confirmed, _ = judged(monkeypatch, plan_with({"timing_confirmed": True}), s.INCONCLUSIVE)
    assert "timing_withheld" not in confirmed
    named, _ = judged(monkeypatch, plan_with(UNCONFIRMED), s.INCONCLUSIVE)
    assert named["timing_withheld"] == "inconclusive"


def test_a_fork_without_an_estimate_says_nothing(monkeypatch):
    verdict, _ = judged(monkeypatch, plan_with(UNCONFIRMED), None)
    assert verdict["verdict"] == "supported"
    verdict, _ = judged(monkeypatch, plan_with(UNCONFIRMED), None, main=s.INCONCLUSIVE)
    assert verdict["verdict"] == "inconclusive"


def test_only_a_supported_verdict_is_withheld():
    plan = plan_with(UNCONFIRMED)
    fork = {"experiment_id": FORK_ID, "verdict": "supported"}
    other = {"hypothesis_id": "H1", "verdict": "inconclusive"}
    assert timing_withheld(plan, other, [fork]) is None


COLUMN_FORK_ID = "H1-fork-timing_tenure"


def plan_with_column_fork(kind="unconfirmed_timing_column"):
    """The main program holds ``tenure`` (a mediator the dictionary labels before); the fork takes
    it out."""
    raw = s.plan_json()
    main = next(h for h in raw["hypotheses"] if h["id"] == "H1")["program"]
    fork = {
        "name": "timing_tenure",
        "change": "tenure taken out of the planned set",
        "comparison": kind,
        "column": "tenure",
        "program": {**main, "experiment_id": COLUMN_FORK_ID, "covariates": []},
    }
    raw["robustness"] = {"H1": {"timing_confirmed": False, "forks": [fork]}}
    return AnalysisPlan.model_validate(raw)


def judged_column(monkeypatch, plan, fork_estimate):
    results = {
        "H1-main": s.result("H1-main", "H1", s.EQUIVALENT),
        "H2-main": s.result("H2-main", "H2", None),
        "H3-main": s.result("H3-main", "H3", None),
        COLUMN_FORK_ID: s.result(COLUMN_FORK_ID, "H1", fork_estimate, kind="fork"),
    }
    stored = {}
    monkeypatch.setattr(judging, "plan_of", lambda _ws: plan)
    monkeypatch.setattr(judging.handoff, "all_results", lambda _ws: results)
    monkeypatch.setattr(judging, "put", lambda _ws, name, value: stored.update({name: value}))
    judging.judge_results(None)
    return next(v for v in stored["verdicts"] if v["experiment_id"] == "H1-main")


def test_an_equivalent_verdict_that_the_column_fork_changes_is_withheld(monkeypatch):
    verdict = judged_column(monkeypatch, plan_with_column_fork(), s.SUPPORTED)
    assert verdict["verdict"] == "equivalent"
    assert verdict["timing_withheld"] == "inconclusive"
    reason = verdict["timing_withheld_reason"]
    assert "tenure" in reason
    assert "equivalent stands and its claim is withheld as inconclusive" in reason
    # the column is in the planned set and the fork takes it out: the reason says "adjusting for
    # it" for neither direction
    assert "adjusting for it" not in reason


def test_a_fork_that_puts_the_effect_inside_the_margin_agrees_with_equivalent(monkeypatch):
    # trivial differs from zero, yet places the effect inside the margin as equivalent does
    trivial = judged_column(monkeypatch, plan_with_column_fork(), s.TRIVIAL)
    assert trivial["verdict"] == "equivalent"
    assert "timing_withheld_reason" not in trivial
    # positive control: a fork whose interval crosses the margin withholds the same verdict
    crossing = judged_column(monkeypatch, plan_with_column_fork(), s.INCONCLUSIVE)
    assert crossing["timing_withheld"] == "inconclusive"
    assert crossing["verdict"] == "equivalent"


def test_an_equivalent_verdict_that_the_timing_fork_agrees_with_is_not_withheld(monkeypatch):
    # positive control: the same plan withholds once the fork reaches another verdict
    agreeing = judged_column(monkeypatch, plan_with_column_fork(), s.EQUIVALENT)
    assert agreeing["verdict"] == "equivalent"
    assert "timing_withheld_reason" not in agreeing
    assert "timing_withheld" in judged_column(monkeypatch, plan_with_column_fork(), s.SUPPORTED)
    silent = judged_column(monkeypatch, plan_with_column_fork(), None)
    assert silent["verdict"] == "equivalent"


def test_an_equivalent_verdict_is_withheld_by_the_fork_that_adds_the_unconfirmed_columns(
    monkeypatch,
):
    verdict, _ = judged(monkeypatch, plan_with(UNCONFIRMED), s.SUPPORTED, main=s.EQUIVALENT)
    assert verdict["verdict"] == "equivalent" and verdict["timing_withheld"] == "inconclusive"
    assert "tenure, income" in verdict["timing_withheld_reason"]


def test_a_comparison_fork_of_another_kind_withholds_nothing(monkeypatch):
    plan = plan_with_column_fork(kind="adjustment_set")
    assert "timing_withheld" not in judged_column(monkeypatch, plan, s.SUPPORTED)
