import pytest
from logos_contract.handoff import AnalysisPlan

from logos_execution import judging
from logos_execution.report.judge import timing_withheld
from tests.report import support as s

FORK_ID = "H1-fork-timing_unconfirmed_set"
UNCONFIRMED = {"timing_unconfirmed": ["tenure", "income"]}


@pytest.fixture(autouse=True)
def _fit_snapshot(monkeypatch):
    fit = s.snapshot().model_copy(update={"fitness": "fit", "fitness_reasons": []})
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


def test_a_supported_verdict_that_the_unconfirmed_columns_change_is_withheld(monkeypatch):
    verdict, stored = judged(monkeypatch, plan_with(UNCONFIRMED), s.INCONCLUSIVE)
    assert verdict["planned_verdict"] == "supported"
    assert verdict["verdict"] == "inconclusive"
    assert "tenure, income" in verdict["timing_withheld_reason"]
    assert "not confirmed" in verdict["statement"] and "changes the verdict" in verdict["statement"]
    assert verdict["next_step"] != "write_paper"
    # the grade sees the withheld verdict, and carries the unconfirmed-label point only once
    assert stored["grades"]["H1-main"]["grade"] != "A"


def test_the_weaker_word_is_the_one_of_the_fork_and_an_opposite_claim_becomes_inconclusive(
    monkeypatch,
):
    verdict, _ = judged(monkeypatch, plan_with(UNCONFIRMED), s.TRIVIAL)
    assert verdict["verdict"] == "trivial"
    verdict, _ = judged(monkeypatch, plan_with(UNCONFIRMED), s.CONTRADICTED)
    assert verdict["verdict"] == "inconclusive"


def test_equal_verdicts_are_unchanged(monkeypatch):
    verdict, _ = judged(monkeypatch, plan_with(UNCONFIRMED), s.SUPPORTED)
    assert verdict["verdict"] == "supported"
    assert "planned_verdict" not in verdict and "timing_withheld_reason" not in verdict


def test_a_plan_without_unconfirmed_columns_does_not_trigger_the_rule(monkeypatch):
    # positive control: the same results withhold the verdict once the plan names the columns
    confirmed, _ = judged(monkeypatch, plan_with({"timing_confirmed": True}), s.INCONCLUSIVE)
    assert confirmed["verdict"] == "supported"
    named, _ = judged(monkeypatch, plan_with(UNCONFIRMED), s.INCONCLUSIVE)
    assert named["verdict"] == "inconclusive"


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
