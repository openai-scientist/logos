from logos_contract.handoff import Fitness, SplitKind

from logos_dataset.data.fitness import fitness
from logos_dataset.data.split import SplitDecision

OK = SplitDecision(kind=SplitKind.three_way, fractions={}, sizes={}, required_n=786, reason="ok")
FEW = SplitDecision(
    kind=SplitKind.none,
    fractions={},
    sizes={},
    required_n=786,
    reason="too few",
    code="too_few_rows",
)


def qmap(**coverage):
    return [
        {"kind": "exposure", "coverage": coverage.get("exposure", "exact"), "column": "e"},
        {"kind": "outcome", "coverage": coverage.get("outcome", "exact"), "column": "o"},
        {"kind": "covariate", "coverage": coverage.get("covariate", "exact"), "column": "c"},
    ]


def test_fit():
    assert fitness(qmap(), {}, [], OK) == (Fitness.fit, [], [])


def test_not_fit_on_exposure_gap_or_few_rows():
    verdict, _, rules = fitness(qmap(exposure="gap"), {}, [], OK)
    assert verdict == Fitness.not_fit and rules == ["exposure_or_outcome_gap"]
    verdict, reasons, rules = fitness(qmap(), {}, [], FEW)
    assert verdict == Fitness.not_fit and rules == ["too_few_rows"] and reasons == ["too few"]


def test_limits_one_reason_each():
    attrs = {"measurement": "self_report", "design": "cross_section", "sampling": "self_selected"}
    verdict, reasons, rules = fitness(
        qmap(outcome="proxy", covariate="gap"), attrs, [{"column": "o"}], OK
    )
    assert verdict == Fitness.fit_with_limits
    assert len(reasons) == 6 == len(rules)
    assert reasons[:3] == ["self-reported answers", "one cross-section", "self-selected sample"]


def test_plan_requirement_off_question_columns_is_no_limit():
    assert fitness(qmap(), {}, [{"column": "other"}], OK)[0] == Fitness.fit
