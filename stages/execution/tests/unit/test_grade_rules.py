from logos_contract.artifacts.hypothesis import Construct

from logos_execution.grade_rules import grade
from tests import builders as b


def test_a_sealed_adjusted_robust_clean_test_is_a():
    assert grade(b.experiment(), b.hypothesis(), [], True) == ("A", [])


def test_an_unadjusted_causal_exploratory_fragile_claim_is_d():
    result, reasons = grade(
        b.experiment(covariates=[]),
        b.hypothesis(claim_type="causal"),
        ["not_robust"],
        False,
    )
    assert result == "D"
    assert reasons == [
        "exploratory: not a confirmatory test",
        "causal claim without adjustment",
        "not robust: the conclusion changes across sensitivity variants",
    ]


def test_a_causal_claim_names_the_confounders_it_misses():
    result, reasons = grade(
        b.experiment(covariates=["age"]),
        b.hypothesis(claim_type="causal", confounders=["age", "sex"]),
        [],
        True,
    )
    assert result == "C"
    assert reasons == ["causal claim without adjustment: sex"]


def test_an_exploratory_role_in_a_confirmatory_run_loses_one_point():
    result, reasons = grade(b.experiment(role="exploratory"), b.hypothesis(), [], True)
    assert result == "B"
    assert reasons == ["exploratory: not a confirmatory test"]


def test_an_exploratory_role_in_an_exploratory_run_loses_one_point_once():
    assert grade(b.experiment(role="exploratory"), b.hypothesis(), [], False)[0] == "B"


def test_a_proxy_outcome_loses_one_point():
    hypothesis = b.hypothesis(constructs=[Construct(concept="x", variable="y", fit="proxy")])
    result, reasons = grade(b.experiment(outcome=["y"]), hypothesis, [], True)
    assert result == "B"
    assert reasons == ["the outcome is measured by a proxy"]


def test_a_bad_diagnostic_loses_one_point():
    assert grade(b.experiment(), b.hypothesis(), ["bad_diagnostic"], True) == (
        "B",
        ["a model diagnostic is bad"],
    )


def test_a_missing_sesoi_is_a_reason_without_a_deduction():
    assert grade(b.experiment(), b.hypothesis(), ["no_sesoi"], True) == (
        "A",
        ["no smallest effect of interest declared"],
    )


def test_a_row_without_its_hypothesis_is_graded_on_the_run_and_flags():
    assert grade(b.experiment(), None, ["bad_diagnostic"], True)[0] == "B"


def test_agent_code_loses_one_point_because_its_robustness_was_not_checked():
    experiment = b.experiment()
    plain = grade(experiment, b.hypothesis(), [], True)
    agent = grade(experiment, b.hypothesis(), [], True, agent_code=True)
    assert plain == ("A", [])
    assert agent == ("B", ["robustness not checked for agent code"])
