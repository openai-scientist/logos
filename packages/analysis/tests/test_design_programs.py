"""The programs a Design workspace hands on for a comparison of two groups run in the registry and
give the number the plan says: two sides of a threshold made one 0/1 group by ``at_least``, two
sets of levels by ``binarize``, the risk difference standardized over the analysed rows by the
logistic regression's average marginal effect (with no covariate, the crude difference)."""

import numpy as np
import pandas as pd
import pytest
from logos_contract.artifacts import Transform

from logos_analysis.frame import build_analysis
from logos_analysis.registry import estimate
from tests.helpers import N_ROWS, experiment, make_card, survey


@pytest.fixture
def frame():
    return survey()


@pytest.fixture
def card():
    return make_card("0" * 64)


def _run(frame, card, **row):
    analysis = build_analysis(frame, card, experiment(**row), np.ones(N_ROWS, dtype=bool), seed=1)
    return analysis, estimate(analysis)


def test_a_threshold_comparison_of_shares_gives_the_crude_risk_difference(frame, card):
    analysis, found = _run(
        frame,
        card,
        family="logistic_regression",
        metric="standardized_risk_difference",
        outcome=["liked"],
        event_level="yes",
        exposure=["design_group"],
        reference_level="0",
        transforms=[Transform(kind="at_least", variables=["age"], into="design_group", cut=40.0)],
    )
    rows = analysis.frame
    yes = rows["liked"] == "yes"
    high = rows["design_group"] == 1
    crude = yes[high].mean() - yes[~high].mean()
    assert found.metric == "standardized_risk_difference"
    assert found.value == pytest.approx(crude, abs=1e-6)
    assert found.ci_low < found.value < found.ci_high


def test_two_sets_of_levels_compare_their_shares(frame, card):
    analysis, found = _run(
        frame,
        card,
        family="two_proportion",
        outcome=["liked"],
        event_level="yes",
        exposure=["design_group"],
        reference_level="0",
        transforms=[
            Transform(
                kind="binarize",
                variables=["group"],
                into="design_group",
                levels=["b"],
                against=["a"],
            )
        ],
    )
    table = pd.DataFrame({"g": frame["group"], "yes": frame["liked"] == "yes"})
    crude = table[table.g == "b"].yes.mean() - table[table.g == "a"].yes.mean()
    assert found.value == pytest.approx(crude, abs=1e-9)


def test_an_adjusted_comparison_of_shares_is_standardized_over_the_covariates(frame, card):
    _, adjusted = _run(
        frame,
        card,
        family="logistic_regression",
        metric="standardized_risk_difference",
        outcome=["liked"],
        event_level="yes",
        exposure=["design_group"],
        reference_level="0",
        covariates=["age"],
        transforms=[
            Transform(
                kind="binarize",
                variables=["group"],
                into="design_group",
                levels=["b"],
                against=["a"],
            )
        ],
    )
    assert adjusted.metric == "standardized_risk_difference"
    # the outcome's dependence on the group is about 0.2 (survey()): the standardized difference
    # sits near it and its interval holds it
    assert adjusted.ci_low < 0.2 < adjusted.ci_high


def test_two_groups_with_rows_between_them_leave_those_rows_out(frame, card):
    """Aged 50 or more against under 30: the rows from 30 to 50 belong to neither group, so the
    program leaves them empty (a ratio by a zero divisor) and the complete cases drop them."""
    from logos_contract.artifacts import RowFilter
    from logos_design.model import Groups
    from logos_design.model import RowFilter as Filter
    from logos_design.parts import group_exposure

    found = group_exposure(
        Groups(
            a=[Filter(column="age", op=">=", value=50)],
            b=[Filter(column="age", op="<", value=30)],
            a_label="Older",
            b_label="Younger",
        )
    )
    assert found is not None
    analysis, estimate_found = _run(
        frame,
        card,
        family="logistic_regression",
        metric="standardized_risk_difference",
        outcome=["liked"],
        event_level="yes",
        exposure=[found["exposure"]],
        reference_level=found["reference"],
        transforms=[Transform(**t) for t in found["transforms"]],
        population=[RowFilter(**f) for f in found["population"]],
    )
    age = pd.to_numeric(frame["age"])
    yes = frame["liked"] == "yes"
    older, younger = age >= 50, age < 30
    assert len(analysis.frame) == int((older | younger).sum())
    crude = yes[older].mean() - yes[younger].mean()
    assert estimate_found.value == pytest.approx(crude, abs=1e-6)
