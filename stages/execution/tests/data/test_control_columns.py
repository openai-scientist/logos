"""The negative controls the saved runs lost to ``levels``, reproduced.

60 of 137 controls gave no estimate. Each case had a numeric exposure and the control's family could
not read the control's column: a chi-square needs both columns as categories (the control was a
numeric rating, a nominal column or an ordered one), and a logistic regression kept for a continuous
control has no event level. The rule derives the family as it always did; choosing a family that
reads the column is the design stage's job, so these controls stay without an estimate and the
bundle records the gap (see ``test_control_gap``)."""

import numpy as np
import pandas as pd
import pytest
from logos_contract.artifacts import Summary, ValueLabel, Variable

from logos_execution.data.controls import negative_control_program
from logos_execution.data.results import program_result
from tests.data.builders import card, program, variable

N = 900


def _variable(name, position, type_, measure, values=()):
    return Variable(
        name=name,
        position=position,
        type=type_,
        measure=measure,
        measure_source="code",
        values=[ValueLabel(value=v) for v in values],
        summary=Summary(n_valid=1, n_missing=0),
    )


def table() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    return pd.DataFrame(
        {
            "hours": rng.normal(10, 3, N).round(2),
            "age": rng.normal(0, 1, N).round(3),
            "score": rng.normal(0, 1, N).round(3),
            "passed": rng.choice(["yes", "no"], N),
            "cups": rng.integers(0, 5, N).astype(float),
            "batch": rng.choice(["r1", "r2", "r3", "r4"], N),
            "joined": rng.choice(["no", "yes"], N),
            "grade": rng.choice(["low", "mid", "high"], N),
        }
    )


def card_of():
    return card(
        variable("hours", 0, "scale"),
        variable("age", 1, "scale"),
        variable("score", 2, "scale"),
        variable("passed", 3, "nominal", ("no", "yes")),
        _variable("cups", 4, "numeric", "ordinal", ("0", "1", "2", "3", "4")),
        variable("batch", 5, "nominal", ("r1", "r2", "r3", "r4")),
        variable("joined", 6, "nominal", ("no", "yes")),
        variable("grade", 7, "ordinal", ("low", "mid", "high")),
    )


LINEAR = program(
    "H1-main", outcome=["score"], exposure=["hours"], covariates=["age"], reference_level=None
)
LOGISTIC = program(
    "H1-main",
    family="logistic_regression",
    outcome=["passed"],
    exposure=["hours"],
    covariates=["age"],
    reference_level=None,
    event_level="yes",
)


def result_of(main, control):
    derived, _ = negative_control_program(main, control, card_of())
    return derived, program_result(derived, card_of(), table(), np.ones(N, dtype=bool), 1, 20)


@pytest.mark.parametrize("control", ["cups", "batch", "joined", "grade"])
def test_a_chi_square_of_a_numeric_exposure_gives_levels(control):
    # a numeric rating, a nominal column and an ordered column: the cause of 59 of the 60 cases
    derived, result = result_of(LINEAR, control)
    assert derived.family.value == "chi_square"
    assert result["estimate"] is None and result["not_computed"] == "levels"


def test_a_logistic_main_with_a_continuous_control_gives_levels():
    # the cause of the last case: the family is kept and the control has no event level
    derived, result = result_of(LOGISTIC, "score")
    assert derived.family.value == "logistic_regression" and derived.event_level is None
    assert result["estimate"] is None and result["not_computed"] == "levels"


def test_a_continuous_control_of_a_linear_main_computes():
    # positive control of the matcher: a control the family can read gives an estimate
    derived, result = result_of(LINEAR, "score")
    assert derived.family.value == "linear_regression"
    assert result["not_computed"] is None and result["estimate"]["p_value"] is not None
