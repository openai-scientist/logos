import numpy as np
import pandas as pd
import pytest
from logos_analysis.program import prepare

from logos_execution.judging import _contrast
from tests.data.builders import card, program, survey, survey_card, variable


def analysed(frame, card_, **changes):
    found = prepare(program(**changes), card_, frame, 1)
    assert not isinstance(found, str), found
    return found


def test_a_two_level_exposure_keeps_the_contrast_it_was_fitted_on():
    contrast = _contrast(analysed(survey(n=400), survey_card()))
    assert contrast.words == "group at b compared with a" and contrast.scale == 1.0


def test_a_numeric_exposure_is_taken_for_one_standard_deviation():
    frame = survey(n=400)
    analysis = analysed(frame, survey_card(), exposure=["age"], reference_level=None)
    contrast = _contrast(analysis)
    assert contrast.scale == pytest.approx(float(analysis.frame["age"].std(ddof=1)))
    assert contrast.words.startswith("one standard deviation of age")


def test_the_scale_follows_the_unit_of_a_numeric_exposure():
    frame = survey(n=400)
    wide = frame.assign(age=frame["age"] * 10)
    unit = _contrast(analysed(frame, survey_card(), exposure=["age"], reference_level=None))
    tenfold = _contrast(analysed(wide, survey_card(), exposure=["age"], reference_level=None))
    assert tenfold.scale == pytest.approx(10 * unit.scale)


def two_valued(low, high, **changes):
    frame = survey(n=400)
    frame["dose"] = np.where(frame["group"] == "a", low, high)
    sc = card(*survey_card().variables, variable("dose", 4, "scale"))
    return _contrast(analysed(frame, sc, exposure=["dose"], reference_level=None, **changes))


def test_a_two_valued_number_is_the_higher_value_against_the_lower_one():
    contrast = two_valued(1.0, 3.0)
    assert contrast.words == "dose at 3 compared with 1" and contrast.scale == 2.0


def test_a_mean_difference_is_already_on_that_contrast():
    assert two_valued(1.0, 3.0, family="mean_difference").scale == 1.0


def test_the_event_rate_is_the_share_of_rows_with_the_event():
    rng = np.random.default_rng(2)
    frame = survey(n=600).assign(ev=rng.choice(["yes", "no"], 600, p=[0.1, 0.9]))
    sc = card(*survey_card().variables, variable("ev", 4, "nominal", ("no", "yes")))
    analysis = analysed(frame, sc, family="logistic_regression", outcome=["ev"], event_level="yes")
    assert _contrast(analysis).event_rate == pytest.approx(float((frame["ev"] == "yes").mean()))


def test_a_constant_numeric_exposure_has_no_contrast():
    frame = survey(n=400).assign(age=1.0)
    analysis = analysed(frame, survey_card(), exposure=["age"], reference_level=None)
    assert _contrast(analysis) is None


def test_a_three_level_exposure_has_no_contrast():
    frame = survey(n=400)
    frame["group"] = pd.Series(np.resize(["a", "b", "c"], 400))
    sc = card(variable("group", 0, "nominal", ("a", "b", "c")), *survey_card().variables[1:])
    assert _contrast(analysed(frame, sc)) is None
