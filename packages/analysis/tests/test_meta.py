import math

import pytest

from logos_analysis.meta import OnScale, from_scale, pool, to_scale

_Z = 1.959963984540054

#: dat.bcg of the R package metafor (tpos, tneg, cpos, cneg of 13 trials). The random-effects
#: DerSimonian-Laird fit of the log odds ratios (statsmodels ``combine_effects(method_re="dl")``)
#: gives an estimate of -0.7474 (se 0.1923), tau2 0.3663, I2 92.65% and Q(12) = 163.1649.
_BCG = (
    (4, 119, 11, 128), (6, 300, 29, 274), (3, 228, 11, 209), (62, 13536, 248, 12619),
    (33, 5036, 47, 5761), (180, 1361, 372, 1079), (8, 2537, 10, 619), (505, 87886, 499, 87892),
    (29, 7470, 45, 7232), (17, 1699, 65, 1600), (186, 50448, 141, 27197), (5, 2493, 3, 2338),
    (27, 16886, 29, 17825),
)  # fmt: skip


def _bcg_reported() -> list[OnScale]:
    """Each trial as a paper reports it: an odds ratio and its 95% interval."""
    found = []
    for a, b, c, d in _BCG:
        y, se = math.log(a * d / (b * c)), math.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
        got = to_scale("log_ratio", math.exp(y), math.exp(y - _Z * se), math.exp(y + _Z * se))
        assert isinstance(got, OnScale)
        found.append(got)
    return found


def test_the_pool_of_the_bcg_trials_matches_metafor():
    got = pool(_bcg_reported())
    assert (got.k, got.q_df) == (13, 12)
    assert got.estimate == pytest.approx(-0.7474, abs=5e-5)
    assert got.se == pytest.approx(0.1923, abs=5e-5)
    assert got.tau2 == pytest.approx(0.3663, abs=5e-5)
    assert got.i2 == pytest.approx(0.9265, abs=5e-5)
    assert got.q == pytest.approx(163.1649, abs=5e-4)
    assert from_scale("log_ratio", got.estimate) == pytest.approx(0.4736, abs=5e-5)
    assert got.prediction_low < got.ci_low < got.estimate < got.ci_high < got.prediction_high


def test_studies_that_agree_have_no_between_study_variance_and_pool_as_inverse_variance():
    # three studies on 0.2 with standard errors 0.1, 0.2, 0.1: the weights are 100, 25 and 100
    got = pool([OnScale(0.2, 0.1), OnScale(0.2, 0.2), OnScale(0.2, 0.1)])
    assert (got.tau2, got.i2, got.q) == (0.0, 0.0, pytest.approx(0.0, abs=1e-12))
    assert got.estimate == pytest.approx(0.2)
    assert got.se == pytest.approx(1 / math.sqrt(225))


def test_two_studies_have_no_prediction_interval_and_one_study_is_no_pool():
    got = pool([OnScale(0.1, 0.1), OnScale(0.5, 0.1)])
    assert got.prediction_low is None and got.prediction_high is None
    # weights 100 and 100: Q = 8, C = 200 - 20000 / 200 = 100, so tau2 = (8 - 1) / 100
    assert got.tau2 == pytest.approx(0.07)
    with pytest.raises(ValueError):
        pool([OnScale(0.1, 0.1)])


def _reported(scale, y, se):
    """A value and the 95% interval a paper would report for an estimate ``y`` on ``scale``."""
    return tuple(from_scale(scale, y + k * se * _Z) for k in (0, -1, 1))


@pytest.mark.parametrize(
    ("scale", "y", "se", "reverse"),
    [
        ("log_ratio", math.log(2), 0.2, False),
        ("log_ratio", math.log(2), 0.2, True),
        ("fisher_z", math.atanh(0.3), 0.1, False),
        ("smd", 0.4, 0.15, False),
        ("difference", -3.0, 0.5, False),
    ],
)
def test_an_effect_goes_to_its_scale_with_the_standard_error_of_its_interval(scale, y, se, reverse):
    got = to_scale(scale, *_reported(scale, y, se), reverse=reverse)
    y = -y if reverse else y
    assert isinstance(got, OnScale)
    assert (got.y, got.se) == (pytest.approx(y), pytest.approx(se))


@pytest.mark.parametrize(
    ("scale", "args"),
    [
        ("log_ratio", (None, 1.0, 2.0)),  # no value
        ("log_ratio", (1.5, None, 2.0)),  # no interval
        ("log_ratio", (3.0, 1.0, 2.0)),  # value outside its interval
        ("log_ratio", (0.5, -0.1, 2.0)),  # a ratio interval reaching zero
        ("fisher_z", (0.5, 0.2, 1.2)),  # a correlation interval reaching past 1
        ("smd", (0.4, 0.4, 0.4)),  # an interval with no width
    ],
)
def test_an_effect_that_cannot_go_to_the_scale_is_refused_with_a_reason(scale, args):
    got = to_scale(scale, *args)
    assert isinstance(got, str) and got


def test_an_interval_of_another_level_gives_the_standard_error_of_that_level():
    z90 = 1.6448536269514722
    low, high = math.exp(0.5 - 0.1 * z90), math.exp(0.5 + 0.1 * z90)
    got = to_scale("log_ratio", math.exp(0.5), low, high, level=0.9)
    assert isinstance(got, OnScale) and got.se == pytest.approx(0.1)
    assert to_scale("log_ratio", math.exp(0.5), low, high).se != pytest.approx(0.1)  # read as 95%
    assert isinstance(to_scale("smd", 0.4, 0.2, 0.6, level=1.2), str)
