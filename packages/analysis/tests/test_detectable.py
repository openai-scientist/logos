"""Power and the smallest detectable effect of ``logos_tables.power``, checked against the power
solvers of statsmodels, which find the effect by root search and share no code with the closed
forms."""

import math

import pytest
from logos_tables.power import (
    correlation_mde,
    f_test_power,
    normal_power,
    normal_shift,
    scale_power,
    slope_mde,
    slope_power,
    t_power,
    two_sample_t_mde,
    two_sample_t_power,
)
from statsmodels.stats.power import FTestPower, NormalIndPower, TTestIndPower, TTestPower


@pytest.mark.parametrize(
    ("n", "alpha", "power", "two_sided"),
    [
        (85, 0.05, 0.8, True),
        (200, 0.01, 0.9, True),
        (50, 0.05, 0.8, False),
        (800, 0.05 / 3, 0.8, True),
    ],
)
def test_the_mde_matches_the_statsmodels_solver_on_the_fisher_z_scale(n, alpha, power, two_sided):
    # a one-sample normal test (ratio 0) of n - 3 rows: the Fisher z of r has error 1 / sqrt(n - 3);
    # the solver stops at its own tolerance and counts the far tail, so they agree to 1e-5
    z = NormalIndPower().solve_power(
        effect_size=None,
        nobs1=n - 3,
        alpha=alpha,
        power=power,
        ratio=0,
        alternative="two-sided" if two_sided else "larger",
    )
    assert correlation_mde(n, alpha, power, two_sided) == pytest.approx(math.tanh(z), abs=1e-5)


def test_eight_hundred_rows_at_the_worst_holm_level_of_three_detect_about_0_114():
    assert correlation_mde(800, 0.05 / 3, 0.8) == pytest.approx(0.114, abs=0.001)


@pytest.mark.parametrize(
    ("d", "n1", "n2", "alpha", "two_sided"),
    [(0.5, 64, 64, 0.05, True), (0.3, 40, 90, 0.01, True), (0.4, 30, 30, 0.05, False)],
)
def test_the_pooled_two_sample_t_power_and_its_mde_match_statsmodels(d, n1, n2, alpha, two_sided):
    solver = TTestIndPower()
    alternative = "two-sided" if two_sided else "larger"
    ratio = n2 / n1
    power = solver.power(d, n1, alpha, ratio=ratio, alternative=alternative)
    assert two_sample_t_power(d, n1, n2, alpha, two_sided) == pytest.approx(power, abs=1e-8)
    assert two_sample_t_mde(n1, n2, alpha, 0.8, two_sided) == pytest.approx(
        solver.solve_power(
            effect_size=None, nobs1=n1, alpha=alpha, power=0.8, ratio=ratio, alternative=alternative
        ),
        abs=1e-5,
    )


def test_the_one_sample_t_power_is_the_noncentral_t_with_root_n_times_d():
    # the paired test is the one-sample test of the differences
    reference = TTestPower().power(0.4, 25, 0.05, alternative="two-sided")
    assert t_power(0.4 * math.sqrt(25), 24, 0.05) == pytest.approx(reference, abs=1e-8)


def test_the_t_power_is_one_at_a_noncentrality_scipy_cannot_evaluate():
    assert t_power(1e9, 10, 0.05) == 1.0  # positive control: the upper tail is nan there


def test_the_f_test_power_matches_statsmodels():
    # statsmodels takes Cohen's f2 and the degrees of freedom of the denominator; its
    # noncentrality is f2 * (df_num + df_den + 1), the one the Platform uses
    r2, df_num, df_den = 0.05, 2, 200
    f2 = r2 / (1 - r2)
    reference = FTestPower().power(f2**0.5, df_den, df_num, 0.05)
    assert f_test_power(r2, df_num, df_den, 0.05) == pytest.approx(reference, abs=1e-6)


@pytest.mark.parametrize(
    ("slope", "n", "covariates", "sd_y", "sd_x", "r2_x", "r2_y", "power", "mde"),
    [
        # partial R2 0.0896; pwr.f2.test(u = 1, v = 115, f2 = 0.0896 / (1 - 0.0896),
        # sig.level = 0.05); the literals are the statsmodels FTestPower values (R is not
        # installed here)
        (0.8, 120, 3, 10.0, 4.0, 0.3, 0.2, 0.9199790548, 0.6754123827),
        # partial R2 0.017578125; v = 293
        (0.25, 300, 5, 2.0, 1.5, 0.5, 0.0, 0.6292964424, 0.3045331300),
    ],
)
def test_the_slope_power_and_mde_match_the_f_test_of_the_partial_r2(
    slope, n, covariates, sd_y, sd_x, r2_x, r2_y, power, mde
):
    got = slope_power(slope, n, 0.05, covariates, sd_y, sd_x, r2_x, r2_y)
    assert got == pytest.approx(power, abs=1e-6)
    found = slope_mde(n, 0.05, 0.8, covariates, sd_y, sd_x, r2_x, r2_y)
    assert found == pytest.approx(mde, abs=1e-6)
    f2_power = slope_power(found, n, 0.05, covariates, sd_y, sd_x, r2_x, r2_y)
    assert f2_power == pytest.approx(0.8, abs=1e-8)  # the inverse lands on the target


@pytest.mark.parametrize(
    ("slope", "n", "covariates", "sd_y", "sd_x", "r2_x"),
    [(0.8, 120, 3, 10.0, 4.0, 0.3), (0.25, 300, 5, 2.0, 1.5, 0.5), (0.25, 300, 5, 2.0, 1.5, 0.0)],
)
def test_a_one_sided_slope_power_matches_the_statsmodels_t_test_on_the_residual_exposure(
    slope, n, covariates, sd_y, sd_x, r2_x
):
    """The standard error of the slope rests on the exposure left after its covariates: the
    reference has the effect size of the slope over the residual spread, with the one-sided t
    test of statsmodels (its sample size is the degrees of freedom plus one)."""
    df_den = n - covariates - 2
    residual_x = sd_x * math.sqrt(1 - r2_x)
    f2 = (slope * residual_x / sd_y) ** 2 / (1 - (slope * residual_x / sd_y) ** 2)
    effect = math.sqrt(f2 * (df_den + 2) / (df_den + 1))
    reference = TTestPower().power(effect, df_den + 1, 0.05, alternative="larger")
    got = slope_power(slope, n, 0.05, covariates, sd_y, sd_x, r2_x, two_sided=False)
    assert got == pytest.approx(reference, abs=1e-8)
    # the exposure's own spread would have given a smaller power than the residual one: a control
    # that the covariates' share is read
    if r2_x > 0:
        assert slope_power(slope, n, 0.05, covariates, sd_y, sd_x, 0.0, two_sided=False) > got
    found = slope_mde(n, 0.05, 0.8, covariates, sd_y, sd_x, r2_x, two_sided=False)
    assert slope_power(found, n, 0.05, covariates, sd_y, sd_x, r2_x, two_sided=False) == (
        pytest.approx(0.8, abs=1e-8)
    )


@pytest.mark.parametrize("two_sided", [True, False])
def test_the_normal_power_matches_statsmodels_and_its_shift_inverts_it(two_sided):
    alternative = "two-sided" if two_sided else "larger"
    reference = NormalIndPower().power(0.3, 100, 0.05, ratio=1.0, alternative=alternative)
    # a two-sample test of 100 per arm has shift d * sqrt(n / 2)
    assert normal_power(0.3 * math.sqrt(50), 0.05, two_sided) == pytest.approx(reference, abs=1e-8)
    assert normal_power(normal_shift(0.8, 0.05, two_sided), 0.05, two_sided) == pytest.approx(0.8)


def test_the_normal_power_is_the_level_at_no_effect_and_the_shift_is_zero_at_or_below_it():
    assert normal_power(0.0, 0.05) == pytest.approx(0.05)
    assert normal_shift(0.05, 0.05) == 0.0
    assert normal_shift(0.01, 0.05) == 0.0


def test_scaling_a_power_by_the_square_root_of_the_rows_equals_the_power_at_those_rows():
    shift = 1.5  # the shift moves with the square root of the rows
    now = normal_power(shift, 0.05)
    assert scale_power(now, 0.05, math.sqrt(4)) == pytest.approx(normal_power(2 * shift, 0.05))
