"""The power the real data leaves: closed forms by hand, and the twin against its release."""

import numpy as np
import pandas as pd
import pytest
from logos_analysis.twin import draw_twin, twin_card
from logos_tables.relations import relations
from scipy import stats

from logos_experiment_design.science.label import label_limits
from logos_experiment_design.science.noncentrality import (
    collinearity_entry,
    scaled_power,
    twin_r2,
    variance_ratio,
)

Z = stats.norm.ppf


def power_from_se(sesoi: float, se: float, alpha: float) -> float:
    """The power of a z test at the SESOI, from the standard error: the closed form."""
    return float(stats.norm.cdf(sesoi / se - Z(1 - alpha / 2)))


def test_a_standard_error_twice_as_large_gives_the_closed_form_power():
    alpha, sesoi = 0.0125, 0.03
    twin = power_from_se(sesoi, 0.01, alpha)
    assert scaled_power(twin, alpha, 0.5, 10_000) == pytest.approx(
        power_from_se(sesoi, 0.02, alpha), abs=1e-9
    )


def test_a_variance_ratio_of_3_29_takes_a_twin_power_of_935_to_388():
    # the real standard error of a saved housing run is 3.29 times as variable as the twin's
    value = scaled_power(0.935, 0.0125, 1 / np.sqrt(3.29), 100_000)
    assert value == pytest.approx(0.388, abs=0.002)


def test_a_probe_vif_of_7_19_leaves_the_power_the_real_program_has():
    alpha, sesoi, se_twin = 0.0125, 0.036, 0.0205 / np.sqrt(7.19)
    twin = power_from_se(sesoi, se_twin, alpha)  # about 1
    expected = power_from_se(sesoi, 0.0205, alpha)
    assert scaled_power(twin, alpha, 1 / np.sqrt(7.19), 10_000_000) == pytest.approx(
        expected, abs=1e-6
    )
    assert 0.2 < expected < 0.3 < twin


def test_the_variance_ratio_is_the_vif_ratio_and_never_below_one():
    assert variance_ratio(0.8, 0.1) == pytest.approx((1 / 0.2) / (1 / 0.9))
    assert variance_ratio(0.1, 0.8) == 1.0
    assert variance_ratio(1.0, 0.0) < float("inf")


def test_a_measured_power_of_one_is_not_read_as_certain():
    assert scaled_power(1.0, 0.05, 0.5, 200) < 1.0
    assert scaled_power(0.9, 0.05, 1.0, 200) == pytest.approx(0.9)


def probe_table(n=6000, seed=11):
    """The exposure is its level's mean plus noise: a categorical covariate explains most of it."""
    rng = np.random.default_rng(seed)
    weights = [0.20, 0.19, 0.17, 0.16, 0.15, 0.13]
    group = rng.choice(list("abcdef"), size=n, p=weights)
    means = dict(zip("abcdef", [3, -3, 2.5, -2.5, 1.5, -1.5], strict=True))
    x = np.array([means[g] for g in group]) + rng.normal(size=n)
    y = 0.4 * x + rng.normal(size=n)
    return pd.DataFrame({"x": x, "g": group, "y": y})


def probe_args():
    return {
        "columns": [
            {"name": "x", "kind": "numeric"},
            {"name": "g", "kind": "categorical"},
            {"name": "y", "kind": "numeric"},
        ],
        "related": ["x", "g"],
        "exposure_fit": {"exposure": "x", "covariates": ["g"]},
        "min_cell": 5,
        "max_levels": 10,
    }


def test_the_twin_has_far_less_of_the_exposure_covariate_structure_than_its_release():
    table = probe_table()
    answer = relations(table, probe_args())
    released = answer["exposure_r2"]["r2"]
    between = table.groupby("g")["x"].transform("mean")
    eta2 = ((between - table["x"].mean()) ** 2).sum() / (
        (table["x"] - table["x"].mean()) ** 2
    ).sum()
    assert released == pytest.approx(eta2, abs=1e-5)  # independent: the variance between levels
    dictionary = [{"column": c, "type": t} for c, t in [("x", "numeric"), ("g", "string")]]
    card = twin_card(answer, dictionary, 5)
    frame = draw_twin(answer, card, 20_000, 3)
    fit = probe_args()["exposure_fit"]
    twin = twin_r2(frame, answer, fit)
    assert twin is not None and twin < 0.6 * released
    assert variance_ratio(released, twin) > 2.0


def test_no_outcome_enters_the_twin_or_the_release_fit():
    table = probe_table()
    answer = relations(table, probe_args())
    assert answer["correlation"]["columns"] == ["x", "g"]  # the outcome is not among the related
    other = table.assign(y=table["y"].sample(frac=1, random_state=2).to_numpy())
    assert relations(other, probe_args())["exposure_r2"] == answer["exposure_r2"]


def entry(power=0.935, mcse=0.0174, reps=200):
    return {"power": {"value": power, "mcse": mcse, "reps": reps}, "notes": []}


FIT = {"exposure": "x", "covariates": ["g"]}


def test_the_entry_keeps_the_twin_power_and_names_the_two_r_squared_values():
    found = entry()
    collinearity_entry(found, 0.0125, FIT, {"exposure": "x", "r2": 0.8, "n": 400}, 0.1)
    assert found["power"]["twin_value"] == 0.935
    assert found["power"]["value"] < 0.935
    ratio = (1 - 0.1) / (1 - 0.8)
    assert found["collinearity"]["variance_ratio"] == pytest.approx(ratio)
    assert found["power"]["value"] == pytest.approx(
        scaled_power(0.935, 0.0125, 1 / np.sqrt(ratio), 200)
    )
    assert "0.800" in found["notes"][0] and "0.100" in found["notes"][0]


def test_a_release_without_an_r_squared_leaves_the_power_and_says_so():
    found = entry()
    collinearity_entry(found, 0.0125, FIT, {"exposure": "x", "r2": None, "n": 0}, 0.1)
    assert found["power"]["value"] == 0.935 and "collinearity" not in found
    assert "not adjusted" in found["notes"][0]


def test_a_twin_with_as_much_structure_as_the_release_keeps_its_power():
    found = entry()
    collinearity_entry(found, 0.0125, FIT, {"exposure": "x", "r2": 0.3, "n": 400}, 0.3)
    assert found["power"]["value"] == 0.935 and "twin_value" not in found["power"]
    assert found["collinearity"]["variance_ratio"] == 1.0


def test_the_spread_gap_that_takes_the_real_power_to_min_power_is_a_label_limit():
    alpha, power, min_power = 0.05, 0.95, 0.8
    z = Z(1 - alpha / 2)
    edge = 1 - (z + Z(min_power)) / (z + Z(power))  # the gap with real power exactly 0.8
    assert edge == pytest.approx(0.2228, abs=1e-4)

    def limits(gap):
        return label_limits(
            power=power,
            mcse=0.0,
            reps=10_000,
            min_power=min_power,
            mcse_factor=2.0,
            fidelity={"sd_max_rel_diff": gap, "sd_column": "pay"},
            sd_max=0.25,
            alpha=alpha,
        )

    assert limits(edge - 0.01) == []
    (reason,) = limits(edge + 0.01)
    assert "pay" in reason and "below min_power" in reason
    # the 25% setting alone passes a gap of 23%: the power it leaves is 0.79
    assert "above" not in reason
