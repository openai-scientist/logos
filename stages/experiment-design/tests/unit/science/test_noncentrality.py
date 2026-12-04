"""The power the real data leaves: closed forms by hand, and the twin against its release."""

import numpy as np
import pandas as pd
import pytest
from logos_analysis.twin import draw_twin, twin_card
from logos_tables.relations import relations
from scipy import stats

from logos_experiment_design.science.label import label_limits
from logos_experiment_design.science.noncentrality import (
    scaled_power,
    twin_r2,
    variance_ratio,
)

Z = stats.norm.ppf


def power_from_se(sesoi: float, se: float, alpha: float) -> float:
    """The power of a two-sided z test at the SESOI, from the standard error: the closed form."""
    shift = sesoi / se
    return float(
        stats.norm.cdf(shift - Z(1 - alpha / 2)) + stats.norm.cdf(-shift - Z(1 - alpha / 2))
    )


def test_a_standard_error_twice_as_large_gives_the_closed_form_power():
    alpha, sesoi = 0.0125, 0.03
    twin = power_from_se(sesoi, 0.01, alpha)
    assert scaled_power(twin, alpha, 0.5, 10_000) == pytest.approx(
        power_from_se(sesoi, 0.02, alpha), abs=1e-9
    )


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


def test_only_a_twin_spread_gap_is_a_label_limit_and_power_is_none():
    def limits(gap):
        return label_limits(fidelity={"sd_max_rel_diff": gap, "sd_column": "pay"}, sd_max=0.25)

    # a gap that would take a power of 0.95 below 0.8 (0.2228) is no limit under the spread cut
    assert limits(0.23) == []
    (reason,) = limits(0.26)  # positive control: the spread cut still limits
    assert "pay" in reason and "above 25%" in reason
