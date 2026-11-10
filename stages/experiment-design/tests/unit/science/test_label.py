"""What limits the label beyond the diagnosed power: the twin's spread and the Monte Carlo error."""

from functools import cache

import numpy as np
import pandas as pd
import pytest
from logos_analysis.twin import draw_twin, twin_card
from logos_tables.relations import relations

from logos_experiment_design.science.label import label_limits, spread_gap

LIMITS = {"power": 0.82, "mcse": 0.028, "reps": 200, "min_power": 0.8, "mcse_factor": 1.0}
FINE = {"sd_max_rel_diff": 0.03, "sd_column": "y"}


@cache
def heavy_tailed() -> tuple[dict, pd.DataFrame]:
    """A release of a lognormal outcome (sigma 2) and a draw of the twin built from it."""
    rng = np.random.default_rng(5)
    n = 20_000
    table = pd.DataFrame({"y": rng.lognormal(0, 2, n), "x": rng.normal(0, 1, n)}).astype(str)
    answer = relations(
        table,
        {
            "columns": [
                {"name": "y", "kind": "numeric"},
                {"name": "x", "kind": "numeric"},
            ],
            "related": ["x"],
            "min_cell": 5,
            "max_levels": 3,
        },
    )
    card = twin_card(answer, [], 5)
    return answer, draw_twin(answer, card, 20_000, 1)


def test_the_spread_gap_finds_the_twin_that_cuts_the_tails():
    answer, frame = heavy_tailed()
    found = spread_gap(frame, answer, ["y", "x"])
    assert found["sd_column"] == "y"
    assert found["sd_max_rel_diff"] > 0.5  # the twin's spread is a fraction of the release's


def test_the_spread_gap_is_small_for_a_column_the_twin_reproduces():
    answer, frame = heavy_tailed()
    found = spread_gap(frame, answer, ["x"])
    assert found["sd_column"] == "x" and found["sd_max_rel_diff"] < 0.1


def test_the_spread_gap_looks_only_at_the_columns_it_is_given():
    answer, frame = heavy_tailed()
    assert spread_gap(frame, answer, []) == {
        "sd_max_rel_diff": 0.0,
        "sd_column": None,
    }


def test_power_clearing_min_power_by_more_than_its_error_has_no_limit():
    assert label_limits(**{**LIMITS, "power": 0.9}, fidelity=FINE, sd_max=0.25) == []


def test_power_within_its_monte_carlo_error_of_min_power_is_limited():
    (reason,) = label_limits(**LIMITS, fidelity=FINE, sd_max=0.25)
    assert "0.820" in reason and "0.028" in reason and "200 repetitions" in reason


def test_a_factor_of_zero_trusts_the_point_estimate():
    assert label_limits(**{**LIMITS, "mcse_factor": 0.0}, fidelity=FINE, sd_max=0.25) == []


def test_power_below_min_power_is_not_a_limit_of_this_kind():
    assert label_limits(**{**LIMITS, "power": 0.5}, fidelity=FINE, sd_max=0.25) == []


def test_a_twin_whose_spread_differs_by_more_than_the_setting_is_limited():
    fidelity = {"sd_max_rel_diff": 0.78, "sd_column": "pay"}
    (reason,) = label_limits(**{**LIMITS, "power": 0.99}, fidelity=fidelity, sd_max=0.25)
    assert "pay" in reason and "78%" in reason and "25%" in reason


@pytest.mark.parametrize("gap", [0.25, 0.0])
def test_a_spread_gap_at_or_below_the_setting_is_not_a_limit(gap):
    fidelity = {"sd_max_rel_diff": gap, "sd_column": "pay"}
    assert label_limits(**{**LIMITS, "power": 0.99}, fidelity=fidelity, sd_max=0.25) == []
