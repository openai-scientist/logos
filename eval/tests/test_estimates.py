"""Error, width and exaggeration of each run's main estimate."""

from __future__ import annotations

import pytest

from logos_eval import estimates

LEAD = {"part": "development", "estimate": 9.0, "truth": 10.0, "margin": 5.0, "interval": [8, 10]}
SEALED = {"part": "sealed", "estimate": 12.0, "truth": 10.0, "margin": 5.0, "interval": [7, 17]}


def test_the_confirmation_is_the_main_estimate():
    assert estimates.main_estimate({"results": [LEAD, SEALED]}) is SEALED
    assert estimates.main_estimate({"claims": [LEAD]}) is LEAD
    assert estimates.main_estimate({"claims": [{"estimate": 1.0, "truth": None}]}) is None


def test_error_width_and_exaggeration():
    got = estimates.measured(SEALED)
    assert got["error"] == 2.0 and got["width"] == 10
    assert got["error_of_margin"] == pytest.approx(0.4) and got["width_of_margin"] == 2
    assert got["holds_truth"] and got["wrong_side"] is False
    assert got["exaggeration"] == pytest.approx(1.2)


def test_no_exaggeration_without_a_true_effect_or_a_found_one():
    assert estimates.measured(SEALED | {"truth": 0.0})["exaggeration"] is None
    assert estimates.measured(SEALED | {"interval": [-1, 25]})["exaggeration"] is None
