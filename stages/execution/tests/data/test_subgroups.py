import numpy as np
import pytest

from logos_execution.data.subgroups import subgroup_scan
from tests.data.builders import program, survey, survey_card

MIN_CELL = 5


def _scan(frame, modifiers=("site",), permutations=100, seed=1, **changes):
    this = program(covariates=["age"], **changes)
    keep = np.ones(len(frame), dtype=bool)
    return subgroup_scan(
        this, survey_card(), frame, keep, list(modifiers), MIN_CELL, permutations, seed
    )


def test_a_planted_interaction_in_one_level_is_found():
    entry = _scan(survey(n=3000, interaction=("s", 0.8), seed=4))
    assert entry["procedure"] == "subgroup_scan"
    assert entry["surprise"] is True
    assert entry["signal"] > entry["noise_bar"]
    best = entry["best_cell"]
    assert (best["modifier"], best["level"]) == ("site", "s")
    assert best["interaction"] == pytest.approx(0.8, abs=0.25)
    assert entry["arguments"]["modifiers"] == ["site"]
    assert entry["arguments"]["permutations"] == 100
    assert entry["rows_used"] == 3000
    assert entry["levels_tried"] == 3


def test_pure_noise_is_rarely_a_surprise():
    surprises = sum(
        _scan(survey(n=400, seed=seed), permutations=50, seed=seed)["surprise"]
        for seed in range(50)
    )
    assert surprises <= 5


def test_a_level_without_enough_rows_in_each_arm_is_not_tried():
    frame = survey(n=600, seed=2)
    frame["site"] = "n"
    frame.loc[frame["group"] == "b", "site"] = "s"  # no level has both arms
    entry = _scan(frame)
    assert entry["levels_tried"] == 0
    assert entry["signal"] is None
    assert entry["surprise"] is False
    assert "min_cell" in entry["note"]


def test_a_family_that_is_not_linear_is_refused():
    entry = _scan(survey(n=300), family="logistic_regression", event_level="x")
    assert "logistic_regression" in entry["refused"]


@pytest.mark.parametrize(
    ("modifier", "word"),
    [("group", "exposure"), ("y", "outcome"), ("age", "number"), ("nope", "not a variable")],
)
def test_a_modifier_that_cannot_be_scanned_is_refused_by_name(modifier, word):
    entry = _scan(survey(n=300), modifiers=(modifier,))
    assert modifier in entry["refused"]
    assert word in entry["refused"]


def test_a_population_filter_column_is_refused_by_name():
    entry = _scan(survey(n=300), population=[{"variable": "site", "levels": ["n", "s"]}])
    assert "site" in entry["refused"]
    assert "population filter" in entry["refused"]
