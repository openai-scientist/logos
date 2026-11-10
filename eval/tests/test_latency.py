"""The latency module: the table is seeded, the targets are read by size, and a measurement of a
small table names every group."""

from __future__ import annotations

import pandas as pd

from logos_eval.latency import targets
from logos_eval.latency.measure import measure
from logos_eval.latency.table import survey_table


def test_the_survey_table_is_the_same_for_the_same_arguments_and_has_missing_cells():
    first, again = survey_table(80, 12, seed=3), survey_table(80, 12, seed=3)
    pd.testing.assert_frame_equal(first, again)
    assert first.shape == (80, 12) and first.isna().to_numpy().any()
    assert not survey_table(80, 12, seed=4).equals(first)


def test_a_target_is_held_by_the_first_size_that_holds_the_rows_and_grows_beyond_the_last():
    assert targets.target("screening", 500, 170) == targets.TARGET_SECONDS["screening"][1_000]
    assert targets.target("screening", 10_001, 170) == targets.TARGET_SECONDS["screening"][50_000]
    assert targets.target("screening", 100_000, 170) == 2 * targets.target("screening", 50_000, 170)
    assert targets.target("screening", 1_000, 20) == (
        targets.NARROW_SHARE * targets.target("screening", 1_000, 170)
    )
    assert targets.target("no such group", 1_000, 170) is None


def test_a_group_over_its_target_is_reported_and_one_within_it_is_not():
    limit = targets.target("missingness", 1_000, 170)
    cell = {
        "rows": 1_000,
        "columns": 170,
        "groups": [
            {"group": "missingness", "seconds": limit + 1},
            {"group": "profile", "seconds": 0.1},
        ],
    }
    (line,) = targets.over_target([cell])
    assert "missingness" in line and "profile" not in line


def test_the_measurement_of_a_small_table_names_every_group_of_the_prelude():
    groups = {g["group"] for g in measure(150, 12)}
    assert {"read", "profile", "as_missing", "quality_keys_hash", "missingness"} <= groups
    assert {"text_variants", "screening", "screening.missing_model"} <= groups
