"""A column of whole numbers from 0 or 1 with more values than an ordinal scale holds is a count;
other numbers keep their measure."""

import numpy as np
import pandas as pd
from logos_contract.artifacts import DataSource

from logos_tables.profiling import profile
from logos_tables.reading import Loaded

N = 200


def _measures(frame: pd.DataFrame, options, measures=None) -> dict[str, str]:
    source = DataSource(filename="t.csv", format="csv", sha256="0" * 64)
    loaded = Loaded(frame=frame, source=source, measures=measures or {})
    return {v.name: v.measure for v in profile(frame, loaded, options)}


def test_whole_numbers_from_zero_with_many_values_are_a_count(options):
    frame = pd.DataFrame(
        {
            "commits": [i % 40 for i in range(N)],
            "papers": [1 + i % 25 for i in range(N)],
            "age": [18 + i % 50 for i in range(N)],
            "hours": [i * 0.37 for i in range(N)],
            "stars": [i % 5 for i in range(N)],
        }
    )
    assert _measures(frame, options) == {
        "commits": "count",
        "papers": "count",
        "age": "scale",
        "hours": "scale",
        "stars": "ordinal",
    }


def test_a_column_that_numbers_the_file_is_no_count(options):
    days = np.sort(np.random.default_rng(3).integers(0, 182, 2000))
    frame = pd.DataFrame(
        {
            "survey_week": days // 7 + 1,
            "batch_from_zero": [5 * (i // 50) for i in range(2000)],
        }
    )
    assert _measures(frame, options) == {"survey_week": "scale", "batch_from_zero": "scale"}


def test_a_real_count_stays_a_count_however_the_file_is_ordered(options):
    rng = np.random.default_rng(3)
    # every value from 0 to 12 is present, and the rows pile up around the usual values
    piled_up = [
        value
        for value, rows in enumerate([1, 2, 4, 8, 16, 30, 40, 30, 16, 8, 4, 2, 1])
        for _ in range(rows)
    ]
    n = len(piled_up)
    frame = pd.DataFrame(
        {
            "shuffled": rng.permutation(piled_up),
            "file_sorted_by_it": piled_up,
            "running_total": np.cumsum(rng.poisson(4, n) + 1),
        }
    )
    frame.loc[0, "running_total"] = 1
    assert _measures(frame, options) == {
        "shuffled": "count",
        "file_sorted_by_it": "count",
        "running_total": "count",
    }


def test_a_measure_the_file_states_is_kept(options):
    frame = pd.DataFrame({"commits": [i % 40 for i in range(N)]})
    assert _measures(frame, options, {"commits": "scale"}) == {"commits": "scale"}


def test_a_count_lists_no_values_and_shows_its_spread(options):
    frame = pd.DataFrame({"commits": [i % 40 for i in range(N)]})
    source = DataSource(filename="t.csv", format="csv", sha256="0" * 64)
    (variable,) = profile(frame, Loaded(frame=frame, source=source), options)
    assert variable.values == [] and "many_levels" not in variable.flags
    assert variable.summary.mean is not None
