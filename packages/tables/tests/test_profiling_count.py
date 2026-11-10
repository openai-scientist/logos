"""A column of whole numbers from 0 or 1 with more values than an ordinal scale holds is a count;
other numbers keep their measure."""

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


def test_a_measure_the_file_states_is_kept(options):
    frame = pd.DataFrame({"commits": [i % 40 for i in range(N)]})
    assert _measures(frame, options, {"commits": "scale"}) == {"commits": "scale"}


def test_a_count_lists_no_values_and_shows_its_spread(options):
    frame = pd.DataFrame({"commits": [i % 40 for i in range(N)]})
    source = DataSource(filename="t.csv", format="csv", sha256="0" * 64)
    (variable,) = profile(frame, Loaded(frame=frame, source=source), options)
    assert variable.values == [] and "many_levels" not in variable.flags
    assert variable.summary.mean is not None
