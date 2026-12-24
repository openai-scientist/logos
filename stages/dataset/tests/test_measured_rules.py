"""The rules of the suite read their numbers from the data, the source or ``Params``: missing
codes the source declares come before the fallback words, and a changed ``Params`` changes the
charts."""

import pandas as pd
import pyreadstat

from logos_data.record import JsonlRecord
from logos_dataset.study import check


def _words(checked):
    return {f.columns[0]: f for f in checked.findings if f.kind == "missing_word"}


def test_declared_codes_come_first_and_the_fallback_words_are_marked(tmp_path):
    rows = 60
    frame = pd.DataFrame(
        {
            "score": [float(i % 7) for i in range(rows - 8)] + [99.0] * 8,
            "city": ["Hanoi", "Hue", "Vinh"] * 18 + ["unknown"] * 6,
            "x": [float(i) for i in range(rows)],
        }
    )
    path = tmp_path / "survey.sav"
    pyreadstat.write_sav(frame, str(path), missing_ranges={"score": [99]})
    words = _words(check(path, JsonlRecord(tmp_path / "record")))
    assert words["score"].statistics["basis"] == "declared"
    assert words["score"].counts["levels"] == {"99": 8}
    assert words["city"].statistics["basis"] == "fallback"
    assert words["city"].counts["levels"] == {"unknown": 6}


def test_min_cell_of_params_decides_which_levels_of_a_chart_merge():
    from logos_data.params import Params
    from logos_dataset import eda

    labels = pd.Series(["a"] * 20 + ["b"] * 6 + ["c"] * 4)
    at_five, merged_five = eda._tally(labels, Params(min_cell=5))
    at_eight, merged_eight = eda._tally(labels, Params(min_cell=8))
    assert (at_five, merged_five) == ([("a", 20), ("b", 6), (eda.OTHER, 4)], 1)
    assert (at_eight, merged_eight) == ([("a", 20), (eda.OTHER, 10)], 2)


def _amounts(seed=0, rows=1200):
    import numpy as np

    rng = np.random.default_rng(seed)
    month = rng.integers(1, 13, rows)
    amount = rng.lognormal(4, 0.3, rows)
    return month, amount


def _form(stopped_in_order: bool):
    import numpy as np

    rng = np.random.default_rng(4)
    names = [f"q{i:02d}" for i in range(30)]
    frame = pd.DataFrame(rng.normal(size=(2000, 30)), columns=names)
    for row in np.flatnonzero(rng.random(2000) < 0.2):
        start = int(rng.integers(10, 20))
        empty = range(start, 30) if stopped_in_order else rng.choice(30, 30 - start, replace=False)
        frame.iloc[row, list(empty)] = np.nan
    return frame


def test_a_parameter_outside_the_steps_schema_that_names_the_outcome_reads_it():
    import pytest

    from logos_dataset.steps import OutcomeUsed, spec

    columns = ["job", "y"]
    with pytest.raises(OutcomeUsed) as raised:
        spec("map_values", ["job"], {"mapping": {}, "against": "y"}, columns, "y")
    assert raised.value.reason == "reads_outcome"
    # a value of the step's own schema is a value, not a column: a flag may be called y_flag
    assert spec("normalize_text", ["job"], {"case": "lower"}, columns, "y")[0] == "format"
