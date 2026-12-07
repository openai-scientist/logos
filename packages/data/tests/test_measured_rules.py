"""The rules of the suite read their numbers from the data, the source or ``Params``: missing
codes the source declares come before the fallback words, and a changed ``Params`` changes the
charts."""

import pandas as pd
import pyreadstat

from logos_data.record import JsonlRecord
from logos_data.study import check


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
    from logos_data import eda
    from logos_data.params import Params

    labels = pd.Series(["a"] * 20 + ["b"] * 6 + ["c"] * 4)
    at_five, merged_five = eda._tally(labels, Params(min_cell=5))
    at_eight, merged_eight = eda._tally(labels, Params(min_cell=8))
    assert (at_five, merged_five) == ([("a", 20), ("b", 6), (eda.OTHER, 4)], 1)
    assert (at_eight, merged_eight) == ([("a", 20), (eda.OTHER, 10)], 2)


def test_histogram_bins_are_numpys_freedman_diaconis_under_the_cap_of_params():
    import numpy as np

    from logos_data import eda
    from logos_data.params import Params

    x = np.random.default_rng(3).normal(0, 1, 2000)
    fd = len(np.histogram_bin_edges(x, bins="fd")) - 1
    assert len(eda._edges(x, False, Params())) - 1 == fd
    assert len(eda._edges(x, False, Params(hist_max_bins=fd - 3))) - 1 == fd - 3
