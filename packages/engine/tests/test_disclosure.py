"""S3: a count between 1 and min_cell - 1 is blocked; no label in the artifact exempts it."""

import pytest

from logos_engine.disclosure import small_cells


def _null(tally):
    bins = [{"bin_low": i, "bin_high": i + 1, tally: i + 1} for i in range(4)]
    return {"observed": 1.0, "bins": bins}


def _figure(unit):
    return {
        "y": {"field": "count", "label": "Permutations", "unit": unit},
        "rows": [{"bin_low": 0.0, "count": 2}, {"role": "observed", "p_value": 0.1}],
    }


@pytest.mark.parametrize(
    ("obj", "found"),
    [
        ({"unit": "permutations", "count": 3}, True),  # a label inside the artifact exempts nothing
        ({"null": {**_null("count"), "unit": "permutations"}}, True),
        (_figure("permutations"), True),
        (_figure(None), True),
        ({"null": _null("permutations")}, False),  # positive control: its own key is no cell
    ],
)
def test_a_small_count_is_flagged_whatever_the_artifact_says_it_counts(obj, found):
    assert bool(small_cells(obj, 5)) is found
