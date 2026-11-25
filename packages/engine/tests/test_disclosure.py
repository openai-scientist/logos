"""S3: a small count is blocked unless its object declares a unit that is not rows."""

import pytest

from logos_engine.disclosure import small_cells


def _null(unit):
    bins = [{"bin_low": i, "bin_high": i + 1, "count": i + 1} for i in range(4)]
    return {"observed": 1.0, "bins": bins, **({"unit": unit} if unit else {})}


def _figure(unit):
    return {
        "y": {"field": "count", "label": "Permutations", "unit": unit},
        "rows": [{"bin_low": 0.0, "count": 2}, {"role": "observed", "p_value": 0.1}],
    }


@pytest.mark.parametrize(
    ("obj", "found"),
    [
        ({"null": _null("permutations")}, False),
        ({"null": _null(None)}, True),
        ({"null": _null("rows")}, True),
        (_figure("permutations"), False),
        (_figure(None), True),
    ],
)
def test_a_count_of_permutations_is_not_a_small_cell_but_an_undeclared_one_is(obj, found):
    assert bool(small_cells(obj, 5)) is found
