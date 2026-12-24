"""``row_groups`` gives what ``np.unique(axis=0)`` gives, in the same order."""

import numpy as np
import pytest

from logos_data.row_groups import row_groups


@pytest.mark.parametrize("high", [2, 7, 10**6, 2**40])
def test_the_groups_are_those_of_numpy(high):
    draw = np.random.default_rng(high % 97)
    for rows, width in ((0, 3), (1, 1), (300, 1), (300, 4), (2000, 9)):
        codes = draw.integers(0, high, size=(rows, width))
        codes = codes[draw.integers(0, max(rows, 1), size=rows)]  # rows that repeat
        tables = [codes, codes % 2 == 1]
        for table in tables:
            want = np.unique(table, axis=0, return_inverse=True, return_counts=True)
            for got, expected in zip(row_groups(table), want, strict=True):
                assert np.array_equal(got, expected.reshape(got.shape))
