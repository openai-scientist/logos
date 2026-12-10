"""``same_cells`` written with pandas and numpy gives exactly what the cell-by-cell loop gave:
missing values, mixed types, numbers within the tolerance, text with edge spaces and Unicode
forms."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from logos_dataset.steps import ATOL, RTOL, _text, cell_key, same_cells


def loop_same_cells(a: pd.Series, b: pd.Series) -> np.ndarray:
    """The implementation before, one cell at a time."""
    left, right = a.astype(object).tolist(), b.astype(object).tolist()
    out = np.zeros(len(left), dtype=bool)
    for i, (x, y) in enumerate(zip(left, right, strict=True)):
        x_missing, y_missing = cell_key(x) is None, cell_key(y) is None
        if x_missing or y_missing:
            out[i] = x_missing and y_missing
            continue
        numeric = (int, float, np.integer, np.floating)
        if isinstance(x, numeric) and isinstance(y, numeric) and not isinstance(x, bool):
            out[i] = bool(np.isclose(float(x), float(y), rtol=RTOL, atol=ATOL))
        else:
            out[i] = _text(x) == _text(y)
    return out


MIXED = [
    None, np.nan, pd.NA, pd.NaT, np.float32("nan"), 1, 1.0, 1.0 + 1e-12, 2.5, "2.5", " 2.5 ",
    True, False, np.True_, np.int64(3), np.float32(0.1), "abc", " abc", "Café", "Café",
    "", " ", 0, -0.0, float("inf"), "nan", "None", 10**20, b"x",
]  # fmt: skip


def _pairs(seed: int, n: int = 4000) -> tuple[pd.Series, pd.Series]:
    rng = np.random.default_rng(seed)
    left = [MIXED[i] for i in rng.integers(0, len(MIXED), n)]
    right = [MIXED[i] for i in rng.integers(0, len(MIXED), n)]
    # many equal pairs too, so both answers are well represented
    same = rng.random(n) < 0.4
    right = [x if s else y for x, y, s in zip(left, right, same, strict=True)]
    return pd.Series(left, dtype=object), pd.Series(right, dtype=object)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_mixed_cells_give_what_the_loop_gave(seed):
    a, b = _pairs(seed)
    assert same_cells(a, b).tolist() == loop_same_cells(a, b).tolist()


def test_typed_columns_give_what_the_loop_gave():
    rng = np.random.default_rng(5)
    n = 3000
    numbers = pd.Series(rng.normal(size=n))
    numbers[rng.random(n) < 0.1] = np.nan
    shifted = numbers + np.where(rng.random(n) < 0.5, 1e-12, 0.5)
    whole = pd.Series(rng.integers(0, 5, n), dtype="Int64")
    whole[rng.random(n) < 0.1] = pd.NA
    text = pd.Series(rng.choice(["a", " a", "b ", None, "c"], n), dtype="string")
    flags = pd.Series(rng.random(n) < 0.5)
    pairs = [
        (numbers, shifted),
        (whole, whole.astype("Float64")),
        (text, text.str.strip()),
        (flags, flags.astype(int)),
        (whole, text),
        (numbers, numbers.astype(str)),
    ]
    for a, b in pairs:
        assert same_cells(a, b).tolist() == loop_same_cells(a, b).tolist()


def test_empty_columns_and_unequal_lengths():
    empty = pd.Series([], dtype=object)
    assert same_cells(empty, empty).tolist() == []
    with pytest.raises(ValueError):
        same_cells(pd.Series([1, 2]), pd.Series([1]))


def test_a_cell_that_only_lost_its_edge_spaces_is_a_change_of_the_table():
    from logos_dataset.impact import frame_change

    before = pd.DataFrame({"seg": ["west", "WEST ", None], "n": [1, 2, 3]})
    after = pd.DataFrame({"seg": ["west", "WEST", None], "n": [1, 2, 3]})
    assert frame_change(before, after, None)["cells_by_column"] == {"seg": 1}
