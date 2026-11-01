import hashlib
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from logos_contract.artifacts import Split

from logos_tables.split import (
    CONFIRMATION,
    EXPLORATION,
    PART_NAMES,
    RESERVE,
    coarsest_unit,
    exploration_mask,
    make_split,
    mask_digest,
    mask_sha256,
    split_labels,
    split_seed,
    unit_numbers,
)


def _split(seed: int = 7, fraction: float = 0.3) -> Split:
    return Split(seed=seed, exploration_fraction=fraction, n_exploration=0, n_confirmation=0)


def test_the_seed_is_the_first_eight_hex_digits_of_the_file_hash():
    assert split_seed("ab" * 32) == int("abababab", 16)


def test_the_same_seed_and_size_give_the_same_rows():
    first = exploration_mask(1000, _split())
    assert np.array_equal(first, exploration_mask(1000, _split()))
    assert not np.array_equal(first, exploration_mask(1000, _split(seed=8)))
    assert 200 < first.sum() < 400


def test_the_digest_is_the_sha256_of_the_packed_bits():
    mask = np.array([True, False, True, True, False, False, False, False, True])
    assert mask_sha256(mask) == hashlib.sha256(bytes([0b10110000, 0b10000000])).hexdigest()


def test_the_digest_changes_with_one_row():
    mask = exploration_mask(500, _split())
    other = mask.copy()
    other[10] = not other[10]
    assert mask_sha256(mask) != mask_sha256(other)
    assert mask_sha256(mask) == mask_sha256(exploration_mask(500, _split()))


def test_a_made_split_is_reproducible_and_matches_the_counts(options):
    split = make_split("ab" * 32, 1000, options)
    mask = exploration_mask(1000, split)
    assert split.seed == int("abababab", 16)
    assert mask.sum() == split.n_exploration and split.n_exploration + split.n_confirmation == 1000
    assert np.array_equal(mask, exploration_mask(1000, split))
    assert 200 < split.n_exploration < 400
    assert split.mask_sha256 == mask_sha256(mask)


def test_labels_follow_the_fractions_and_the_exploration_mask():
    fractions = {"exploration": 0.2, "confirmation": 0.6, "reserve": 0.2}
    labels = split_labels(10_000, "ab" * 32, fractions)
    expected = exploration_mask(10_000, _split(int("abababab", 16), 0.2))
    assert np.array_equal(labels == EXPLORATION, expected)
    assert abs((labels == RESERVE).mean() - 0.2) < 0.02
    assert (labels == CONFIRMATION).any()
    assert set(PART_NAMES) == {EXPLORATION, CONFIRMATION, RESERVE}


def test_a_split_without_an_exploration_part_has_none():
    labels = split_labels(5_000, "ab" * 32, {"confirmation": 0.8, "reserve": 0.2})
    assert not (labels == EXPLORATION).any() and (labels == RESERVE).any()
    assert set(split_labels(100, "ab" * 32, {"confirmation": 1.0}).tolist()) == {CONFIRMATION}


def test_the_label_digest_is_the_sha256_of_the_int8_bytes_and_follows_the_labels():
    labels = np.array([0, 1, 2, 1], dtype=np.int8)
    assert mask_digest(labels) == hashlib.sha256(bytes([0, 1, 2, 1])).hexdigest()
    assert mask_digest(labels) == mask_digest(labels.astype(np.int64))
    assert mask_digest(labels) != mask_digest(labels[::-1])


# Digests computed before units were read: a table without a unit keeps its labels bit for bit.
THREE_WAY = {"exploration": 0.3, "confirmation": 0.5, "reserve": 0.2}
ROW_LEVEL_DIGESTS = {
    "three_way": "91cc8374174e35e87a62bc02aa7308038464b2e789b1ded5d7f41f380c50f61c",
    "two_way": "46387a89b582df589b73c758b8a36bb54d31b69691df50b0d19841fa7ac9491d",
    "mask": "74fee17b5f6a0546381881151d51f74c44170e220d38f46e2ab27ba604c1fd9e",
}


def _crossing(labels: np.ndarray, ids: np.ndarray) -> int:
    return int(pd.Series(labels).groupby(ids).nunique().gt(1).sum())


def test_a_table_without_a_unit_keeps_the_digests_it_had():
    assert mask_digest(split_labels(1000, "ab" * 32, THREE_WAY)) == ROW_LEVEL_DIGESTS["three_way"]
    two_way = split_labels(777, "cd" * 32, {"confirmation": 0.8, "reserve": 0.2})
    assert mask_digest(two_way) == ROW_LEVEL_DIGESTS["two_way"]
    mask = exploration_mask(1000, _split(split_seed("ab" * 32), 0.3))
    assert mask_sha256(mask) == ROW_LEVEL_DIGESTS["mask"]


def test_no_unit_has_rows_in_two_parts_when_the_split_is_by_unit():
    ids = np.repeat(np.arange(500), 2)
    by_row = split_labels(1000, "ab" * 32, THREE_WAY)
    assert _crossing(by_row, ids) > 250  # positive control: the row draw splits most pairs
    by_unit = split_labels(1000, "ab" * 32, THREE_WAY, pd.Series(ids, name="id"))
    assert _crossing(by_unit, ids) == 0
    assert set(by_unit.tolist()) == {EXPLORATION, CONFIRMATION, RESERVE}


def test_a_unit_gets_one_draw_in_the_sorted_order_of_its_text():
    units = pd.Series(["b", "a", "b", "c", "a", "c"], name="id")
    numbers, count = unit_numbers(units)
    assert numbers.tolist() == [1, 0, 1, 2, 0, 2] and count == 3
    labels = split_labels(6, "ab" * 32, THREE_WAY, units)
    draws = split_labels(3, "ab" * 32, THREE_WAY)  # one draw per unit a, b, c
    assert labels.tolist() == [draws[i] for i in numbers]


def test_a_row_without_a_unit_is_a_unit_of_its_own_and_a_number_reads_as_its_short_form():
    units = pd.Series(["a", None, "a", float("nan"), "", 7.0, "7"], name="id")
    numbers, count = unit_numbers(units)
    assert numbers.tolist() == [1, 2, 1, 3, 4, 0, 0] and count == 5


def test_the_exploration_mask_follows_the_unit_column_of_a_split_by_unit():
    ids = np.repeat(np.arange(300), 3)
    units = pd.Series(ids, name="id")
    split = make_split("ab" * 32, 900, SimpleNamespace(exploration_fraction=0.3), units)
    assert (split.method, split.unit_column) == ("by_unit", "id")
    mask = exploration_mask(900, split, units)
    assert mask_sha256(mask) == split.mask_sha256 and int(mask.sum()) == split.n_exploration
    assert _crossing(mask.astype(int), ids) == 0
    assert split.n_exploration + split.n_confirmation == 900
    with pytest.raises(ValueError, match="unit column"):
        exploration_mask(900, split)


def test_the_unit_column_is_the_coarsest_repeated_one_and_the_first_by_name_on_a_tie():
    assert coarsest_unit([]) is None
    found = [
        {"column": "pupil", "n_units": 500, "n_rows": 900},
        {"column": "school", "n_units": 20, "n_rows": 900},
        {"column": "class", "n_units": 20, "n_rows": 900},
    ]
    assert coarsest_unit(found) == "class"
