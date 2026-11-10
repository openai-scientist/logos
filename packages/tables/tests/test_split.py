import hashlib
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from logos_contract.artifacts import Split

from logos_tables.ops import OPS
from logos_tables.relations import Rows, _part_rows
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
    parts_shared,
    split_labels,
    split_seed,
    unit_numbers,
)
from logos_tables.units import unit_candidates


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


def _people(n_people: int = 500, rows: int = 2, seed: int = 3) -> pd.DataFrame:
    """People with ``rows`` rows each under ``subject``: a person's sex and birth year stay the
    same, the measure changes from row to row."""
    rng = np.random.default_rng(seed)
    who = np.repeat(np.arange(n_people), rows)
    return pd.DataFrame(
        {
            "subject": [f"p{i}" for i in who],
            "sex": np.where(rng.random(n_people) < 0.5, "f", "m")[who],
            "birth_year": rng.integers(1950, 2005, n_people)[who],
            "gender": rng.choice(["a", "b"], len(who)),
            "score": rng.normal(size=len(who)),
        }
    )


def test_a_repeated_person_is_a_unit_whatever_the_column_is_called():
    found = unit_candidates(_people())
    assert [(u["column"], u["n_units"], u["n_rows"]) for u in found] == [("subject", 500, 1000)]


def test_a_column_with_two_values_whose_other_columns_vary_is_no_unit():
    frame = _people().drop(columns=["subject"])
    assert unit_candidates(frame) == []  # gender repeats, and no other column is constant in it
    assert unit_candidates(_people(), identifiers=["subject"]) == []


def test_a_grouping_of_a_finer_repeating_column_is_no_unit():
    frame = _people()
    frame["age"] = frame["birth_year"].map(lambda y: 2024 - y)
    frame["age_group"] = frame["age"] // 10
    frame["band_label"] = "g" + frame["age_group"].astype(str)
    frame["band_code"] = frame["age_group"] * 2
    found = [u["column"] for u in unit_candidates(frame)]
    assert "subject" in found
    assert "age_group" not in found
    assert "band_label" not in found


def test_a_person_found_from_the_data_never_has_rows_in_two_parts():
    frame = _people()
    units = frame["subject"]
    by_row = split_labels(len(frame), "ab" * 32, THREE_WAY)
    assert parts_shared(by_row, units)["units"] > 250  # positive control: rows drawn alone
    by_unit = split_labels(len(frame), "ab" * 32, THREE_WAY, units, frame)
    assert parts_shared(by_unit, units, frame) == {"units": 0, "copies": 0}


def _with_copies() -> pd.DataFrame:
    rng = np.random.default_rng(5)
    base = pd.DataFrame(
        {
            "row_id": np.arange(5000),
            "age": rng.integers(18, 80, 5000),
            "pay": rng.normal(50, 10, 5000).round(3),
            "hours": rng.normal(40, 5, 5000).round(3),
        }
    )
    again = base.iloc[:45].copy()
    again["row_id"] = np.arange(5000, 5045)  # the same record entered again under a new number
    return pd.concat([base, again], ignore_index=True)


def test_copies_share_one_draw_and_never_cross_the_parts():
    frame = _with_copies()
    alone = split_labels(len(frame), "ab" * 32, THREE_WAY)
    assert parts_shared(alone, None, frame)["copies"] > 10  # positive control: pairs cross
    together = split_labels(len(frame), "ab" * 32, THREE_WAY, None, frame)
    assert parts_shared(together, None, frame) == {"units": 0, "copies": 0}
    assert (together[5000:5045] == together[:45]).all()


def _copies_with_outcome(changed: bool) -> pd.DataFrame:
    """A table with copies; an outcome that is the same in a copy, or that differs in every copy."""
    frame = _with_copies()
    frame["y"] = (frame["pay"] // 10).astype(int)
    if changed:
        frame.loc[5000:, "y"] += 1
    return frame


def test_the_value_of_an_outcome_moves_no_row_between_parts():
    same, other = _copies_with_outcome(False), _copies_with_outcome(True)
    whole = [split_labels(len(f), "ab" * 32, THREE_WAY, None, f) for f in (same, other)]
    assert not np.array_equal(*whole)  # positive control: read as a column it changes the draw
    blind = [split_labels(len(f), "ab" * 32, THREE_WAY, None, f, ["y"]) for f in (same, other)]
    assert np.array_equal(*blind)
    assert parts_shared(blind[1], None, other, ["y"]) == {"units": 0, "copies": 0}


def test_the_rows_of_a_part_are_those_of_the_split_that_left_the_outcome_out():
    other = _copies_with_outcome(True)
    fractions = {"exploration": 0.3, "confirmation": 0.5, "reserve": 0.2}
    expected = split_labels(len(other), "ab" * 32, fractions, None, other, ["y"]) == EXPLORATION
    asked = {"seed_sha256": "ab" * 32, "fractions": fractions, "parts": ["exploration"]}
    blind = _part_rows(other, Rows.model_validate({**asked, "outcomes": ["y"]}))
    assert blind.index.tolist() == other.index[expected].tolist()
    # positive control: the rows differ when the outcome is read as a column
    whole = _part_rows(other, Rows.model_validate(asked))
    assert whole.index.tolist() != blind.index.tolist()


def test_the_complete_operation_draws_the_same_rows_whatever_the_outcome_holds():
    split = {"seed_sha256": "ab" * 32, "fractions": THREE_WAY, "outcomes": ["y"]}
    asked = {"groups": [["pay"]], "split": split}
    same = OPS["complete"](_copies_with_outcome(False), asked)
    other = OPS["complete"](_copies_with_outcome(True), asked)
    assert same["mask_digest"] == other["mask_digest"]
    assert other["overlap"] == {"units": 0, "copies": 0}
    plain = {"groups": [["pay"]], "split": {k: v for k, v in split.items() if k != "outcomes"}}
    assert (
        OPS["complete"](_copies_with_outcome(False), plain)["mask_digest"]
        != OPS["complete"](_copies_with_outcome(True), plain)["mask_digest"]
    )  # positive control


def test_a_copy_under_another_unit_keeps_both_units_in_one_part():
    frame = _with_copies()
    frame["site"] = [f"s{i % 400}" for i in range(len(frame))]
    labels = split_labels(len(frame), "ab" * 32, THREE_WAY, frame["site"], frame)
    assert parts_shared(labels, frame["site"], frame) == {"units": 0, "copies": 0}
    assert (labels[5000:5045] == labels[:45]).all()


def test_a_table_without_copies_keeps_its_digests_when_the_table_is_given():
    frame = _with_copies().iloc[:5000]
    labels = split_labels(len(frame), "ab" * 32, THREE_WAY, None, frame)
    assert mask_digest(labels) == mask_digest(split_labels(len(frame), "ab" * 32, THREE_WAY))
    ids = np.repeat(np.arange(500), 2)
    people = pd.DataFrame({"id": ids, "x": np.random.default_rng(1).normal(size=1000)})
    with_frame = split_labels(1000, "ab" * 32, THREE_WAY, people["id"], people)
    assert mask_digest(with_frame) == mask_digest(
        split_labels(1000, "ab" * 32, THREE_WAY, people["id"])
    )


def test_rows_that_repeat_only_by_chance_are_not_copies():
    rng = np.random.default_rng(2)
    survey = pd.DataFrame({f"q{j}": rng.integers(0, 2, 3000) for j in range(3)})
    assert (
        split_labels(3000, "ab" * 32, THREE_WAY, None, survey).tolist()
        == split_labels(3000, "ab" * 32, THREE_WAY).tolist()
    )


def test_the_same_file_and_seed_give_the_same_part_in_every_run_and_row_order():
    frame = _people()
    first = split_labels(len(frame), "ab" * 32, THREE_WAY, frame["subject"], frame)
    again = split_labels(len(frame), "ab" * 32, THREE_WAY, frame["subject"], frame)
    assert np.array_equal(first, again)
    order = np.random.default_rng(9).permutation(len(frame))
    shuffled = frame.iloc[order].reset_index(drop=True)
    moved = split_labels(len(shuffled), "ab" * 32, THREE_WAY, shuffled["subject"], shuffled)
    assert np.array_equal(moved, first[order])


def test_a_floor_of_units_leaves_a_few_sites_out_of_the_choice():
    found = [
        {"column": "site", "n_units": 4, "n_rows": 2000},
        {"column": "subject", "n_units": 500, "n_rows": 2000},
    ]
    assert coarsest_unit(found) == "site"
    assert coarsest_unit(found, min_units=30) == "subject"
    assert coarsest_unit(found[:1], min_units=30) is None


def test_the_copies_of_one_table_are_checked_once_across_split_calls(monkeypatch):
    from logos_tables import split as split_module

    calls = []
    real = split_module.copy_classes
    monkeypatch.setattr(
        split_module, "copy_classes", lambda *a, **k: calls.append(1) or real(*a, **k)
    )
    frame = _with_copies()
    first = split_labels(len(frame), "ab" * 32, THREE_WAY, None, frame)
    again = split_labels(len(frame), "ab" * 32, THREE_WAY, None, frame)
    parts_shared(first, None, frame)
    assert np.array_equal(first, again) and len(calls) == 1
    # Another table with other copies gets its own classes, not the kept ones.
    other = _with_copies().iloc[10:].reset_index(drop=True)
    other_labels = split_labels(len(other), "ab" * 32, THREE_WAY, None, other)
    assert len(calls) == 2 and parts_shared(other_labels, None, other)["copies"] == 0
    assert len(calls) == 2
