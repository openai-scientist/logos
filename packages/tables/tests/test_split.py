import hashlib

import numpy as np
import pandas as pd
import pytest
from logos_contract.artifacts import Split

from logos_tables.ops import OPS
from logos_tables.split import (
    CONFIRMATION,
    EXPLORATION,
    PART_NAMES,
    RESERVE,
    exploration_mask,
    make_split,
    mask_digest,
    mask_sha256,
    parts_shared,
    snapshot_labels,
    split_labels,
)


def _split(seed: int = 7, fraction: float = 0.3) -> Split:
    return Split(seed=seed, exploration_fraction=fraction, n_exploration=0, n_confirmation=0)


def test_the_digest_is_the_sha256_of_the_packed_bits():
    mask = np.array([True, False, True, True, False, False, False, False, True])
    assert mask_sha256(mask) == hashlib.sha256(bytes([0b10110000, 0b10000000])).hexdigest()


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


def test_the_label_digest_is_the_sha256_of_the_int8_bytes_and_follows_the_labels():
    labels = np.array([0, 1, 2, 1], dtype=np.int8)
    assert mask_digest(labels) == hashlib.sha256(bytes([0, 1, 2, 1])).hexdigest()
    assert mask_digest(labels) == mask_digest(labels.astype(np.int64))
    assert mask_digest(labels) != mask_digest(labels[::-1])


# Digests computed before units were read: a table without a unit keeps its labels bit for bit.
THREE_WAY = {"exploration": 0.3, "confirmation": 0.5, "reserve": 0.2}


def _crossing(labels: np.ndarray, ids: np.ndarray) -> int:
    return int(pd.Series(labels).groupby(ids).nunique().gt(1).sum())


def test_no_unit_has_rows_in_two_parts_when_the_split_is_by_unit():
    ids = np.repeat(np.arange(500), 2)
    by_row = split_labels(1000, "ab" * 32, THREE_WAY)
    assert _crossing(by_row, ids) > 250  # positive control: the row draw splits most pairs
    by_unit = split_labels(1000, "ab" * 32, THREE_WAY, pd.Series(ids, name="id"))
    assert _crossing(by_unit, ids) == 0
    assert set(by_unit.tolist()) == {EXPLORATION, CONFIRMATION, RESERVE}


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
    # an exact duplicate: the row id repeats too
    return pd.concat([base, again], ignore_index=True)


def test_copies_share_one_draw_and_never_cross_the_parts():
    frame = _with_copies()
    alone = split_labels(len(frame), "ab" * 32, THREE_WAY)
    assert parts_shared(alone, None, frame)["copies"] > 10  # positive control: pairs cross
    together = split_labels(len(frame), "ab" * 32, THREE_WAY, None, frame)
    assert parts_shared(together, None, frame) == {"units": 0, "copies": 0}
    assert (together[5000:5045] == together[:45]).all()


def test_a_shared_pattern_under_distinct_ids_is_not_a_copy():
    rng = np.random.default_rng(3)
    n = 4000
    latent = rng.integers(0, 8, n)  # the covariates share it, so patterns repeat above chance
    frame = pd.DataFrame(
        {f"c{j}": np.where(rng.random(n) < 0.6, latent, rng.integers(0, 8, n)) for j in range(5)}
    )
    frame.insert(0, "machine_tag", np.arange(n))  # every row is its own machine
    frame["y"] = rng.normal(size=n)
    pattern = frame.drop(columns=["machine_tag", "y"]).duplicated().sum()
    assert pattern > n // 4  # positive control: many rows repeat a pattern of covariates
    labels = split_labels(len(frame), "ab" * 32, THREE_WAY, None, frame, ["y"])
    assert np.array_equal(labels, split_labels(len(frame), "ab" * 32, THREE_WAY))
    twin = pd.concat([frame, frame.iloc[:300]], ignore_index=True)  # exact duplicates are copies
    drawn = split_labels(len(twin), "ab" * 32, THREE_WAY, None, twin, ["y"])
    assert (drawn[n:] == drawn[:300]).all()


def test_a_split_stored_without_a_copy_rule_rebuilds_to_its_digest_and_a_new_one_names_it(options):
    rng = np.random.default_rng(3)
    n = 4000
    latent = rng.integers(0, 8, n)
    frame = pd.DataFrame(
        {f"c{j}": np.where(rng.random(n) < 0.6, latent, rng.integers(0, 8, n)) for j in range(5)}
    )
    frame.insert(0, "machine_tag", np.arange(n))
    frame["y"] = rng.normal(size=n)
    sha = "ab" * 32
    stored = {"fractions": THREE_WAY, "outcomes": ["y"], "method": "random_rows"}
    # the digest a split of this table was stored with before the identity rule: pattern copies
    legacy = split_labels(n, sha, THREE_WAY, None, frame, ["y"], "pattern")
    identity = split_labels(n, sha, THREE_WAY, None, frame, ["y"])
    assert mask_digest(legacy) != mask_digest(identity)  # positive control: the rules differ here
    assert mask_digest(snapshot_labels(frame, stored, sha)) == mask_digest(legacy)
    named = {**stored, "copy_rule": "identity"}
    assert mask_digest(snapshot_labels(frame, named, sha)) == mask_digest(identity)
    assert make_split(sha, n, options, None, frame).copy_rule == "identity"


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


def test_the_same_file_and_seed_give_the_same_part_in_every_run_and_row_order():
    frame = _people()
    first = split_labels(len(frame), "ab" * 32, THREE_WAY, frame["subject"], frame)
    again = split_labels(len(frame), "ab" * 32, THREE_WAY, frame["subject"], frame)
    assert np.array_equal(first, again)
    order = np.random.default_rng(9).permutation(len(frame))
    shuffled = frame.iloc[order].reset_index(drop=True)
    moved = split_labels(len(shuffled), "ab" * 32, THREE_WAY, shuffled["subject"], shuffled)
    assert np.array_equal(moved, first[order])


def test_a_snapshot_split_labels_the_rows_as_the_stages_do():
    frame = _people()
    sha = "ab" * 32
    new = {"copy_rule": "identity", "fractions": THREE_WAY}  # a split of today names its rule
    by_unit = {"method": "by_unit", "unit_column": "subject", **new}
    assert np.array_equal(
        snapshot_labels(frame, by_unit, sha),
        split_labels(len(frame), sha, THREE_WAY, frame["subject"], frame),
    )
    rows = {"method": "random_rows", "unit_column": "subject", **new}
    assert np.array_equal(
        snapshot_labels(frame, rows, sha), split_labels(len(frame), sha, THREE_WAY, None, frame)
    )
    with pytest.raises(ValueError):
        snapshot_labels(frame, {**by_unit, "unit_column": "absent"}, sha)
