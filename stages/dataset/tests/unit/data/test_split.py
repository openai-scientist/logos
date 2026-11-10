import hashlib

import numpy as np
from logos_contract.artifacts import Split
from logos_contract.handoff import SplitKind
from logos_tables.split import (
    CONFIRMATION,
    EXPLORATION,
    RESERVE,
    exploration_mask,
    mask_digest,
    split_labels,
)

from logos_dataset.data.split import decide_split, required_n

ARGS = {
    "exploration_fraction": 0.2,
    "reserve_fraction": 0.2,
    "min_rows": 100,
    "effect_size": 0.2,
    "alpha": 0.05,
    "power": 0.8,
}
SHA = hashlib.sha256(b"file").hexdigest()


def test_required_n_small_effect():
    assert required_n(0.2, 0.05, 0.8) == 786


def test_too_few_rows_is_no_split():
    d = decide_split(50, 50, True, **ARGS)
    assert d.kind == SplitKind.none and "too few complete rows" in d.reason
    assert d.code == "too_few_rows"


def test_exploring_three_way_then_two_way():
    assert decide_split(10_000, 10_000, True, **ARGS).kind == SplitKind.three_way
    assert decide_split(1_400, 1_400, True, **ARGS).kind == SplitKind.three_way  # 840 >= 786
    small = decide_split(1_200, 1_200, True, **ARGS)  # 720 < 786
    assert small.kind == SplitKind.two_way
    assert set(small.fractions) == {"exploration", "confirmation"}


def test_question_first_split():
    d = decide_split(1_000, 1_000, False, **ARGS)  # 800 >= 786
    assert d.kind == SplitKind.two_way and set(d.fractions) == {"confirmation", "reserve"}
    low = decide_split(900, 900, False, **ARGS)
    assert low.kind == SplitKind.none and low.code == "underpowered"


def test_labels_match_exploration_mask_and_are_deterministic():
    d = decide_split(10_000, 10_000, True, **ARGS)
    labels = split_labels(10_000, SHA, d.fractions)
    spec = Split(seed=int(SHA[:8], 16), exploration_fraction=0.2, n_exploration=0, n_confirmation=0)
    assert np.array_equal(labels == EXPLORATION, exploration_mask(10_000, spec))
    assert (labels == CONFIRMATION).any()
    assert abs((labels == RESERVE).mean() - 0.2) < 0.02
    assert mask_digest(labels) == mask_digest(split_labels(10_000, SHA, d.fractions))
    other = split_labels(10_000, hashlib.sha256(b"x").hexdigest(), d.fractions)
    assert mask_digest(labels) != mask_digest(other)


def test_question_first_has_no_exploration_rows():
    d = decide_split(5_000, 5_000, False, **ARGS)
    labels = split_labels(5_000, SHA, d.fractions)
    assert not (labels == EXPLORATION).any() and (labels == RESERVE).any()


def test_a_unit_makes_the_split_by_unit_and_the_reason_names_it():
    d = decide_split(10_000, 10_000, True, **ARGS, unit="school")
    assert (d.method, d.unit_column) == ("by_unit", "school")
    assert "once per unit of school" in d.reason and "not exactly" in d.reason
    plain = decide_split(10_000, 10_000, True, **ARGS)
    assert (plain.method, plain.unit_column) == ("random_rows", None)
    assert "unit" not in plain.reason
    assert (d.kind, d.sizes, d.required_n) == (plain.kind, plain.sizes, plain.required_n)


def test_no_split_has_no_unit_to_keep_whole():
    d = decide_split(50, 50, True, **ARGS, unit="school")
    assert d.kind == SplitKind.none and d.unit_column is None and d.method == "random_rows"
