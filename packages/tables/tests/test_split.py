import hashlib

import numpy as np
from logos_contract.artifacts import Split

from logos_tables.split import exploration_mask, make_split, mask_sha256, split_seed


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
