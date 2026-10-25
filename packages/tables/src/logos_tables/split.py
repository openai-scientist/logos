"""The exploration split: which rows a stage may look at before the plan is sealed."""

from __future__ import annotations

import hashlib

import numpy as np
from logos_contract.artifacts import Split


def split_seed(sha256: str) -> int:
    """The seed of a table: the first eight hex digits of the sha256 of its file."""
    return int(sha256[:8], 16)


def exploration_mask(n_rows: int, split: Split) -> np.ndarray:
    """True for the exploration rows. The same seed and size give the same rows in any step."""
    return np.random.default_rng(split.seed).random(n_rows) < split.exploration_fraction


def mask_sha256(mask: np.ndarray) -> str:
    """The digest of a mask: sha256 of its bits packed eight to a byte."""
    return hashlib.sha256(np.packbits(mask).tobytes()).hexdigest()
