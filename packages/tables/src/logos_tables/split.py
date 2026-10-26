"""The exploration split: which rows a stage may look at before the plan is sealed."""

from __future__ import annotations

import hashlib

import numpy as np
from logos_contract.artifacts import Split

from logos_tables.options import ProfileOptions


def split_seed(sha256: str) -> int:
    """The seed of a table: the first eight hex digits of the sha256 of its file."""
    return int(sha256[:8], 16)


def exploration_mask(n_rows: int, split: Split) -> np.ndarray:
    """True for the exploration rows. The same seed and size give the same rows in any step."""
    return np.random.default_rng(split.seed).random(n_rows) < split.exploration_fraction


def mask_sha256(mask: np.ndarray) -> str:
    """The digest of a mask: sha256 of its bits packed eight to a byte."""
    return hashlib.sha256(np.packbits(mask).tobytes()).hexdigest()


def make_split(sha256: str, n_rows: int, options: ProfileOptions) -> Split:
    """The split of a table of ``n_rows`` rows, counted from the mask itself."""
    draft = Split(
        seed=split_seed(sha256),
        exploration_fraction=options.exploration_fraction,
        n_exploration=0,
        n_confirmation=0,
    )
    mask = exploration_mask(n_rows, draft)
    n_exploration = int(mask.sum())
    return draft.model_copy(
        update={
            "n_exploration": n_exploration,
            "n_confirmation": n_rows - n_exploration,
            "mask_sha256": mask_sha256(mask),
        }
    )
