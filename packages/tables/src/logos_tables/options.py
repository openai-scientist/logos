"""The settings profiling and the split read, named so that any settings model can supply them."""

from __future__ import annotations

from typing import Protocol


class ProfileOptions(Protocol):
    min_cell: int
    high_missing: float
    max_levels: int
    text_codes_max: int
    numeric_share: float
    ordinal_max_levels: int
    exploration_fraction: float
    max_unpacked_bytes: int
