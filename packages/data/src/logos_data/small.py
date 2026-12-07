"""What a small count is, as the moved checks of the tables package ask it."""

from __future__ import annotations

from typing import Any


def is_count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def is_small(value: Any, min_cell: int) -> bool:
    """Whether ``value`` is a count between 1 and ``min_cell - 1``."""
    return is_count(value) and 0 < value < min_cell
