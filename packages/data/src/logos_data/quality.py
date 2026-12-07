"""Withholding small counts."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from logos_data.small import is_small


def suppress_counts(counts: Mapping[str, Any], min_cell: int) -> dict[str, Any]:
    """Replace every count between 1 and ``min_cell - 1`` by None; zero, None and a value that is
    no count (a flag, a text, a share) stay. Every small count a table answer, a finding or a
    published artifact withholds is withheld by this rule."""
    return {k: None if is_small(v, min_cell) else v for k, v in counts.items()}
