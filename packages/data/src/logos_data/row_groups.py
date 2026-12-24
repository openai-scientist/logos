"""The distinct rows of a table of codes, as ``np.unique(codes, axis=0)`` finds them.

NumPy sorts whole rows with the interpreter held: on a million rows each call stopped every other
request of the server for seconds. Here the columns are read one after another into one number for
each row, which pandas groups with the interpreter free, several times faster."""

from __future__ import annotations

import numpy as np
import pandas as pd

#: The numbers a row may take before they are counted again from 0 (they are 64-bit).
_ROOM = 2**62


def row_groups(codes: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The distinct rows of ``codes`` (whole numbers from 0, or true and false) in the order of
    their columns, for each row the place of its own among them, and how many rows each has."""
    rows = len(codes)
    key, size = np.zeros(rows, dtype=np.int64), 1
    for column in codes.T if rows else ():
        width = int(column.max()) + 1
        if size * width >= _ROOM:
            key, seen = pd.factorize(key, sort=True)
            size = len(seen)
        key = key * width + column
        size *= width
    places, seen = pd.factorize(key, sort=True)
    first = np.empty(len(seen), dtype=np.int64)
    first[places[::-1]] = np.arange(rows)[::-1]
    return codes[first], places, np.bincount(places, minlength=len(seen))
