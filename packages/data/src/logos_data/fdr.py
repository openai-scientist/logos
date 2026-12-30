"""The false discovery rate: the Benjamini-Hochberg step-up procedure (Benjamini and Hochberg 1995),
the one place it is computed.

A test is kept at a level ``q`` exactly when its adjusted p-value is at most ``q``, so a
decision and a table of adjusted p-values never disagree.
"""

from __future__ import annotations

from collections.abc import Sequence


def benjamini_hochberg(p_values: Sequence[float], family: int = 0) -> list[float]:
    """The Benjamini-Hochberg adjusted p-value of each test, in the order given: the smallest
    ``p * m / rank`` over its rank and every higher one, capped at 1. Empty for no tests.
    ``family``: how many tests were made, when more than are given: the rest count as p = 1."""
    given = len(p_values)
    p_values = [*p_values, *[1.0] * (family - given)]
    count = len(p_values)
    if any(not (0.0 <= p <= 1.0) for p in p_values):  # also refuses nan
        raise ValueError("a p-value is a number between 0 and 1")
    order = sorted(range(count), key=lambda i: p_values[i])
    adjusted = [0.0] * count
    running = 1.0
    for rank in range(count, 0, -1):
        i = order[rank - 1]
        running = min(running, p_values[i] * count / rank)
        adjusted[i] = running
    return adjusted[:given]
