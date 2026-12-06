"""Adjustment of p-values for the number of tests made."""

from __future__ import annotations

from collections.abc import Sequence


def holm(p_values: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p-values, in the order of the input."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted


def holm_by_group(p_values: Sequence[float], groups: Sequence[str]) -> list[float]:
    """Holm's step-down over null hypotheses of which at most one in each group can be true,
    adjusted p-values in the order of the input.

    The nulls of one hypothesis exclude each other when they are cells of a partition of its
    parameter (no effect, an effect outside the margin, an effect inside it): Finner and
    Strassburger (2002). At each step the divisor is the number of nulls that can still be true
    together, which is the number of groups that hold a null not yet rejected (Shaffer 1986). It
    is closed testing with Bonferroni tests of each intersection, so the familywise error over
    every null stays at the level whatever the dependence. With one null per group it is Holm.
    """
    if len(p_values) != len(groups):
        raise ValueError("every p value needs a group")
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    adjusted = [0.0] * len(p_values)
    running = 0.0
    for rank, index in enumerate(order):
        open_groups = len({groups[i] for i in order[rank:]})
        running = max(running, min(1.0, open_groups * p_values[index]))
        adjusted[index] = running
    return adjusted
