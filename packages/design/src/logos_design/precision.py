"""The precision a design can expect before it runs (Lakens 2022, "accuracy").

The half-width of the interval of the plan's level (``z``) from aggregates only: group sizes, the
spread of the outcome or the share of cases. No relation between the outcome and anything else is
read, so a blind analysis stays blind. Method comparisons get their precision from the dry run
(``pending``)."""

from __future__ import annotations

import math

from logos_design.model import Precision

Z95 = 1.959963984540054


def mean_difference(
    sd: float, n_a: int, n_b: int, z: float = Z95, design_effect: float = 1.0
) -> float:
    if sd < 0 or n_a < 1 or n_b < 1:
        raise ValueError("needs a spread of at least 0 and one row in each group")
    return z * sd * math.sqrt(design_effect * (1 / n_a + 1 / n_b))


def risk_difference(
    n_a: int, n_b: int, p_a: float = 0.5, p_b: float = 0.5, z: float = Z95,
    design_effect: float = 1.0,
) -> float:  # fmt: skip
    """Half-width for a difference in proportions; 0.5 when the shares are unknown is the widest."""
    if n_a < 1 or n_b < 1 or not (0 <= p_a <= 1 and 0 <= p_b <= 1):
        raise ValueError("needs one row in each group and shares between 0 and 1")
    return z * math.sqrt(design_effect * (p_a * (1 - p_a) / n_a + p_b * (1 - p_b) / n_b))


def planning_share(p: float, rows: int, z: float = Z95) -> float:
    """The share a binary outcome's precision is planned with: the end of its 95% Wilson
    interval nearest 0.5, over the ``rows`` it was counted on. A share read on few rows can be
    low by chance, and a share further from 0.5 promises a narrower interval and more power than
    the study will have; the end nearest 0.5 keeps the promise from being too high (a
    conservative planning value, as Browne 1995 does for a pilot's spread)."""
    if rows < 1 or not 0 <= p <= 1:
        raise ValueError("needs one row and a share between 0 and 1")
    middle = (p + z * z / (2 * rows)) / (1 + z * z / rows)
    half = z * math.sqrt(p * (1 - p) / rows + z * z / (4 * rows * rows)) / (1 + z * z / rows)
    low, high = middle - half, middle + half
    return 0.5 if low <= 0.5 <= high else high if high < 0.5 else low


def mean(sd: float, n: int, design_effect: float = 1.0, z: float = Z95) -> float:
    if sd < 0 or n < 1 or design_effect <= 0:
        raise ValueError("needs a spread of at least 0, one row and a positive design effect")
    return z * sd * math.sqrt(design_effect / n)


def proportion(n: int, p: float = 0.5, design_effect: float = 1.0, z: float = Z95) -> float:
    if n < 1 or not 0 <= p <= 1 or design_effect <= 0:
        raise ValueError("needs one row, a share between 0 and 1 and a positive design effect")
    return z * math.sqrt(design_effect * p * (1 - p) / n)


#: What the expected half-width of two groups is made of, said beside it.
PLANNING_FIGURE = (
    "A planning figure from the size and spread of the two groups, before anything is held equal; "
    "the interval of the result comes from the method itself."
)


def alike(rows: int, units: int, icc: float, design_effect: float) -> str:
    """What rows that repeat their units cost, in plain words."""
    return (
        f"The {rows} rows come from {units} units, and rows of one unit are alike (intraclass "
        f"correlation {icc:.2g}, read on the exploration rows without their groups): they tell as "
        f"much as {rows / design_effect:.0f} independent rows, which makes the interval "
        f"{math.sqrt(design_effect):.2g} times as wide."
    )


def judged(half_width: float, sesoi: float | None, justification: str) -> Precision:
    """Whether the expected half-width can separate 'meaningful' from 'equivalent': it must be
    smaller than the smallest difference that matters."""
    if sesoi is None:
        return Precision(
            justification=justification,
            half_width=half_width,
            enough=None,
            note=f"Expected half-width {half_width:.3g}; no smallest difference to judge it by.",
        )
    enough = half_width < sesoi
    note = (
        f"Expected half-width {half_width:.3g} is below {sesoi:g}: the plan can tell "
        "'meaningful' from 'equivalent'."
        if enough
        else f"Expected half-width {half_width:.3g} is not below {sesoi:g}: the result will "
        "likely be inconclusive."
    )
    return Precision(justification=justification, half_width=half_width, enough=enough, note=note)


def pending(justification: str) -> Precision:
    return Precision(
        justification=justification,
        note="Estimated from the dry run: the spread of the metric difference across folds.",
    )
