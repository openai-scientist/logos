"""The split of rows into exploration, confirmation and reserve parts, decided by code."""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import Literal

from logos_contract.handoff import SplitKind
from pydantic import BaseModel

SplitCode = Literal["too_few_rows", "underpowered"]


class SplitDecision(BaseModel):
    kind: SplitKind
    fractions: dict[str, float]
    sizes: dict[str, int]  # expected rows of each part among the complete rows
    required_n: int  # rows the confirmation part needs
    reason: str
    code: SplitCode | None = None
    method: Literal["random_rows", "by_unit"] = "random_rows"
    unit_column: str | None = None  # the column whose units the split keeps whole (by_unit)


def required_n(effect_size: float, alpha: float, power: float) -> int:
    """Rows for two equal groups to detect ``effect_size`` (normal approximation), both groups."""
    normal = NormalDist()
    z = normal.inv_cdf(1 - alpha / 2) + normal.inv_cdf(power)
    return 2 * math.ceil(2 * (z / effect_size) ** 2)


def _sizes(n: int, fractions: dict[str, float]) -> dict[str, int]:
    return {name: round(n * share) for name, share in fractions.items()}


def decide_split(
    n_rows: int,
    n_complete: int,
    exploring: bool,
    exploration_fraction: float,
    reserve_fraction: float,
    min_rows: int,
    effect_size: float,
    alpha: float,
    power: float,
    unit: str | None = None,
) -> SplitDecision:
    """The split of the rows. With ``unit`` (the column whose values repeat across rows) the parts
    are drawn once per unit, so no unit has rows in two parts."""
    need = required_n(effect_size, alpha, power)
    e, r = exploration_fraction, reserve_fraction

    def decision(
        kind: SplitKind, fractions: dict[str, float], reason: str, code: SplitCode | None = None
    ) -> SplitDecision:
        by_unit = unit is not None and kind != SplitKind.none
        if by_unit:
            reason += (
                f"; the parts are drawn once per unit of {unit}, so no unit has rows in two "
                "parts, and a part holds about its share of the rows, not exactly"
            )
        return SplitDecision(
            kind=kind,
            fractions=fractions,
            sizes=_sizes(n_complete, fractions),
            required_n=need,
            reason=reason,
            code=code,
            method="by_unit" if by_unit else "random_rows",
            unit_column=unit if by_unit else None,
        )

    if n_complete < min_rows:
        return decision(
            SplitKind.none,
            {"confirmation": 1.0},
            f"too few complete rows ({n_complete} of {n_rows}, at least {min_rows} needed): "
            "a limitation",
            "too_few_rows",
        )
    if exploring:
        if (1 - e - r) * n_complete >= need:
            return decision(
                SplitKind.three_way,
                {"exploration": e, "confirmation": 1 - e - r, "reserve": r},
                f"the confirmation part keeps at least {need} rows",
            )
        return decision(
            SplitKind.two_way,
            {"exploration": e, "confirmation": 1 - e},
            f"a reserve would leave the confirmation part under {need} rows",
        )
    if (1 - r) * n_complete >= need:
        return decision(
            SplitKind.two_way,
            {"confirmation": 1 - r, "reserve": r},
            f"the confirmation part keeps at least {need} rows",
        )
    return decision(
        SplitKind.none,
        {"confirmation": 1.0},
        f"a reserve would leave the confirmation part under {need} rows",
        "underpowered",
    )
