"""The split of rows into exploration, confirmation and reserve parts, decided by code."""

from __future__ import annotations

import hashlib
import math
from statistics import NormalDist
from typing import Literal

import numpy as np
from logos_contract.handoff import SplitKind
from logos_tables.split import split_seed
from pydantic import BaseModel

EXPLORATION, CONFIRMATION, RESERVE = 0, 1, 2
PART_NAMES = {EXPLORATION: "exploration", CONFIRMATION: "confirmation", RESERVE: "reserve"}

SplitCode = Literal["too_few_rows", "underpowered"]


class SplitDecision(BaseModel):
    kind: SplitKind
    fractions: dict[str, float]
    sizes: dict[str, int]  # expected rows of each part among the complete rows
    required_n: int  # rows the confirmation part needs
    reason: str
    code: SplitCode | None = None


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
) -> SplitDecision:
    need = required_n(effect_size, alpha, power)
    e, r = exploration_fraction, reserve_fraction

    def decision(
        kind: SplitKind, fractions: dict[str, float], reason: str, code: SplitCode | None = None
    ) -> SplitDecision:
        return SplitDecision(
            kind=kind,
            fractions=fractions,
            sizes=_sizes(n_complete, fractions),
            required_n=need,
            reason=reason,
            code=code,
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


def split_labels(n_rows: int, seed_sha256: str, decision: SplitDecision) -> np.ndarray:
    """A part label per row. The exploration rows are those of ``exploration_mask``."""
    seed = split_seed(seed_sha256)
    labels = np.full(n_rows, CONFIRMATION, dtype=np.int8)
    explore = decision.fractions.get("exploration", 0.0)
    reserve = decision.fractions.get("reserve", 0.0)
    if explore:
        is_exploration = np.random.default_rng(seed).random(n_rows) < explore
        labels[is_exploration] = EXPLORATION
    else:
        is_exploration = np.zeros(n_rows, dtype=bool)
    if reserve:
        share = reserve / (1 - explore)
        draw = np.random.default_rng([seed, 1]).random(n_rows) < share
        labels[draw & ~is_exploration] = RESERVE
    return labels


def mask_digest(labels: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(labels, dtype=np.int8).tobytes()).hexdigest()
