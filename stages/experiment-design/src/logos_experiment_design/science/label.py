"""What limits the label of a hypothesis.

The twin is built from released aggregates, so its spread can fall short of the data's when the
released quantiles cut the tails. Power measured on a twin of a smaller spread says little about
the data. Code states the limit in words; a hypothesis with a limit is labelled exploratory. The
power itself limits no label: it is stated beside the claim."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pandas as pd

#: The shares of power at the SESOI where the band of a diagnosis changes. A band describes the
#: power; it sets no claim.
POWER_ADEQUATE, POWER_MARGINAL = 0.8, 0.6


def power_band(power: float) -> dict[str, str]:
    """The band of the power at the SESOI, with the rule that gives it."""
    if power >= POWER_ADEQUATE:
        band = "adequate"
    else:
        band = "marginal" if power >= POWER_MARGINAL else "low"
    return {
        "label": band,
        "label_rule": f"adequate from {POWER_ADEQUATE:.2f}, marginal from {POWER_MARGINAL:.2f}, "
        "low below",
    }


def calibration_band(rate: float, mcse: float, alpha: float) -> dict[str, str]:
    """Whether the false-positive rate agrees with the level of the test within two Monte Carlo
    errors, with the rule that says so."""
    if rate - 2 * mcse > alpha:
        band = "above_level"
    else:
        band = "below_level" if rate + 2 * mcse < alpha else "calibrated"
    return {
        "label": band,
        "label_rule": f"calibrated when the level {alpha:g} lies within two Monte Carlo errors "
        "of the false-positive rate, above_level or below_level otherwise",
    }


def spread_gap(frame: pd.DataFrame, answer: dict[str, Any], names: Sequence[str]) -> dict[str, Any]:
    """The largest relative gap between the standard deviation of a numeric column among
    ``names`` on the twin and the one the release states, with the column it belongs to
    (``None`` when no such column has a released spread)."""
    worst, where = 0.0, None
    for name in names:
        column = answer["columns"].get(name) or {}
        released = column.get("sd")
        if column.get("kind") != "numeric" or not released or released <= 0:
            continue
        values = pd.to_numeric(frame[name], errors="coerce").dropna()
        if len(values) < 2:
            continue
        gap = abs(float(values.std(ddof=1)) / float(released) - 1.0)
        if where is None or gap > worst:
            worst, where = gap, name
    return {"sd_max_rel_diff": round(worst, 6), "sd_column": where}


def label_limits(*, fidelity: dict[str, Any], sd_max: float) -> list[str]:
    """The reason, if any, that the label must be exploratory: a twin column whose spread differs
    from the release by more than ``sd_max``, so its tails are cut and what it shows of the data
    is little."""
    gap = fidelity.get("sd_max_rel_diff")
    if gap is None or gap <= sd_max:
        return []
    where = f"the spread of {fidelity.get('sd_column')} on the twin differs from the release by "
    return [
        f"{where}{gap:.0%}, above {sd_max:.0%}: the twin cuts the tails, so its power says "
        "little about the data"
    ]
