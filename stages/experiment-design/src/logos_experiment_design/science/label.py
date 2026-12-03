"""What limits the label of a hypothesis.

The twin is built from released aggregates, so its spread can fall short of the data's when the
released quantiles cut the tails. Power measured on a twin of a smaller spread says little about
the data. Code states the limit in words; a hypothesis with a limit is labelled exploratory. The
power itself limits no label: it is stated beside the claim."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pandas as pd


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
