"""What limits the label of a hypothesis beyond the diagnosed power itself.

The twin is built from released aggregates, so its spread can fall short of the data's when the
released quantiles cut the tails. Power measured on a twin of a smaller spread says little about
the data. The power itself is a Monte Carlo estimate, so a value just above ``min_power`` may lie
below it. Code states each limit in words; a hypothesis with a limit is labelled exploratory."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pandas as pd

from logos_experiment_design.science.noncentrality import scaled_power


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


def label_limits(
    *,
    power: float,
    mcse: float,
    reps: int,
    min_power: float,
    mcse_factor: float,
    fidelity: dict[str, Any],
    sd_max: float,
    alpha: float | None = None,
) -> list[str]:
    """The reasons, besides a power below ``min_power``, that the label must be exploratory.

    With ``alpha`` (a test, not an equivalence), a spread gap also counts when it alone would take
    the power below ``min_power``: a real standard deviation larger by the gap, in the outcome or
    the exposure, cuts the noncentrality by at least a factor of one minus the gap."""
    found: list[str] = []
    if power >= min_power and power - mcse_factor * mcse < min_power:
        found.append(
            f"the diagnosed power {power:.3f} clears min_power {min_power} by less than "
            f"{mcse_factor:g} Monte Carlo error ({mcse:.3f} over {reps} repetitions), so the true "
            "power may lie below it"
        )
    gap = fidelity.get("sd_max_rel_diff")
    if gap is None:
        return found
    where = f"the spread of {fidelity.get('sd_column')} on the twin differs from the release by "
    if gap > sd_max:
        found.append(
            f"{where}{gap:.0%}, above {sd_max:.0%}: the twin cuts the tails, so its power says "
            "little about the data"
        )
    elif alpha is not None and power >= min_power:
        loss = scaled_power(power, alpha, max(0.0, 1.0 - gap), reps)
        if loss < min_power:
            found.append(
                f"{where}{gap:.0%}: with a real spread that much larger the power falls from "
                f"{power:.3f} to {loss:.3f}, below min_power {min_power}"
            )
    return found
