"""What the real data does to the power the twin measured.

The twin holds the exposure and each covariate with their own distributions and the rank
correlations among the numeric ones, but a categorical covariate enters the twin only through the
rank of its level codes. When the exposure depends on such a covariate, the real standard error of
its coefficient is larger than the twin's, by the square root of the ratio of the variance
inflation factors (VIF, ``1 / (1 - R squared)`` of the exposure on its covariates). A standard
error larger by a factor ``f`` cuts the noncentrality of the test, ``z_(1 - alpha / 2) + z_power``,
by ``f``, so the power at the SESOI follows in closed form from the twin's power. The same cut
follows from a twin standard deviation that falls short of the real one. The closed form is exact
for a linear model with a normal statistic and approximate for any other family."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd
from logos_tables.relations import exposure_r2
from scipy import stats

#: The R squared at which the VIF is taken as unbounded: it keeps the ratio finite.
R2_CEILING = 0.999999


def variance_ratio(real_r2: float, twin_r2: float) -> float:
    """The VIF of the real data over the VIF of the twin, never below 1: the twin's own structure
    is the floor, and a ratio below 1 would raise a power the release cannot vouch for."""
    ratio = (1.0 - min(twin_r2, R2_CEILING)) / (1.0 - min(real_r2, R2_CEILING))
    return max(1.0, ratio)


def scaled_power(power: float, alpha: float, factor: float, reps: int) -> float:
    """The power after the noncentrality is multiplied by ``factor``. ``power`` is clipped half a
    replicate from 0 and 1, so a measured 1.0 gives the lowest power it can stand for."""
    edge = 0.5 / max(1, reps)
    z_alpha = stats.norm.ppf(1.0 - alpha / 2.0)
    noncentrality = z_alpha + stats.norm.ppf(min(max(power, edge), 1.0 - edge))
    return float(stats.norm.cdf(noncentrality * factor - z_alpha))


def detectable_effect(
    sesoi: float, power: float, alpha: float, target_power: float, reps: int
) -> float | None:
    """The smallest effect a two-sided test of level ``alpha`` detects with ``target_power``,
    given the ``power`` it has at ``sesoi``. The noncentrality of the test is proportional to the
    effect, so the effect that reaches the target is the SESOI times the ratio of the two
    noncentralities. ``power`` is clipped half a replicate from 0 and 1 as in ``scaled_power``.
    None when the power is so low that the test has no positive noncentrality to scale."""
    edge = 0.5 / max(1, reps)
    z_alpha = stats.norm.ppf(1.0 - alpha / 2.0)
    have = z_alpha + stats.norm.ppf(min(max(power, edge), 1.0 - edge))
    need = z_alpha + stats.norm.ppf(target_power)
    return float(sesoi * need / have) if have > 0 else None


def twin_r2(frame: pd.DataFrame, answer: dict[str, Any], fit: dict[str, Any]) -> float | None:
    """The R squared of the exposure on the covariates of ``fit`` among the rows of the twin
    ``frame`` (text cells; numeric columns are read as numbers), as the release computes it."""
    numeric = {
        n: answer["columns"][n]["kind"] == "numeric" for n in [fit["exposure"], *fit["covariates"]]
    }

    def read(name: str) -> pd.Series:
        column = frame[name]
        return pd.to_numeric(column, errors="coerce") if numeric[name] else column

    result = exposure_r2(read(fit["exposure"]), {n: read(n) for n in fit["covariates"]}, numeric)
    return None if result is None else result[0]


def collinearity_entry(
    entry: dict[str, Any],
    alpha: float,
    fit: dict[str, Any],
    released: dict[str, Any] | None,
    twin: float | None,
) -> None:
    """Replace ``entry["power"]["value"]`` by the power the real VIF leaves, and record the twin's
    own value, the two R squared values and the ratio. ``released`` is the ``exposure_r2`` answer
    of the release and ``twin`` the twin's R squared. Without both, the power stays and a note says
    why."""
    power = entry["power"]
    if released is None or released.get("r2") is None or twin is None:
        entry["notes"].append(
            f"power not adjusted for the collinearity of {fit['exposure']} with its covariates: "
            "the release holds no R squared for it"
        )
        return
    ratio = variance_ratio(float(released["r2"]), twin)
    entry["collinearity"] = {
        "exposure": fit["exposure"],
        "covariates": list(fit["covariates"]),
        "r2_release": float(released["r2"]),
        "r2_twin": twin,
        "n_release": int(released["n"]),
        "variance_ratio": ratio,
        "twin_power": power["value"],
    }
    if ratio <= 1.0:
        return
    factor = 1.0 / math.sqrt(ratio)
    reps = int(power["reps"])
    value = scaled_power(power["value"], alpha, factor, reps)
    mcse = (
        abs(
            scaled_power(power["value"] + power["mcse"], alpha, factor, reps)
            - scaled_power(power["value"] - power["mcse"], alpha, factor, reps)
        )
        / 2.0
    )
    power["twin_value"] = power["value"]
    power["value"], power["mcse"] = value, mcse
    entry["notes"].append(
        f"power {power['twin_value']:.3f} on the twin becomes {value:.3f}: {fit['exposure']} "
        f"explains {released['r2']:.3f} of its variance with its covariates in the release and "
        f"{twin:.3f} in the twin, so its coefficient has a variance {ratio:.2f} times larger"
    )
