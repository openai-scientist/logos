"""The sizes code can offer as the smallest effect that matters, each with where it comes from, and
the power of the plan at each of them.

A point is never taken from an estimate of the data: it is a share of the spread of the outcome
(and, for a slope, of the exposure) as the data host released it, the size a cited card reports,
or the field's convention. The minimum detectable effect of the design is a reference beside the
points, not one of them: a margin that is what the design can detect would be set by the design.
The researcher picks a point, types their own, or says they do not know yet; in every case the
plan keeps the points and the power at each, so a result can be read at each margin."""

from __future__ import annotations

from typing import Any

from logos_engine.harness import Workspace

from logos_experiment_design import releases
from logos_experiment_design.tools.decision import (
    OUTCOME_UNITS,
    _metric,
    _numeric_exposure,
    _spread_columns,
    convention_value,
    literature_value,
)
from logos_experiment_design.workspace import hypothesis_of, limits_of, mapping, split_of

#: The shares of the spread of the outcome offered as points: small, conventional small, medium.
SD_SHARES = (0.1, 0.2, 0.5)
SD_SHARE_KIND, LITERATURE_KIND, CONVENTION_KIND = "outcome_sd_share", "literature", "convention"


def _scale(ws: Workspace, hid: str) -> tuple[float, float | None] | None:
    """The released spread of the outcome and, for a slope, the released interquartile range of
    its exposure, when the metric is in the units of the outcome and the host released them; None
    otherwise. A slope without a released range of its exposure gives no share point."""
    columns = _spread_columns(ws, hid)
    if not columns or _metric(ws, hid) not in OUTCOME_UNITS:
        return None
    sd_y = releases.released_sd(ws, columns[0])
    if not sd_y:
        return None
    if len(columns) == 1:
        return sd_y, None
    iqr_x = releases.released_iqr(ws, columns[1])
    return (sd_y, iqr_x) if iqr_x else None


def sesoi_range(ws: Workspace, hid: str) -> list[dict[str, Any]]:
    """The points of the range for ``hid``, in the units the test reads, each
    ``{id, value, kind, source}``. A share point is ``k * SD_y / IQR_x`` for a slope (the change
    in the outcome that is k standard deviations over one interquartile range of the exposure)
    and ``k * SD_y`` for a difference. A literature point that rests on indirect evidence says
    so. A point that cannot be computed is left out."""
    found: list[dict[str, Any]] = []
    if (scale := _scale(ws, hid)) is not None:
        sd_y, iqr_x = scale
        for share in SD_SHARES:
            value = share * sd_y / iqr_x if iqr_x else share * sd_y
            found.append(
                {
                    "id": f"sd_{share:g}",
                    "value": float(f"{value:.4g}"),
                    "kind": SD_SHARE_KIND,
                    "source": f"{share:g} of the spread of the outcome"
                    + (" for each interquartile range of the exposure" if iqr_x else "")
                    + ", from the spread released on the exploration rows",
                }
            )
    published, card = literature_value(ws, hid)
    if published is not None and published > 0:
        h = hypothesis_of(ws, hid) or {}
        indirect = any(
            bool((h.get(name) or {}).get("indirect"))
            for name in ("prior_effect_range", "sesoi_suggestion")
        )
        found.append(
            {
                "id": LITERATURE_KIND,
                "value": float(published),
                "kind": LITERATURE_KIND,
                "source": "the smallest effect the cited cards report"
                + (" (indirect evidence: another population or exposure)" if indirect else "")
                + (f", card {card}" if card else ""),
                **({"indirect": True} if indirect else {}),
            }
        )
    conventional, _ = convention_value(ws, hid)
    if conventional is not None and conventional > 0:
        found.append(
            {
                "id": CONVENTION_KIND,
                "value": float(conventional),
                "kind": CONVENTION_KIND,
                "source": "the conventional small effect of the field",
            }
        )
    return found


def power_curve(ws: Workspace, hid: str, points: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The power of the plan of ``hid`` at each point, with the assumptions it holds, and the
    smallest slope the design detects at ``min_power`` as a reference. The spread comes from the
    release, never from an estimate; the rows are the confirmation rows the test will read. A point
    whose power cannot be computed keeps its reason. None when there are no points."""
    if not points:
        return None
    program = mapping(ws, "programs").get(hid) or {}
    rows = (split_of(ws).get("sizes") or {}).get("confirmation")
    exposure = _numeric_exposure(ws, hid)
    columns = _spread_columns(ws, hid)
    spreads = {
        name: releases.released_sd(ws, name)
        for name in columns
        if _metric(ws, hid) == "linear_coefficient"
    }
    limits = limits_of(ws)
    reason = ""
    sd_y = sd_x = None
    if _metric(ws, hid) != "linear_coefficient" or exposure is None or len(columns) != 2:
        reason = "the power at a margin is computed for a slope of a numeric exposure only"
    elif not rows:
        reason = "the number of confirmation rows is not known yet"
    else:
        sd_y, sd_x = spreads.get(columns[0]), spreads.get(columns[1])
        if not sd_y or not sd_x:
            reason = "the spread of the outcome or of the exposure is not released yet"
    covariates = len(program.get("covariates") or [])
    curve: list[dict[str, Any]] = []
    mde = None
    if not reason:
        # the power of a slope with a continuous exposure (F test on one coefficient)
        from logos_tables.power import slope_mde, slope_power  # noqa: PLC0415

    for point in points:
        entry: dict[str, Any] = {"id": point["id"], "value": point["value"]}
        if reason:
            entry["not_computed"] = reason
        else:
            assert sd_y and sd_x
            try:
                entry["power"] = float(
                    slope_power(point["value"], int(rows), limits.alpha, covariates, sd_y, sd_x)
                )
            except ValueError as error:
                entry["not_computed"] = str(error)
        curve.append(entry)
    if not reason:
        assert sd_y and sd_x
        try:
            mde = slope_mde(int(rows), limits.alpha, limits.min_power, covariates, sd_y, sd_x)
        except ValueError:
            mde = None
    return {
        "calculator": "slope_power",
        "n": int(rows) if rows else None,
        "alpha": limits.alpha,
        "n_covariates": covariates,
        "assumptions": {
            "sd_y": sd_y,
            "sd_x": sd_x,
            "r2_y_covariates": 0.0,
            "r2_x_covariates": 0.0,
            "note": "the covariates are taken to explain none of the spread of the outcome and "
            "none of the exposure, which is conservative for the first and generous for the "
            "second",
        },
        "points": curve,
        **(
            {"mde_reference": {"value": float(f"{mde:.4g}"), "power": limits.min_power}}
            if mde is not None
            else {}
        ),
    }
