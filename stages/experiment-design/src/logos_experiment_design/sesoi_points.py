"""The sizes code can offer as the smallest effect that matters, each with where it comes from, and
the power of the plan at each of them.

A point is never taken from an estimate of the data: it is a share of the spread of the outcome
(and, for a slope, of the exposure) as the data host released it, the size a cited card reports,
or the field's convention. The minimum detectable effect of the design is a reference beside the
points, not one of them: a margin that is what the design can detect would be set by the design.
The researcher picks a point, types their own, or says they do not know yet; in every case the
plan keeps the points and the power at each, so a result can be read at each margin."""

from __future__ import annotations

import math
from typing import Any

from logos_engine.harness import Workspace

from logos_experiment_design import releases
from logos_experiment_design.tools.decision import (
    OUTCOME_UNITS,
    _metric,
    _numeric_exposure,
    _spread_columns,
    capped_correlation,
    convention_value,
    literature_value,
)
from logos_experiment_design.workspace import (
    diagnosis_alpha,
    limits_of,
    mapping,
    part_rows,
    population_rows,
    shown_levels,
    variables_of,
)

#: The shares of the spread of the outcome offered as points: small, conventional small, medium.
SD_SHARES = (0.1, 0.2, 0.5)
SD_SHARE_KIND, LITERATURE_KIND, CONVENTION_KIND = "outcome_sd_share", "literature", "convention"


def _slope_exposure(ws: Workspace, hid: str) -> str | None:
    """The numeric exposure of ``hid`` when its metric is a slope per unit of it, else None."""
    return _numeric_exposure(ws, hid) if _metric(ws, hid) == "linear_coefficient" else None


def _scale(ws: Workspace, hid: str) -> tuple[tuple[float, float | None] | None, str]:
    """The released spread of the outcome and, for a slope, the released interquartile range of
    its exposure on the scale the program uses, when the metric is in the units of the outcome and
    the host released them; else None with the reason a share point of a slope cannot be offered
    ("" when the metric has no share point at all). A slope is per unit of the exposure the
    program regresses on: with that exposure transformed, or without a released range, a share
    of the spread of the outcome would be read in the wrong units, so there is no share point."""
    if _metric(ws, hid) not in OUTCOME_UNITS:
        return None, ""
    slope_on = _slope_exposure(ws, hid)
    columns = _spread_columns(ws, hid)
    if slope_on is not None and len(columns) == 1:
        return None, (
            f"not computed: the slope is per unit of {slope_on} as the program transforms it, and "
            "the spread of the exposure on that scale is not released, so a share of the outcome "
            "would be read in the wrong units"
        )
    if not columns:
        return None, ""
    sd_y = releases.released_sd(ws, columns[0])
    if not sd_y:
        return None, ""
    if len(columns) == 1:
        return (sd_y, None), ""
    iqr_x = releases.released_iqr(ws, columns[1])
    if not iqr_x:
        return None, (
            f"not computed: the interquartile range of {columns[1]} is not released yet, so the "
            "slope has no share of the outcome per unit of the exposure"
        )
    return (sd_y, iqr_x), ""


def share_gap(ws: Workspace, hid: str) -> str | None:
    """Why the share points of ``hid`` are not in its range, when code could name a reason."""
    return _scale(ws, hid)[1] or None


def sesoi_range(ws: Workspace, hid: str) -> list[dict[str, Any]]:
    """The points of the range for ``hid``, in the units the test reads, each
    ``{id, value, kind, source}``. A share point is ``k * SD_y / IQR_x`` for a slope (the change
    in the outcome that is k standard deviations over one interquartile range of the exposure)
    and ``k * SD_y`` for a difference. A literature point that rests on indirect evidence says
    so. A point that cannot be computed is left out."""
    found: list[dict[str, Any]] = []
    if (scale := _scale(ws, hid)[0]) is not None:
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
    published, card, indirect = literature_value(ws, hid)
    if published is not None and published > 0:
        found.append(
            {
                "id": LITERATURE_KIND,
                "value": float(published),
                "kind": LITERATURE_KIND,
                "source": "the smallest effect the cited cards report"
                + (" (indirect evidence: another population or exposure)" if indirect else "")
                + (f", card {card}" if card else ""),
                **({"indirect": True} if indirect else {}),
                **({"card_id": card} if card else {}),
            }
        )
    conventional, _ = convention_value(ws, hid)
    if conventional is not None and conventional > 0:
        found.append(
            {
                "id": CONVENTION_KIND,
                "value": float(conventional),
                "kind": CONVENTION_KIND,
                "source": "the conventional small effect of the field"
                + (
                    ", used because the cited card reports a larger effect than a small one"
                    if capped_correlation(ws, hid) is not None
                    else ""
                ),
            }
        )
    return found


def _covariate_df(ws: Workspace, program: dict[str, Any]) -> tuple[int, str]:
    """The degrees of freedom the covariates of ``program`` use in the model: one for a numeric
    covariate, the released levels less one for a categorical one (a merged group of rare levels
    is one level). A categorical covariate whose levels are not released counts one, and the note
    says the power is an approximation to that extent."""
    variables = variables_of(ws)
    total, unknown = 0, []
    for name in program.get("covariates") or []:
        if (variables.get(name) or {}).get("type") == "numeric":
            total += 1
            continue
        column = shown_levels(ws, name)
        if column is None:
            total += 1
            unknown.append(name)
            continue
        merged = 1 if (column.get("merged") or {}).get("count") else 0
        levels = len(column.get("levels") or []) + merged
        total += max(levels - 1, 1)
    note = (
        "the levels of " + ", ".join(unknown) + " are not released, so each counts one degree of "
        "freedom and the power is an approximation"
        if unknown
        else "a categorical covariate counts its released levels less one"
    )
    return total, note


#: What the power says while the share of the exposure its covariates explain is not known.
UPPER_BOUND = (
    "the power shown is an optimistic upper bound under the other assumptions: "
    "the exposure's spread left after "
    "the covariates is smaller than the one used"
)


def _exposure_r2(ws: Workspace, hid: str) -> tuple[float, str]:
    """The share of the exposure the covariates of the main program explain, as the data host
    released it (0 with the reason when no release holds it): the standard error of the slope
    rests on the exposure left once they are taken out, not on its marginal spread."""
    from logos_experiment_design.plan import main_program  # noqa: PLC0415

    program = main_program(ws, hid)
    if program is None:
        return 0.0, f"the main program is not built yet; {UPPER_BOUND}"
    if not program.covariates:
        return 0.0, "the program has no adjustment covariates"
    args = releases.relations_args(ws, program.model_dump(mode="json"))
    fit_args = args.get("exposure_fit") or {}
    if set(fit_args.get("covariates") or []) != set(program.covariates):
        return 0.0, f"the data host could not fit every adjustment covariate; {UPPER_BOUND}"
    entry = releases.find_release(ws, args)
    fit = (releases.answer_of(ws, entry["id"]).get("exposure_r2") or {}) if entry else {}
    if fit.get("r2") is None:
        return (
            0.0,
            f"how much of the exposure its covariates explain is not released yet; {UPPER_BOUND}",
        )
    parts = " and ".join(releases.released_parts(ws)) or "the unsplit table"
    return float(fit["r2"]), f"released by the data host on {fit['n']} complete rows from {parts}"


def _program_rows(ws: Workspace, hid: str) -> tuple[int | None, str]:
    """The confirmation rows the program of ``hid`` will use: the complete rows of the part, kept
    in the share its levels filter keeps of the rows the releases read when that is counted."""
    rows = part_rows(ws, "confirmation", complete=True)
    if not rows:
        return rows, ""
    counts = population_rows(ws, hid)
    if counts and (counts["kept"] + counts["left_out"]) > 0:
        share = counts["kept"] / (counts["kept"] + counts["left_out"])
        return int(rows * share), "the rows its population filter keeps, by the share kept so far"
    return rows, "the complete confirmation rows, before any population filter of the program"


def power_curve(
    ws: Workspace,
    hid: str,
    points: list[dict[str, Any]],
    stated: float | None = None,
) -> dict[str, Any] | None:
    """The power of the plan of ``hid`` at each point, with the assumptions it holds, and the
    smallest slope the design detects at ``min_power`` as a reference. The spread comes from the
    release, never from an estimate; the rows are the confirmation rows the test will read. A point
    whose power cannot be computed keeps its reason. A stated smallest effect of interest that no
    point sits at is computed with the same function and kept as the point ``sesoi``. None when
    there are no points."""
    points = list(points)
    if stated and not any(math.isclose(p["value"], stated, rel_tol=1e-3) for p in points):
        points.append({"id": "sesoi", "value": float(stated)})
    if not points:
        return None
    program = mapping(ws, "programs").get(hid) or {}
    rows, rows_note = _program_rows(ws, hid)
    exposure = _numeric_exposure(ws, hid)
    columns = _spread_columns(ws, hid)
    spreads = {
        name: releases.released_sd(ws, name)
        for name in columns
        if _metric(ws, hid) == "linear_coefficient"
    }
    limits = limits_of(ws)
    alpha = diagnosis_alpha(ws, hid)
    reason = ""
    sd_y = sd_x = None
    if _metric(ws, hid) != "linear_coefficient" or exposure is None:
        reason = "the power at a margin is computed for a slope of a numeric exposure only"
    elif len(columns) != 2:
        reason = (
            f"the exposure {exposure} is transformed in the program and its spread on that scale "
            "is not released"
        )
    elif not rows:
        reason = "the number of confirmation rows is not known yet"
    else:
        sd_y, sd_x = spreads.get(columns[0]), spreads.get(columns[1])
        if not sd_y or not sd_x:
            reason = "the spread of the outcome or of the exposure is not released yet"
    covariates, df_note = _covariate_df(ws, program)
    r2_x, r2_note = _exposure_r2(ws, hid) if not reason else (0.0, "")
    # A one-term F test corresponds to a two-sided slope test. The rule reads direction separately.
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
                    slope_power(
                        point["value"],
                        int(rows),
                        alpha,
                        covariates,
                        sd_y,
                        sd_x,
                        r2_x,
                    )
                )
            except ValueError as error:
                entry["not_computed"] = str(error)
        curve.append(entry)
    if not reason:
        assert sd_y and sd_x
        try:
            mde = slope_mde(
                int(rows),
                alpha,
                limits.min_power,
                covariates,
                sd_y,
                sd_x,
                r2_x,
            )
        except ValueError:
            mde = None
    return {
        "calculator": "slope_power",
        "n": int(rows) if rows else None,
        "alpha": alpha,
        "n_covariates": covariates,
        "test": "F test of one slope",
        "sided": "two",
        **({"df_den": int(rows) - covariates - 2} if rows else {}),
        "covariate_df_note": df_note,
        "rows_note": rows_note,
        "assumptions": {
            "sd_y": sd_y,
            "sd_x": sd_x,
            "r2_y_covariates": 0.0,
            "r2_x_covariates": r2_x,
            "r2_x_note": r2_note,
            "note": "the covariates are taken to explain none of the spread of the outcome, which "
            "is conservative; the power rests on the exposure's spread left after the "
            "covariates, by the share in r2_x_covariates (see r2_x_note). This model-based "
            "approximation uses the first Holm cutoff and does not model robust or clustered "
            "standard errors or the margin verdict",
        },
        "points": curve,
        **(
            {"mde_reference": {"value": float(f"{mde:.4g}"), "power": limits.min_power}}
            if mde is not None
            else {}
        ),
    }
