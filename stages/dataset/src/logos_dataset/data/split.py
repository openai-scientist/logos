"""The split of rows into exploration, confirmation and reserve parts, decided by code."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from statistics import NormalDist
from typing import Any, Literal

from logos_contract.handoff import SplitKind
from logos_tables.split import coarsest_unit
from pydantic import BaseModel

SplitCode = Literal[
    "too_few_to_show", "too_few_rows", "underpowered", "too_few_units", "no_exploration"
]


class RowUse(BaseModel):
    """What the rows buy for the weakest comparison of the question: the smallest standardised
    difference all complete rows detect, the one the confirmation share detects, and what to do
    with them. Both come from group sizes only, never from an outcome value."""

    mde_all: float
    mde_confirmation: float
    confirmation_share: float
    recommendation: Literal["explore_only", "keep_holdout"]
    text: str


class SplitDecision(BaseModel):
    kind: SplitKind
    fractions: dict[str, float]
    sizes: dict[str, int]  # expected rows of each part among the complete rows
    required_n: int  # rows the confirmation part needs
    # the smallest standardised difference the confirmation part detects, at the sizes of the
    # groups of the weakest comparison (alpha and power of the split); None when it has no rows
    mde: float | None = None
    # the exploration share the settings give, set only when the split took a smaller one so the
    # confirmation part keeps the rows the wanted effect needs
    exploration_default: float | None = None
    row_use: RowUse | None = None  # set when the split keeps exploration rows
    reason: str
    code: SplitCode | None = None
    method: Literal["random_rows", "by_unit"] = "random_rows"
    unit_column: str | None = None  # the column whose units the split keeps whole (by_unit)


def _z(alpha: float, power: float) -> float:
    normal = NormalDist()
    return normal.inv_cdf(1 - alpha / 2) + normal.inv_cdf(power)


def required_n(effect_size: float, alpha: float, power: float, share: float = 0.5) -> int:
    """Rows, both groups together, for one comparison to detect ``effect_size`` (normal
    approximation, the inverse of ``detectable_effect``). ``share`` is the part of the rows in the
    smaller group: 0.5 is two equal groups, a smaller share needs more rows."""
    return 2 * math.ceil((_z(alpha, power) / effect_size) ** 2 / (2 * share * (1 - share)))


def detectable_effect(n_one: float, n_other: float, alpha: float, power: float) -> float:
    """The smallest standardised difference two groups of these sizes detect: the normal
    approximation of ``pwr.t2n.test`` of the R package pwr, whose non-centrality is
    d / sqrt(1/n1 + 1/n2)."""
    return _z(alpha, power) * math.sqrt(1 / n_one + 1 / n_other)


def detectable_correlation(n: float, alpha: float, power: float) -> float:
    """The smallest correlation ``n`` complete rows detect: the Fisher z approximation of
    ``pwr.r.test`` of the R package pwr."""
    return math.tanh(_z(alpha, power) / math.sqrt(n - 3))


def confirming_share_needed(
    n: float, share: float, effect: float, alpha: float, power: float
) -> float:
    """The share of ``n`` rows two groups, ``share`` of them in the smaller one, need to detect
    ``effect``: the inverse of ``detectable_effect`` in the rows."""
    return (_z(alpha, power) / effect) ** 2 / (n * share * (1 - share))


def _row_use_text(everything: float, confirming: float, share: float, small: bool) -> str:
    head = (
        f"Row use: on all complete rows the weakest comparison detects a standardised difference "
        f"of {everything:.2f} or more; on the confirmation share ({share * 100:.0f}% of them) "
    )
    if small:
        return (
            head + f"only {confirming:.2f} or more. The table is small: explore, and say plainly "
            "that a confirmation here is weak."
        )
    return head + f"{confirming:.2f} or more. Keep the holdout: a confirmation stays possible."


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
    units: Sequence[Mapping[str, Any]] = (),
    min_units: int = 0,
    min_cell: int = 1,
    keep_exploration: bool = False,
    arms: tuple[float, float] | None = None,
    target_effect: float | None = None,
    min_exploration: float = 0.2,
    small_exploration: float | None = None,
) -> SplitDecision:
    """The split of the rows. ``exploring`` is a run whose question comes from the data: it always
    has an exploration part. With ``keep_exploration`` any other run has one too, from
    ``min_rows`` complete rows: the power check only decides the reserve, and a confirmation part
    under the rows it needs is flagged ``underpowered`` with the detectable effect it costs.
    Under ``min_rows`` complete rows every run keeps an exploration part of ``small_exploration``
    of the rows (``exploration_fraction`` without it), no reserve, flagged ``too_few_rows``: the
    confirmation part is what is left, and its ``row_use`` recommends exploring only.
    ``units`` lists the columns whose values repeat across rows
    (``column``, ``n_units``): the parts are then drawn once per unit of the coarsest column that
    leaves every part at least ``min_units`` units, so no unit has rows in two parts. When no
    column leaves a part that many units, the next smaller split is tried, and the last is no
    split. A column marked ``found`` (it looks like a grouping, no name says so) with too few
    values leaves a split by row; a column named like an id does not.
    ``arms`` are the row counts of the two groups of the weakest comparison of the question; the
    rows a part needs and the effect it detects are sized from them, and without them from two
    equal groups."""
    share = 0.5 if arms is None else min(arms) / sum(arms)
    need = required_n(effect_size, alpha, power, share)
    e, r = exploration_fraction, reserve_fraction
    small = n_complete >= 2 * min_cell and n_complete < min_rows
    if small and small_exploration is not None:
        e = small_exploration
    default_e: float | None = None
    if (
        target_effect is not None
        and keep_exploration
        and not exploring
        and not small
        and n_complete > 0
    ):
        # the exploration share keeps the confirmation part at the rows whose weakest comparison
        # detects ``target_effect``; it reads the group sizes only, never an outcome value
        wanted = confirming_share_needed(n_complete, share, target_effect, alpha, power)
        lowered = max(min_exploration, 1 - wanted)
        if 1 - e < wanted and lowered < e:
            default_e, e = e, lowered

    def decision(
        kind: SplitKind,
        fractions: dict[str, float],
        reason: str,
        code: SplitCode | None = None,
        unit: str | None = None,
    ) -> SplitDecision:
        by_unit = unit is not None and kind != SplitKind.none
        sizes = _sizes(n_complete, fractions)
        confirming = sizes.get("confirmation", 0)
        found = (
            detectable_effect(confirming * share, confirming * (1 - share), alpha, power)
            if confirming > 0
            else None
        )
        use: RowUse | None = None
        if found is not None and "exploration" in fractions:
            everything = detectable_effect(
                n_complete * share, n_complete * (1 - share), alpha, power
            )
            use = RowUse(
                mde_all=everything,
                mde_confirmation=found,
                confirmation_share=fractions["confirmation"],
                recommendation="explore_only" if small else "keep_holdout",
                text=_row_use_text(everything, found, fractions["confirmation"], small),
            )
        if by_unit:
            reason += (
                f"; the parts are drawn once per unit of {unit}, so no unit has rows in two "
                "parts, and a part holds about its share of the rows, not exactly"
            )
        return SplitDecision(
            kind=kind,
            fractions=fractions,
            sizes=sizes,
            required_n=need,
            mde=found,
            exploration_default=default_e if "exploration" in fractions else None,
            row_use=use,
            reason=reason,
            code=code,
            method="by_unit" if by_unit else "random_rows",
            unit_column=unit if by_unit else None,
        )

    # a count under min_cell is not printed, by itself or as what is left of the rows
    shown = str(n_complete)
    if 0 < n_complete < min_cell:
        shown = f"fewer than {min_cell}"
    elif 0 < n_rows - n_complete < min_cell:
        shown = f"more than {n_rows - min_cell}"
    if n_complete < 2 * min_cell:
        return decision(
            SplitKind.none,
            {"confirmation": 1.0},
            f"{shown} of {n_rows} rows are complete on the question's columns, fewer than "
            f"{2 * min_cell}: two groups cannot each hold the {min_cell} rows a count or a "
            "summary needs before it may leave the data host, so nothing about the question "
            "can be shown",
            "too_few_to_show",
        )
    groups = "two equal groups" if arms is None else f"groups of {arms[0]:g} and {arms[1]:g} rows"
    for_one = f"the rows one comparison of {groups} needs"

    def effect_of(rows: float) -> float:
        return detectable_effect(rows * share, rows * (1 - share), alpha, power)

    keeps_enough = f"the confirmation part keeps at least {need} rows, {for_one}"
    no_reserve = f"a reserve would leave the confirmation part under {need} rows, {for_one}"
    three_way = (
        SplitKind.three_way,
        {"exploration": e, "confirmation": 1 - e - r, "reserve": r},
        (1 - e - r) * n_complete >= need,
        keeps_enough,
        no_reserve,
    )
    with_exploration = {"exploration": e, "confirmation": 1 - e}
    with_reserve = {"confirmation": 1 - r, "reserve": r}
    reserve_enough = (1 - r) * n_complete >= need
    if small:
        # a small table keeps its exploration part and no reserve; what is left confirms, weakly
        kept = max(1, round((1 - e) * n_complete))
        small_said = (
            f"{shown} of {n_rows} rows are complete on the question's columns, under the "
            f"{min_rows} from which a split with a reserve pays: the exploration part of {e:g} "
            f"is kept and the confirmation part of about {kept} rows detects a standardised "
            f"difference of {effect_of(kept):.2f} or more ({groups}, alpha {alpha:g}, power "
            f"{power:g}), so a confirmation here is weak"
        )
        options = [(SplitKind.two_way, with_exploration, True, small_said, "")]
    elif exploring:
        # the question comes from the exploration part, so the run keeps it whatever the rows
        options = [three_way, (SplitKind.two_way, with_exploration, True, no_reserve, "")]
    elif keep_exploration:
        # the exploration part stays whatever the rows; the power check only decides the reserve
        kept = round((1 - e) * n_complete)
        cost = no_reserve
        if kept < need:
            cost = (
                f"an exploration part of {e:g} is kept: the confirmation part of about {kept} "
                f"rows detects a standardised difference of "
                f"{effect_of(kept):.2f} or more ({groups}, alpha {alpha:g}, power {power:g}); "
                f"without it, {effect_of(n_complete):.2f}"
            )
        options = [three_way, (SplitKind.two_way, with_exploration, True, cost, "")]
    else:
        options = [(SplitKind.two_way, with_reserve, reserve_enough, keeps_enough, no_reserve)]
    code: SplitCode | None = "underpowered"
    reason, limit = "", ""
    for kind, fractions, rows_enough, said, failed in options:
        if not rows_enough:
            reason = failed
            continue
        # the exploration part is kept at the price of a confirmation part under ``need`` rows
        lost: SplitCode | None = (
            "too_few_rows"
            if small
            else "underpowered"
            if keep_exploration and not exploring and (1 - e) * n_complete < need
            else None
        )
        if not units:
            return decision(kind, fractions, said, lost)
        smallest = min(share for share in fractions.values() if share > 0)
        fit = [u for u in units if int(u["n_units"]) * smallest >= min_units]
        if fit:
            return decision(kind, fractions, limit or said, lost, unit=coarsest_unit(fit))
        top = max(units, key=lambda u: int(u["n_units"]))
        most = int(top["n_units"])
        reason = limit = (
            f"the most units a column gives is {most}, and a part of {kind.value} would hold "
            f"under {min_units} of them"
        )
        if all(u.get("found") for u in units):
            # a column that only looks like a grouping does not cancel the split
            return decision(
                kind,
                fractions,
                f"{said}; {top['column']} looks like a grouping with only {most} values, too few "
                "to split by, so the rows are drawn one by one and the rows of one value can sit "
                "in two parts",
                lost,
            )
        code = "too_few_units"
    return decision(SplitKind.none, {"confirmation": 1.0}, reason, code)
