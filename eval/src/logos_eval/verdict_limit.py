"""The verdict limit of the three-set timing rule, kept for the timing bench only.

The owner cancelled this rule on 2026-11-05: the product never limits a verdict by its comparison
sets. The timing bench measured it, so its code lives here, where the saved bench lines can be
reproduced. No product code imports this module."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from logos_contract.handoff import AnalysisPlan
from logos_execution.report.judge import COMPARISON, _fill, _interval, _set_words, p_text

#: The leg of the verdict limit that takes every covariate out. With the timing confirmed it drops
#: out of the limit.
NO_ADJUSTMENT_LEG = "no_adjustment"
_FLAT = frozenset({"equivalent", "trivial"})
LIMIT_NEXT_NOTE = (
    "the table of the hypothesis gives inconclusive for a result that the adjustment sets do not "
    "bear out; the step is to settle which columns were measured before the exposure, since more "
    "rows of the same table cannot do that"
)


def _sign(value: float) -> int:
    return (value > 0) - (value < 0)


def adjustment_legs(
    plan: AnalysisPlan,
    hid: str,
    fork_verdicts: Sequence[Mapping[str, Any]],
    results: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """The legs of the verdict limit of ``hid``: its comparison forks in the plan, each with its
    covariates, its estimate (None when it has no result or none computed), the Holm-adjusted p
    value and the verdict word of its fork verdict. A comparison fork that code left out of the
    plan is no leg."""
    by_id = {
        v["experiment_id"]: v
        for v in fork_verdicts
        if v["hypothesis_id"] == hid and v.get(COMPARISON)
    }
    legs = []
    for fork in (plan.robustness.get(hid) or {}).get("forks") or []:
        if not fork.get(COMPARISON):
            continue
        experiment_id = fork["program"]["experiment_id"]
        verdict = by_id.get(experiment_id) or {}
        legs.append(
            {
                "name": fork["name"],
                "covariates": fork["program"].get("covariates") or [],
                "estimate": (results.get(experiment_id) or {}).get("estimate"),
                "p_adjusted": verdict.get("p_adjusted"),
                "verdict": verdict.get("verdict", "not_computed"),
            }
        )
    return legs


def _leg_line(leg: Mapping[str, Any]) -> str:
    p = leg.get("p_adjusted")
    return (
        f"{leg['name']} ({_set_words(leg.get('covariates') or [])}) gives "
        f"{_interval(leg['estimate'])}" + ("" if p is None else f", adjusted p value {p_text(p)}")
    )


def limit_by_adjustment_sets(
    main_verdict: str,
    main_estimate: Mapping[str, Any] | None,
    legs: Sequence[Mapping[str, Any]],
    confirmed: bool,
    *,
    alpha: float,
    planned_covariates: Sequence[str] = (),
    direction: str = ">0",
) -> dict[str, Any]:
    """Limit a verdict that the other adjustment sets of the plan do not bear out. Pure: it takes
    plain values, so a bench calls the code the run uses.

    ``legs`` are the comparison forks of the hypothesis, each a mapping with ``name``,
    ``covariates``, ``estimate`` (None when it computed none), ``p_adjusted`` (its Holm-adjusted p
    value, from ``fork_verdict``) and ``verdict`` (the word ``fork_verdict`` gave). A fork that
    code left out because its set equals the planned set is no leg. ``confirmed`` says that a
    researcher, the data file or a codebook gave the timing of the planned set: the leg named
    ``no_adjustment`` then drops out. ``direction`` is the direction of the decision rule; for
    ``≈ 0`` a ``supported`` verdict is an equivalence.

    A ``supported`` verdict stays only if each leg has the sign of the planned estimate and an
    adjusted p value below ``alpha``, whatever its own verdict word is. An ``equivalent`` or
    ``trivial`` verdict (``supported`` for ``≈ 0``) stays only if each leg is flat: its own verdict
    is ``equivalent`` or ``trivial`` (``supported`` for ``≈ 0``). Any other outcome limits the
    verdict to ``inconclusive``. ``contradicted``, ``inconclusive`` and ``not_computed`` do not
    change. A leg without an estimate says nothing and is listed in ``gaps``.

    Returns ``verdict`` (the kept or the limited word), ``limited`` (bool), ``reason`` (None when
    the verdict is kept; else each set with its covariates, estimate and interval, every number
    from the results) and ``gaps``."""
    kept: dict[str, Any] = {"verdict": main_verdict, "limited": False, "reason": None, "gaps": []}
    equivalence_rule = "".join(direction.split()) == "≈0"
    flat_words = frozenset({"supported"}) if equivalence_rule else _FLAT
    by_sign = main_verdict == "supported" and not equivalence_rule
    by_flatness = main_verdict in flat_words
    if main_estimate is None or not (by_sign or by_flatness):
        return kept
    used = [leg for leg in legs if not (confirmed and leg["name"] == NO_ADJUSTMENT_LEG)]
    gaps = [
        f"{leg['name']} computed no estimate, so it says nothing about the verdict"
        for leg in used
        if leg.get("estimate") is None
    ]
    counted = [leg for leg in used if leg.get("estimate") is not None]
    if by_sign:
        sign = _sign(main_estimate["value"])
        failed = [
            leg
            for leg in counted
            if _sign(leg["estimate"]["value"]) != sign
            or leg.get("p_adjusted") is None
            or leg["p_adjusted"] >= alpha
        ]
        needs = f"the sign of the planned set and an adjusted p value below {alpha:g}"
    else:
        failed = [leg for leg in counted if leg.get("verdict") not in flat_words]
        needs = "a flat result, inside the margin"
    if not failed:
        return {**kept, "gaps": gaps}
    parts = [
        f"The planned set ({_set_words(planned_covariates)}) gives {_interval(main_estimate)}.",
        *[f"The comparison set {_leg_line(leg)}." for leg in counted],
        f"The verdict {main_verdict} stays only when every other set gives {needs}; "
        f"{', '.join(leg['name'] for leg in failed)} does not.",
    ]
    return {"verdict": "inconclusive", "limited": True, "reason": " ".join(parts), "gaps": gaps}


def apply_adjustment_limit(
    verdict: dict[str, Any],
    hypothesis: Mapping[str, Any],
    main_result: Mapping[str, Any] | None,
    legs: Sequence[Mapping[str, Any]],
    confirmed: bool,
) -> None:
    """Limit a main verdict in place by ``limit_by_adjustment_sets``. A limited verdict keeps the
    word of the planned set as ``planned_verdict`` and gets ``verdict_limit_reason``; its statement,
    row and next step are those of the ``inconclusive`` row of the locked table, and
    ``next_step_note`` says what the step is. A leg without an estimate is listed in
    ``verdict_limit_gaps``. Flags are computed before and keep the planned verdict."""
    rule = hypothesis["decision_rule"]
    limit = limit_by_adjustment_sets(
        verdict["verdict"],
        (main_result or {}).get("estimate"),
        legs,
        confirmed,
        alpha=rule["alpha"],
        planned_covariates=hypothesis["program"].get("covariates") or [],
        direction=str(rule.get("direction") or ""),
    )
    if limit["gaps"]:
        verdict["verdict_limit_gaps"] = limit["gaps"]
    if not limit["limited"]:
        return
    table = hypothesis.get("interpretation") or []
    index = next((i for i, row in enumerate(table) if row["verdict"] == "inconclusive"), None)
    row = table[index] if index is not None else {}
    if row.get("statement"):
        statement, unresolved = _fill(
            row["statement"], hypothesis["id"], (main_result or {}).get("estimate"), rule
        )
    else:
        statement, unresolved = limit["reason"], []
    verdict.update(
        planned_verdict=verdict["verdict"],
        verdict="inconclusive",
        verdict_limit_reason=limit["reason"],
        statement=statement,
        unresolved=unresolved,
        next_step=row.get("next_step", "collect_more_data"),
        next_step_note=LIMIT_NEXT_NOTE,
        row=index,
    )
