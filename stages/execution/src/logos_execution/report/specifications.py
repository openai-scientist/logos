"""The specifications of each hypothesis as one ordered list, for a figure of how the estimate moves
with what is adjusted for. Nothing here is computed: each entry is a result the run holds, read
from where it is kept (the main result, the comparison and robustness designs, the models without
one covariate that the main result carries, the rival tests after the unseal and the second
computation) and put in one shape.

An entry is ``{id, label, covariates, rows, estimate, interval, role}``; a design that did not
compute is listed with ``estimate`` None and ``not_computed`` its reason, never left out. The
list comes with the null value and the margin of the hypothesis, so a reader can place every
interval against both."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from logos_analysis.registry import CI_LEVEL
from logos_contract.handoff import AnalysisPlan

SLOT_ID = "specifications"
CHART_KEY = "specification_list"
PLAN, NO_ADJUSTMENT, COMPARISON = "plan", "no_adjustment", "comparison"
FORK, LEFT_OUT_ONE, RIVAL, SECOND = "fork", "left_out_one", "rival_without", "second_computation"
#: The order of the roles in the list.
ORDER = (PLAN, NO_ADJUSTMENT, COMPARISON, FORK, LEFT_OUT_ONE, RIVAL, SECOND)
#: The comparison design that takes every covariate out, as the plan names it.
_NO_ADJUSTMENT_FORK = "no_adjustment"
#: The value of every estimate under the null: the metrics of the registry are differences and log
#: ratios, and the correlation-like ones, all of which are zero without an effect.
NULL_VALUE = 0.0


def _entry(
    entry_id: str,
    label: str,
    covariates: Sequence[str],
    role: str,
    estimate: Mapping[str, Any] | None,
    reason: str | None = None,
    **more: Any,
) -> dict[str, Any]:
    """One specification: an estimate with its interval, or the reason there is none."""
    has = bool(estimate) and estimate.get("value") is not None
    return {
        "id": entry_id,
        "label": label,
        "covariates": list(covariates),
        "rows": (estimate or {}).get("n_used"),
        "estimate": estimate["value"] if has else None,
        "interval": (
            {"low": estimate["ci_low"], "high": estimate["ci_high"], "level": CI_LEVEL}
            if has
            else None
        ),
        "role": role,
        **({} if has else {"not_computed": reason or "it has no estimate"}),
        **more,
    }


def _second(result: Mapping[str, Any], main: Mapping[str, Any]) -> dict[str, Any] | None:
    """The second computation of the main estimate as an entry; None when it recomputed none of
    the value and its interval."""
    fields = {
        f["field"]: f.get("recomputed") for f in (result.get("second_path") or {}).get("fields", [])
    }
    if any(fields.get(k) is None for k in ("value", "ci_low", "ci_high")):
        return None
    again = {"value": fields["value"], "ci_low": fields["ci_low"], "ci_high": fields["ci_high"]}
    again["n_used"] = fields.get("n_used") or (result.get("estimate") or {}).get("n_used")
    return _entry(
        f"{result['experiment_id']}-second-path",
        "the plan, computed a second time by another path",
        main["covariates"],
        SECOND,
        again,
    )


def _rank(entry: Mapping[str, Any]) -> int:
    return ORDER.index(entry["role"])


def _fork_role(fork: Mapping[str, Any]) -> str:
    if _NO_ADJUSTMENT_FORK in (fork.get("name"), *(fork.get("also") or [])):
        return NO_ADJUSTMENT
    return COMPARISON if fork.get("comparison") else FORK


def hypothesis_specifications(
    plan: AnalysisPlan,
    hypothesis: Mapping[str, Any],
    results: Mapping[str, Mapping[str, Any]],
    rivals: Sequence[Mapping[str, Any]],
) -> dict[str, Any] | None:
    """The specifications of one hypothesis, or None when its main program has no result."""
    hid = hypothesis["id"]
    main = hypothesis["program"]
    result = results.get(main["experiment_id"])
    if result is None:
        return None
    found = [
        _entry(
            main["experiment_id"],
            "the plan",
            main["covariates"],
            PLAN,
            result.get("estimate"),
            result.get("not_computed"),
        )
    ]
    for fork in (plan.robustness.get(hid) or {}).get("forks") or []:
        program = fork["program"]
        outcome = results.get(program["experiment_id"]) or {}
        found.append(
            _entry(
                program["experiment_id"],
                fork.get("name") or program["experiment_id"],
                program.get("covariates") or [],
                _fork_role(fork),
                outcome.get("estimate"),
                outcome.get("not_computed") or ("it was not computed" if not outcome else None),
                change=fork.get("change"),
            )
        )
    have = {frozenset(e["covariates"]) for e in found if e["rows"] is not None}
    fits = ((result.get("unmeasured_confounding") or {}).get("without") or {}).get("fits") or []
    for fit in fits:
        left = fit.get("left_out") or fit.get("covariate")
        kept = [c for c in main["covariates"] if c != left]
        if frozenset(kept) in have:
            continue  # a comparison design already holds this set
        estimate = (
            None
            if "gap" in fit
            else {**fit, "n_used": (result.get("estimate") or {}).get("n_used")}
        )
        found.append(
            _entry(
                f"{main['experiment_id']}-without-{left}",
                f"the plan without {left}",
                kept,
                LEFT_OUT_ONE,
                estimate,
                fit.get("gap"),
            )
        )
        have.add(frozenset(kept))
    for test in rivals:
        if (
            test.get("hypothesis_id") != hid
            or test.get("analysis") != "rival"
            or test.get("test") != "without"
        ):
            continue
        covariates = test.get("covariates") or []
        if frozenset(covariates) in have:
            continue
        left = ", ".join((test.get("rival") or {}).get("columns") or [])
        found.append(
            _entry(
                test["experiment_id"],
                f"the plan without {left}, tested for a rival after the unseal",
                covariates,
                RIVAL,
                (test.get("result") or {}).get("estimate"),
                (test.get("result") or {}).get("not_computed"),
            )
        )
        have.add(frozenset(covariates))
    if (again := _second(result, main)) is not None:
        found.append(again)
    rule = hypothesis.get("decision_rule") or {}
    margin = rule.get("sesoi")
    return {
        "main": main["experiment_id"],
        "metric": (result.get("estimate") or {}).get("metric") or rule.get("metric"),
        "null": NULL_VALUE,
        "margin": None if margin is None else {"lower": -margin, "upper": margin},
        "direction": rule.get("direction"),
        "specifications": sorted(found, key=_rank),
    }


def specification_entries(
    plan: AnalysisPlan,
    results: Mapping[str, Mapping[str, Any]],
    rivals: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """The entry of ``tables_and_figures`` that carries the specifications of every hypothesis
    that has a main result; none when no hypothesis has one."""
    found = {
        h["id"]: made
        for h in plan.hypotheses
        if (made := hypothesis_specifications(plan, h, results, rivals)) is not None
    }
    if not found:
        return []
    return [{"slot_id": SLOT_ID, "chart_key": CHART_KEY, "data": {"hypotheses": found}}]
