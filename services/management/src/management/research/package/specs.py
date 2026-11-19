"""The specifications of one hypothesis: the plan, and every comparison the design ran next to it
(no adjustment, other comparison sets, sensitivity forks), each with the estimate the bundle holds.
The figure and the table of the report read the same rows."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from management.research.package.common import (
    BUNDLE,
    PLAN,
    as_dict,
    as_list,
    chart_data,
    get,
    main_id,
    main_result,
    main_verdict,
)

CHART_KEY = "specification_list"


def covariates_of(program: Mapping[str, Any] | None) -> list[str]:
    return [str(c) for c in as_list((program or {}).get("covariates"))]


def adjustment_words(covariates: list[str]) -> str:
    return ", ".join(covariates) if covariates else "none"


def _label(fork: Mapping[str, Any], covariates: list[str], planned: list[str], name: str) -> str:
    if not covariates:
        return "No adjustment" if name == "no_adjustment" else name.replace("_", " ").capitalize()
    if covariates != planned:
        return "Adjusted for " + ", ".join(covariates)
    return str(fork.get("change") or name).rstrip(".")


def entry_of(objects: Mapping[str, Any], hypothesis: Mapping[str, Any]) -> dict[str, Any]:
    """The list of specifications the execution stage published for this hypothesis; empty for
    a run that predates it."""
    data = chart_data(get(objects, BUNDLE), CHART_KEY)
    return as_dict(as_dict(data.get("hypotheses")).get(hypothesis.get("id")))


def _estimates(bundle: Mapping[str, Any]) -> dict[Any, dict[str, Any]]:
    """The estimate and the verdict the bundle holds for each experiment, to fill what a
    specification entry does not carry (the p value, the metric of a comparison)."""
    found: dict[Any, dict[str, Any]] = {}
    for item in as_list(bundle.get("confirmatory_results")):
        found[item.get("experiment_id")] = {"estimate": as_dict(item.get("estimate"))}
    for item in as_list(bundle.get("robustness")):
        found.setdefault(item.get("experiment_id"), {"estimate": as_dict(item.get("estimate"))})
        found[item.get("experiment_id")]["verdict"] = item.get("verdict")
    return found


def _role_label(item: Mapping[str, Any], covariates: list[str]) -> str:
    role, label = item.get("role"), str(item.get("label") or item.get("id"))
    if role == "plan":
        return "Planned: adjusted for " + adjustment_words(covariates)
    if role == "no_adjustment":
        return "No adjustment"
    if role in ("fork", "comparison") and item.get("change"):
        return str(item["change"]).rstrip(".")
    return label[:1].upper() + label[1:]


def _from_entry(objects: Mapping[str, Any], found: Mapping[str, Any]) -> list[dict[str, Any]]:
    bundle = get(objects, BUNDLE)
    held = _estimates(bundle)
    metric = found.get("metric")
    main = found.get("main")
    rows = []
    for item in as_list(found.get("specifications")):
        if not isinstance(item, dict):
            continue
        covariates = [str(c) for c in as_list(item.get("covariates"))]
        span = as_dict(item.get("interval"))
        own = held.get(item.get("id"), {})
        e = as_dict(own.get("estimate"))
        planned = item.get("role") == "plan"
        rows.append(
            {
                "name": str(item.get("role")),
                "label": _role_label(item, covariates),
                "change": str(item.get("change") or ""),
                "covariates": covariates,
                "value": item.get("estimate"),
                "low": span.get("low"),
                "high": span.get("high"),
                "p": e.get("p_value"),
                "n": item.get("rows"),
                "metric": e.get("metric") or metric,
                "verdict": main_verdict(bundle, str(main)).get("verdict")
                if planned
                else own.get("verdict"),
                "planned": planned,
                "experiment_id": item.get("id"),
                "not_computed": item.get("not_computed"),
            }
        )
    scale = rows[0]["metric"] if rows else None
    for row in rows[1:]:
        if row["metric"] != scale:
            row["label"] += f" (another scale: {str(row['metric']).replace('_', ' ')})"
    return rows


def specifications(
    objects: Mapping[str, Any], hypothesis: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """The planned specification first, then each comparison in the order the stage lists them
    (the published list when the run has one, else what the bundle's results and the plan's
    forks hold). A row keeps ``None`` for what was not computed."""
    found = entry_of(objects, hypothesis)
    if as_list(found.get("specifications")):
        return _from_entry(objects, found)
    bundle = get(objects, BUNDLE)
    hid = hypothesis.get("id")
    planned = covariates_of(hypothesis.get("program"))
    forks = {
        (f.get("program") or {}).get("experiment_id"): f
        for f in as_list(((get(objects, PLAN).get("robustness") or {}).get(hid) or {}).get("forks"))
    }
    experiment = main_id(hypothesis)
    main = main_result(bundle, experiment)
    estimate = main.get("estimate") or {}
    rows: list[dict[str, Any]] = []
    if main:
        rows.append(
            {
                "name": "the plan",
                "label": "Planned: adjusted for " + adjustment_words(planned),
                "change": "The design fixed before the lock.",
                "covariates": planned,
                "value": estimate.get("value"),
                "low": estimate.get("ci_low"),
                "high": estimate.get("ci_high"),
                "p": estimate.get("p_value"),
                "n": estimate.get("n_used", main.get("n_used")),
                "metric": estimate.get("metric"),
                "verdict": main_verdict(bundle, experiment).get("verdict"),
                "planned": True,
                "experiment_id": experiment,
            }
        )
    for item in as_list(bundle.get("robustness")):
        if item.get("hypothesis_id") != hid or item.get("kind") != "fork":
            continue
        fork = forks.get(item.get("experiment_id")) or {}
        e = item.get("estimate") or {}
        name = str(fork.get("name") or str(item.get("experiment_id")).removeprefix(f"{hid}-fork-"))
        covariates = covariates_of(fork.get("program")) if fork else planned
        rows.append(
            {
                "name": name,
                "label": _label(fork, covariates, planned, name),
                "change": str(fork.get("change") or ""),
                "covariates": covariates,
                "value": e.get("value"),
                "low": e.get("ci_low"),
                "high": e.get("ci_high"),
                "p": e.get("p_value"),
                "n": e.get("n_used"),
                "metric": e.get("metric"),
                "verdict": item.get("verdict"),
                "planned": False,
                "experiment_id": item.get("experiment_id"),
            }
        )
    scale = rows[0]["metric"] if rows else None
    for row in rows[1:]:
        if row["metric"] != scale:
            row["label"] += f" (another scale: {str(row['metric']).replace('_', ' ')})"
    return rows
