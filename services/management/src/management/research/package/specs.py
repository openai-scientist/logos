"""The specifications of one hypothesis: the plan, and every comparison the design ran next to it
(no adjustment, other comparison sets, sensitivity forks), each with the estimate the bundle holds.
The figure and the table of the report read the same rows."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from management.research.package.common import (
    BUNDLE,
    as_dict,
    as_list,
    chart_data,
    get,
    main_verdict,
)

CHART_KEY = "specification_list"


def covariates_of(program: Mapping[str, Any] | None) -> list[str]:
    return [str(c) for c in as_list((program or {}).get("covariates"))]


def adjustment_words(covariates: list[str]) -> str:
    return ", ".join(covariates) if covariates else "none"


def entry_of(objects: Mapping[str, Any], hypothesis: Mapping[str, Any]) -> dict[str, Any]:
    """The list of specifications the execution stage published for this hypothesis; empty when
    it published none."""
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
    """The planned specification first, then each comparison in the order the stage published
    them; empty when the stage published none. A row keeps ``None`` for what was not computed."""
    found = entry_of(objects, hypothesis)
    return _from_entry(objects, found) if as_list(found.get("specifications")) else []
