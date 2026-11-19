"""The data behind each figure slot of the plan, taken from the run and never invented."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from logos_contract.handoff import AnalysisPlan

POPULATION_COUNTS = "population counts at each filter of the programs"
_ESTIMATE_FIELDS = (
    "metric",
    "value",
    "ci_low",
    "ci_high",
    "ci90_low",
    "ci90_high",
    "p_value",
    "n_used",
)


def _population(
    plan: AnalysisPlan,
    dry_runs: Mapping[str, Mapping[str, Any]],
    parts: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    programs = {}
    for hypothesis in plan.hypotheses:
        experiment_id = hypothesis["program"]["experiment_id"]
        steps = (dry_runs.get(experiment_id) or {}).get("steps")
        if steps is not None:
            programs[experiment_id] = list(steps)
    if not programs:
        return {"missing": "no dry run recorded the rows at each filter"}
    # the rows of each part the split gave, so a reader sees the whole table, not the one part read
    return {"data": {"programs": programs, **({"rows_by_part": dict(parts)} if parts else {})}}


def _estimate(results: Mapping[str, Mapping[str, Any]], experiment_id: str) -> dict[str, Any]:
    estimate = (results.get(experiment_id) or {}).get("estimate")
    if estimate is None:
        return {"missing": f"{experiment_id} has no estimate"}
    data = {key: estimate[key] for key in _ESTIMATE_FIELDS if key in estimate}
    return {"data": {"experiment_id": experiment_id, **data}}


def _dag(plan: AnalysisPlan, hypothesis_id: str) -> dict[str, Any]:
    hypothesis = next((h for h in plan.hypotheses if h["id"] == hypothesis_id), None)
    dag = (hypothesis or {}).get("dag")
    if not dag:
        return {"missing": f"{hypothesis_id} has no causal diagram"}
    return {
        "data": {
            "hypothesis_id": hypothesis_id,
            "nodes": dag.get("nodes") or [],
            "edges": dag.get("edges") or [],
            "adjustment_set": dag.get("adjustment_set") or [],
        }
    }


def _diagnosis(plan: AnalysisPlan) -> dict[str, Any]:
    found = plan.design_diagnosis.get("hypotheses") or {}
    if not found:
        return {"missing": "the plan has no design diagnosis"}
    return {
        "data": {
            hid: {
                "power": (entry.get("power") or {}).get("value"),
                "n": (entry.get("power") or {}).get("n"),
                "golden_sha256": (entry.get("golden") or {}).get("sha256"),
            }
            for hid, entry in found.items()
        }
    }


def figure_data(
    plan: AnalysisPlan,
    results: Mapping[str, Mapping[str, Any]],
    dry_runs: Mapping[str, Mapping[str, Any]],
    parts: Mapping[str, int] | None = None,
) -> list[dict[str, Any]]:
    """One entry per figure slot: ``{"slot_id", "chart_key", "data"}``, or
    ``{"slot_id", "missing"}`` when the slot's data source is unknown or its data is absent."""
    entries: list[dict[str, Any]] = []
    for slot in plan.figure_slots:
        source = slot.get("data_source") or ""
        if source == POPULATION_COUNTS:
            found = _population(plan, dry_runs, parts)
        elif source.startswith("bundle:"):
            found = _estimate(results, source.removeprefix("bundle:"))
        elif source.startswith("plan:") and source.endswith(".dag"):
            found = _dag(plan, source.removeprefix("plan:").removesuffix(".dag"))
        elif source == "plan:design_diagnosis":
            found = _diagnosis(plan)
        else:
            found = {"missing": f"the data source {source!r} is not known"}
        if "missing" in found:
            entries.append({"slot_id": slot["id"], "missing": found["missing"]})
        else:
            entries.append(
                {"slot_id": slot["id"], "chart_key": slot["chart_key"], "data": found["data"]}
            )
    return entries
