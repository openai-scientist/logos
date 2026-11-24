"""What every part of the research package shares: the schema ids, the readers of the member
objects and the way a number is printed. Every reader is defensive: a field a stage did not
publish reads as absent, never as an error."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any

from logos_contract.handoff_decisions import Decision

PACKAGE_SCHEMA = "platform.research_package/v1"
#: Shown on every claim, figure and table of a package from an exploratory run.
EXPLORATORY_LABEL = "Exploratory, not a confirmatory test"

SNAPSHOT = "dataset.snapshot/v1"
HYPOTHESES = "hypothesis.set/v1"
LITERATURE = "hypothesis.literature_base/v1"
PLAN = "experiment_design.plan/v1"
LOCK = "experiment_design.lock/v1"
BUNDLE = "execution.bundle/v1"
RESULT = "platform.experiment_result/v1"
RECORDS = "evidence.records/v1"
STORY = "stage.story/v1"

#: The schema of each member object, and the name the manifest pins it under.
OBJECT_ROLES = {
    SNAPSHOT: "snapshot",
    HYPOTHESES: "hypothesis_set",
    LITERATURE: "literature_base",
    PLAN: "plan",
    LOCK: "lock",
    BUNDLE: "bundle",
    RESULT: "result_package",
}
FILE_ROLES = {RECORDS: "evidence", STORY: "story"}
MODEL = "Model-written: "
NOT_HELD = "No object of this run holds this."


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_of(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def get(objects: Mapping[str, Any], schema: str) -> dict[str, Any]:
    found = objects.get(schema)
    return found if isinstance(found, dict) else {}


def as_list(value: Any) -> list[Any]:
    return list(value) if isinstance(value, (list, tuple)) else []


def as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def decision_records(objects: Mapping[str, Any]) -> list[Decision]:
    """The decision records of the run: those of the latest member that carries them (the
    hypothesis set holds the snapshot's with their present status). A run whose objects carry
    none reads as none, and the package falls back to its other readers."""
    for schema in (HYPOTHESES, SNAPSHOT):
        if found := as_list(get(objects, schema).get("decisions")):
            return [Decision.model_validate(r) for r in found]
    return []


def claim_columns(objects: Mapping[str, Any]) -> set[str]:
    """The exposure and outcome columns of the claims: no premise places them against
    themselves."""
    found = {
        str(c)
        for h in as_list(get(objects, HYPOTHESES).get("hypotheses"))
        for c in [*as_list(h.get("exposure")), *as_list(h.get("outcome"))]
    }
    found |= {
        str(r["column"])
        for r in as_list(get(objects, SNAPSHOT).get("question_map"))
        if r.get("kind") in ("exposure", "outcome") and r.get("column")
    }
    return found


def plan_hypotheses(objects: Mapping[str, Any]) -> list[dict[str, Any]]:
    return as_list(
        get(objects, PLAN).get("hypotheses") or get(objects, HYPOTHESES).get("hypotheses")
    )


def main_id(hypothesis: Mapping[str, Any]) -> str:
    return str(
        (hypothesis.get("program") or {}).get("experiment_id") or f"{hypothesis.get('id')}-main"
    )


def main_verdict(bundle: Mapping[str, Any], experiment_id: str) -> dict[str, Any]:
    for verdict in as_list(bundle.get("verdicts")):
        if verdict.get("experiment_id") == experiment_id and not verdict.get("comparison"):
            return verdict
    return {}


def main_result(bundle: Mapping[str, Any], experiment_id: str) -> dict[str, Any]:
    for result in as_list(bundle.get("confirmatory_results")):
        if result.get("experiment_id") == experiment_id:
            return result
    return {}


def is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def num(value: Any) -> str:
    if value is None:
        return "not computed"
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def interval(low: Any, high: Any) -> str:
    return f"[{num(low)}, {num(high)}]"


def plain(code: Any) -> str:
    """A code name as words: ``adjustment_flips`` reads ``adjustment flips``."""
    return str(code).replace("_", " ")


def chart_data(bundle: Mapping[str, Any], chart_key: str) -> dict[str, Any]:
    """The ``data`` of the entry of ``tables_and_figures`` with this chart key; empty when the
    bundle holds none."""
    for entry in as_list(bundle.get("tables_and_figures")):
        if isinstance(entry, dict) and entry.get("chart_key") == chart_key:
            return as_dict(entry.get("data"))
    return {}


def signed(value: Any) -> float | None:
    """A number a table operation published: a plain number, or the ``{"abs", "negative"}`` pair
    the firewall gives a number that may be negative. ``None`` for anything else."""
    if is_number(value):
        return float(value)
    found = as_dict(value)
    if is_number(found.get("abs")):
        return -float(found["abs"]) if found.get("negative") else float(found["abs"])
    return None


def with_unit(value: Any, unit: Any = None) -> str:
    return f"{num(value)} {unit}".strip() if unit else num(value)


def second_computation(result: Mapping[str, Any]) -> str:
    if not result.get("estimate"):
        return "no estimate"
    status = (result.get("second_path") or {}).get("status")
    return {"equal": "agreed", "differs": "differs"}.get(status, "not run")


def freshness(verdict: Mapping[str, Any]) -> str:
    earlier = (verdict.get("not_fresh") or {}).get("earlier_runs")
    return f"seen before: {earlier} earlier runs" if earlier else "new test"
