"""Small, best-effort Experiment Design snapshots for Run Studio."""

from __future__ import annotations

import hashlib
import json
from threading import Lock
from typing import TYPE_CHECKING, Any
from weakref import WeakKeyDictionary

from logos_engine.harness import StoryBuilder

if TYPE_CHECKING:
    from logos_engine.harness import Workspace

LIVE_VIEW = "experiment_design.live.view"
_VIEWS = {
    "inputs": "read-inputs",
    "snapshot": "read-inputs",
    "hypotheses": "read-inputs",
    "round": "read-inputs",
    "split": "read-inputs",
    "partition": "read-inputs",
    "estimands": "define-estimands",
    "first_answers": "build-plan",
    "tried_designs": "build-plan",
    "programs": "build-plan",
    "decision_rules": "build-plan",
    "diagnosis": "validate-design",
    "plan": "review-plan",
    "decisions": "lock-handoff",
    "lock": "lock-handoff",
}
_SUMMARIES = {
    "inputs": "Read the accepted input references",
    "snapshot": "Read the accepted dataset snapshot",
    "hypotheses": "Verified the accepted hypotheses against the snapshot",
    "round": "Fixed the round of this design",
    "split": "Read how the rows are split",
    "partition": "Read the state of the confirmation rows",
    "estimands": "Updated the quantities the plan will estimate",
    "first_answers": "Ran the plan on the exploration rows",
    "tried_designs": "Tried another design on the exploration rows",
    "programs": "Updated the statistical test specifications",
    "decision_rules": "Updated the statistical decision rules",
    "diagnosis": "Recorded synthetic rehearsal metrics",
    "plan": "Prepared the analysis plan for independent review",
    "decisions": "Updated the recorded design decisions",
    "lock": "Recorded the plan lock receipt",
}
_SEEN: WeakKeyDictionary[Workspace, dict[str, str]] = WeakKeyDictionary()
_EMIT_LOCK = Lock()


def _pick(value: dict[str, Any] | None, *fields: str) -> dict[str, Any]:
    return {field: value[field] for field in fields if value and field in value}


def _inputs(ws: Workspace) -> dict[str, Any]:
    snapshot = ws.get("snapshot") or {}
    return {
        "inputs": {
            "references": ws.get("inputs") or {},
            "hypotheses": [
                _pick(row, "id", "statement", "exposure", "outcome")
                for row in ws.get("hypotheses") or []
            ],
            "sources": [
                _pick(row, "name", "filename", "description")
                for row in snapshot.get("sources") or []
            ],
            "dictionary": [
                _pick(row, "column", "name", "meaning", "description")
                for row in snapshot.get("dictionary") or []
            ],
            # the round: explore (a direction on the exploration rows) or confirm (the findings
            # the researcher chose, each with the line Execution wrote for it)
            "round": _pick(ws.get("round"), "row_mode", "chosen", "tried") or None,
            "rows": _rows(ws),
        }
    }


def _rows(ws: Workspace) -> dict[str, Any] | None:
    """How the rows are split, part by part with its planned share and its row count, and the
    state of the confirmation rows in a confirmation round: counts only, never a value."""
    from logos_experiment_design.workspace import part_rows, split_kind, split_of

    fractions = split_of(ws).get("fractions") or {}
    if not fractions:
        return None
    partition = ws.get("partition") or {}
    return {
        "kind": split_kind(ws),
        "parts": [
            {"name": name, "share": share, "rows": part_rows(ws, name)}
            for name, share in fractions.items()
        ],
        "confirmation": partition.get("confirmation"),
    }


def _plan(ws: Workspace) -> dict[str, Any]:
    from logos_experiment_design import programs
    from logos_experiment_design.plan import margin_unit
    from logos_experiment_design.tools import margin
    from logos_experiment_design.workbench.state import FIRST_ANSWERS, TRIED

    estimands = ws.get("estimands") or {}
    rules = ws.get("decision_rules") or {}
    hypotheses = []
    experiments = []
    for hypothesis in ws.get("hypotheses") or []:
        hid = hypothesis["id"]
        row = _pick(hypothesis, "id", "statement", "claim_type")
        if estimand := estimands.get(hid):
            row["estimand"] = estimand
        if program := programs.current(ws, hid):
            row["program"] = _pick(
                program.model_dump(mode="json"),
                "experiment_id",
                "hypothesis_ids",
                "type",
                "exposure",
                "outcome",
                "family",
                "method",
                "role",
                "rows",
                "covariates",
                "reference_level",
                "alpha",
                "sesoi",
                "plan_section",
            )
            experiments.append(row["program"])
        if rule := rules.get(hid):
            row["decision_rule"] = _pick(rule, "label", "direction", "alpha", "sesoi", "sesoi_unit")
            if unit := margin_unit(ws, hid):
                row["decision_rule"]["sesoi_unit"] = unit
        # the first answer on the exploration rows: a hint the plan was read against, not the test
        if first := (ws.get(FIRST_ANSWERS) or {}).get(hid):
            row["exploration"] = _pick(first, "estimate", "ci_low", "ci_high", "n_used", "metric")
        # the designs tried beside it on the same rows: how far the direction rests on the choices
        if tried := (ws.get(TRIED) or {}).get(hid):
            row["tried"] = [
                _pick(t, "by", "covariates", "estimate", "ci_low", "ci_high", "n_used")
                for t in tried
            ]
        if said := margin.read(ws, hid):
            row["margin"] = {
                "by": said.get("by"),
                "stated": _pick(said.get("stated"), "value", "unit", "event") or None,
            }
        hypotheses.append(row)
    return {"plan": {"hypotheses": hypotheses}, "index": {"experiments": experiments}}


def _diagnosis(ws: Workspace) -> dict[str, Any]:
    from logos_experiment_design.plan import current_diagnosis

    hypotheses = {}
    for hid in ws.get("diagnosis") or {}:
        if entry := current_diagnosis(ws, hid):
            hypotheses[hid] = {
                **_pick(entry, "light"),
                "golden": {
                    "estimate": _pick(
                        (entry.get("golden") or {}).get("estimate"), "value", "n_used"
                    )
                },
                "power": _pick(entry.get("power"), "value", "n"),
            }
    from logos_experiment_design.workspace import limits_of

    return {"diagnosis": {"hypotheses": hypotheses, "needed_power": limits_of(ws).min_power}}


def _lock_handoff(ws: Workspace) -> dict[str, Any]:
    lock = _pick(
        ws.get("lock"),
        "id",
        "version",
        "spec_hash",
        "program_hash",
        "golden_outputs_hash",
        "snapshot_version",
        "split_digest",
        "locked_by",
        "locked_at",
        "teach_back",
        "teach_back_by",
    )
    story = StoryBuilder("experiment_design", ws).build().model_dump(mode="json")
    return {
        "lock": lock or None,
        "decisions": {
            "decisions": [
                _pick(row, "kind", "by", "subject", "value", "status", "reason", "at")
                for row in (ws.get("decisions") or [])[-10:]
            ],
        },
        "story": {"stage": story["stage"], "decisions": story["decisions"][-10:]},
    }


def _build_patch(ws: Workspace, view: str) -> dict[str, Any]:
    if view == "read-inputs":
        return _inputs(ws)
    if view in ("define-estimands", "build-plan"):
        return _plan(ws)
    if view == "validate-design":
        return _diagnosis(ws)
    if view == "review-plan":
        return {"review": _pick((ws.get("plan") or {}).get("round"), "tests_read")}
    return _lock_handoff(ws)


def after_put(ws: Workspace, name: str) -> None:
    """Stream evidence after a successful workspace write."""
    view = _VIEWS.get(name)
    if view is None:
        return
    try:
        # Serialize reads and emission so parallel writers cannot publish an older patch last.
        with _EMIT_LOCK:
            patch = _build_patch(ws, view)
            digest = hashlib.sha256(
                json.dumps(patch, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
            ).hexdigest()
            seen = _SEEN.setdefault(ws, {})
            if seen.get(view) == digest:
                return
            summary = (
                "Reopened the plan lock"
                if name == "lock" and patch["lock"] is None
                else _SUMMARIES[name]
            )
            ws.ctx.emit(
                LIVE_VIEW, {"view": view, "key": name, "patch": patch}, summary=summary, check=False
            )
            seen[view] = digest
    except Exception:  # noqa: BLE001 - live telemetry must never break the stage
        return
