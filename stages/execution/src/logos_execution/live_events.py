"""Disclosure-safe snapshots of execution work for Run Studio."""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING, Any
from weakref import WeakKeyDictionary

from logos_execution import names

if TYPE_CHECKING:
    from logos_engine.harness import Workspace

LIVE_VIEW = f"{names.ENGINE_KEY}.live.view"
_SEEN: WeakKeyDictionary[Workspace, dict[str, str]] = WeakKeyDictionary()

_SAFE_VIEWS = {
    "lock_check": ("verify", "Checked the locked analysis specification."),
    "rehearsal": ("verify", "Recorded the rehearsal checks."),
    "dry_runs": ("verify", "Checked which programs could run."),
    "drift": ("verify", "Checked for changes in the analysis sample size."),
    "run_record": ("analyze", "Updated program attempt status."),
    "envelope_log": ("analyze", "Updated Platform receipts."),
}
_RELEASED_VIEWS = {
    "verdicts": ("evidence", "Updated evidence verdicts."),
    "grades": ("evidence", "Updated evidence grades."),
    "flags": ("evidence", "Updated evidence flags."),
    "evalues": ("evidence", "Updated sensitivity to unmeasured confounding."),
    "rival_tests": ("evidence", "Recorded a test of a rival explanation."),
    "replication": ("evidence", "Updated the independent rerun results."),
    "post_hoc": ("evidence", "Updated evidence from follow-up analyses."),
    "interpretation": ("interpret", "Updated the interpretation of released evidence."),
    "claim_acceptances": ("interpret", "Recorded a researcher claim decision."),
    "claim_rejections": ("interpret", "Recorded a researcher claim decision."),
}
_OUTPUTS = {
    names.BUNDLE_FILE: ("interpret", "bundle", "Assembled the evidence bundle."),
    names.RECORDS_FILE: ("evidence", "records", "Assembled the evidence records."),
    names.RESULTS_FILE: ("report", "results_markdown", "Wrote the results report."),
    names.FINDING_FILE: ("report", "finding_markdown", "Wrote the findings report."),
}


def _emit(ws: Workspace, view: str, name: str, patch: dict[str, Any], summary: str) -> None:
    # Keys in one view update independently. Remember the most recently emitted value of each.
    digest = hashlib.sha256(json.dumps(patch, sort_keys=True, default=str).encode()).hexdigest()
    seen = _SEEN.setdefault(ws, {})
    slot = f"{view}/{name}"
    if seen.get(slot) == digest:
        return
    ws.ctx.emit(
        LIVE_VIEW, {"view": view, "key": name, "patch": patch}, summary=summary, check=False
    )
    seen[slot] = digest


def _pick(row: dict[str, Any], *keys: str) -> dict[str, Any]:
    return {key: row[key] for key in keys if key in row}


def _safe_patch(name: str, value: Any) -> dict[str, Any]:
    # Explicit field selection keeps diagnostics, arbitrary error text and input values private.
    if name == "lock_check":
        return {name: {"issues": len(value)}}
    if name == "rehearsal":
        return {
            name: [_pick(row, "hypothesis_id", "answer_equal", "golden_equal") for row in value]
        }
    if name == "dry_runs":
        return {
            name: {
                entry: {
                    "ready": not (
                        row.get("not_derived") or (row.get("flags") or {}).get("not_computed")
                    )
                }
                for entry, row in value.items()
            }
        }
    if name == "drift":
        return {name: [_pick(row, "experiment_id", "drift", "drift_tolerance") for row in value]}
    if name == "run_record":
        return {
            name: {
                "runs": [_pick(row, "run_id", "status") for row in value.get("runs", [])],
                "attempts": [
                    _pick(row, "attempt_id", "run_id", "retry_index", "exit_reason")
                    for row in value.get("attempts", [])
                ],
            }
        }
    return {
        "receipts": [
            _pick(row, "kind", "entry_id", "envelope", "received_at")
            for row in value
            if row.get("kind") == "post"
        ]
    }


def _bundle_patch(body: dict[str, Any]) -> dict[str, Any]:
    # The scene reads these aggregate and narrative sections of the published bundle.
    return _pick(
        body,
        "decisions",
        "interpretation",
        "claim_acceptances",
        "claim_rejections",
        "deviation_log",
        "envelope_log",
    )


def after_put(ws: Workspace, name: str) -> None:
    """Stream safe state, or released outputs once the workspace holds the unseal receipt."""
    try:
        if name in _SAFE_VIEWS:
            value = ws.get(name)
            if value is not None:
                view, summary = _SAFE_VIEWS[name]
                patch = _safe_patch(name, value)
                _emit(ws, view, name, patch, summary)
                if name == "envelope_log":
                    _emit(ws, "release", name, patch, summary)
            return
        if name in ("tree", "finding_choice") and ws.get("row_mode") == "explore":
            from logos_execution import explore, tree

            if name == "tree":
                _emit(
                    ws,
                    "explore",
                    name,
                    {"tree": tree.research_tree(ws)},
                    "Updated the exploration tree.",
                )
            else:
                _emit(
                    ws,
                    "interpret",
                    name,
                    {"records": explore.build_records(ws)},
                    "Recorded the findings selection.",
                )
            return
        if name not in _RELEASED_VIEWS or not ws.get("unseal"):
            return

        view, summary = _RELEASED_VIEWS[name]
        value = ws.get(name)
        field = "bundle" if view == "interpret" else name
        _emit(ws, view, name, {field: {name: value} if field == "bundle" else value}, summary)
        if view == "evidence" and ws.get("grades") is not None:
            from logos_execution import handoff

            _emit(
                ws,
                "evidence",
                "records",
                {"records": handoff.build_records(ws)},
                "Updated the evidence records.",
            )
    except Exception:  # noqa: BLE001 - telemetry must never interrupt execution
        return


def after_output(ws: Workspace, filename: str, body: Any) -> None:
    """Use the already assembled artifact while the Platform processes its publication."""
    try:
        if filename not in _OUTPUTS or not (ws.get("unseal") or ws.get("row_mode") == "explore"):
            return
        view, key, summary = _OUTPUTS[filename]
        patch = _bundle_patch(body) if key == "bundle" else body
        _emit(ws, view, key, {key: patch}, summary)
    except Exception:  # noqa: BLE001 - telemetry must never interrupt publication
        return
