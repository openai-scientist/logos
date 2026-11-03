"""The code that runs before the agent: the three inputs, the tables, the lock check, the
rehearsal, the dry runs and the posting of the confirmatory and robustness results to the
Platform's envelope. A model sees nothing of this but the receipts.

Such a result is held in a local variable, posted, and dropped; the workspace keeps the receipt.
So no estimate, interval or p-value of the confirmatory analysis is in the workspace before the
unseal, whatever the agent reads."""

from __future__ import annotations

import json
from typing import Any

from logos_contract.handoff import AnalysisPlan, DatasetSnapshot, Lock
from logos_engine import RunContext, StepError
from logos_engine.harness import Workspace
from pydantic import ValidationError

from logos_execution import names, programs, run_record
from logos_execution.data import lockcheck
from logos_execution.data.dryrun import dry_run
from logos_execution.data.rehearsal import rehearse
from logos_execution.data.tables import part_rows
from logos_execution.workspace import (
    LIMIT_FIELDS,
    DataUnavailable,
    cards_of,
    held,
    limits_of,
    lock_of,
    mapping,
    plan_of,
    put,
    snapshot_of,
)

INVALID_PARAMS = "INVALID_PARAMS"
DATASET_ADVICE = "Run the dataset stage first."
DESIGN_ADVICE = "Run the experiment design stage first."
NO_LOCK_ADVICE = (
    "The experiment design stage ended without a locked plan. Go back to that stage, finish the "
    "items it lists, lock the plan, then run this stage again."
)


def _read[M: (DatasetSnapshot, AnalysisPlan, Lock)](
    ctx: RunContext, schema: str, model: type[M], what: str, advice: str
) -> M:
    file = ctx.input(schema)
    if file is None:
        raise StepError(
            INVALID_PARAMS,
            f"The run needs {what} as an input ({schema}). {advice}",
        )
    try:
        return model.model_validate(json.loads(file.path.read_bytes()))
    except (ValueError, ValidationError) as exc:  # JSON errors and pydantic's ValidationError
        raise StepError(INVALID_PARAMS, f"{what} is not valid: {exc}") from exc


def prelude_inputs(ctx: RunContext, ws: Workspace) -> None:
    """Read the snapshot, the plan and the lock; match the Platform's files to the sources."""
    snapshot = _read(ctx, names.SNAPSHOT, DatasetSnapshot, "the dataset snapshot", DATASET_ADVICE)
    plan = _read(ctx, names.PLAN, AnalysisPlan, "the analysis plan", DESIGN_ADVICE)
    lock = _read(ctx, names.LOCK, Lock, "the lock", NO_LOCK_ADVICE)
    if not plan.hypotheses:
        raise StepError(INVALID_PARAMS, "The analysis plan names no hypothesis.")
    put(ws, "snapshot", snapshot.model_dump(mode="json"))
    put(ws, "plan", plan.model_dump(mode="json"))
    put(ws, "lock", lock.model_dump(mode="json"))
    sent = {i.ref.sha256 for i in ctx.inputs if i.ref.schema_id == names.DATASET_FILE}
    put(
        ws,
        "files",
        {
            s["id"]: {"sha256": s["sha256"], "role": s.get("role")}
            for s in snapshot.sources
            if s.get("sha256") in sent and s.get("id")
        },
    )
    put(ws, "limits", {name: getattr(ctx.settings, name) for name in LIMIT_FIELDS})
    for name in ("envelope", "dry_runs", "skipped"):
        put(ws, name, {})
    for name in ("deviations", "envelope_log", "ledger"):
        put(ws, name, [])
    run_record.start(ws)


def prelude_lock(ctx: RunContext, ws: Workspace) -> None:
    """Load the tables and check that the plan in hand is the plan that was locked."""
    try:
        found = held(ctx, ws)
    except DataUnavailable as error:
        put(ws, "lock_check", [str(error)])
        return
    problems = lockcheck.problems(
        plan_of(ws), lock_of(ws), snapshot_of(ws), found.file_sha256, found.labels
    )
    put(ws, "lock_check", problems)


def _skip(ws: Workspace, step: str, reason: str) -> None:
    put(ws, "skipped", {**mapping(ws, "skipped"), step: reason})


def clean_rehearsal(ws: Workspace) -> bool:
    entries = ws.get("rehearsal") or []
    return bool(entries) and all(e["answer_equal"] and e["golden_equal"] for e in entries)


def prelude_rehearsal(ctx: RunContext, ws: Workspace) -> None:
    """Ask the data again what the design asked; the twin and the golden outputs must come out the
    same."""
    if ws.get("lock_check"):
        put(ws, "rehearsal", [])
        _skip(ws, "rehearsal", "the lock check found problems, so the plan is not the locked plan")
        return
    entries = rehearse(plan_of(ws), snapshot_of(ws), held(ctx, ws).primary, limits_of(ws).min_cell)
    put(ws, "rehearsal", entries)


def _clean(ws: Workspace) -> str | None:
    """Why the programs do not run, or None when they may."""
    if ws.get("lock_check"):
        return "the lock check found problems, so nothing was computed or posted"
    if not clean_rehearsal(ws):
        return "the rehearsal is not clean, so nothing was computed or posted"
    return None


def prelude_dry_runs(ctx: RunContext, ws: Workspace) -> None:
    """Run every program once on the confirmation part to see how it runs, not what it finds."""
    if reason := _clean(ws):
        _skip(ws, "dry_runs", reason)
        return
    plan, found, limits = plan_of(ws), held(ctx, ws), limits_of(ws)
    keep = part_rows(found.labels, names.CONFIRMATION)
    cards_of(ctx, ws)
    runs: dict[str, Any] = {}
    drift: list[dict[str, Any]] = []
    for slot in programs.slots(plan):
        try:
            program, card = programs.resolve(ctx, ws, slot)
        except programs.NotDerived as error:
            runs[slot.entry_id] = {"not_derived": str(error)}
            continue
        diagnosed = (plan.design_diagnosis.get("hypotheses") or {}).get(slot.hypothesis_id) or {}
        planned = int((diagnosed.get("power") or {}).get("n") or 0)
        run = dry_run(
            program,
            card,
            found.primary,
            keep,
            programs.seed_of(ws, slot),
            limits.min_cell,
            planned,
            limits.differential_missing_flag,
        )
        runs[slot.entry_id] = run
        if run["drift"] is not None and abs(run["drift"]) > limits.drift_tolerance:
            drift.append(
                {
                    "experiment_id": slot.entry_id,
                    "drift": run["drift"],
                    "drift_tolerance": limits.drift_tolerance,
                    "planned_n": planned,
                }
            )
    put(ws, "dry_runs", runs)
    put(ws, "drift", drift)


def prelude_envelope(ctx: RunContext, ws: Workspace) -> None:
    """Compute the confirmatory programs (the main ones), then the robustness programs (forks and
    negative controls), and post each result."""
    if reason := _clean(ws):
        _skip(ws, "envelope", reason)
        return
    programs.post_kind(ctx, ws, programs.CONFIRMATORY)
    programs.post_kind(ctx, ws, programs.ROBUSTNESS)


PRELUDE = [prelude_inputs, prelude_lock, prelude_rehearsal, prelude_dry_runs, prelude_envelope]
