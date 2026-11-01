"""What code does once the Platform has released the results: check each result against its
receipt, run the external validation, judge, flag, grade, compute the confounding E-value, and
rerun every program for the replicator. No model text enters a number here."""

from __future__ import annotations

from typing import Any

import numpy as np
from logos_contract.envelope import UnsealResult
from logos_engine import RunContext
from logos_engine.harness import Workspace

from logos_execution import handoff, programs
from logos_execution.data.results import program_result
from logos_execution.data.validation import validation_program
from logos_execution.report.evalue import confounding_evalue
from logos_execution.report.grade import grade
from logos_execution.report.judge import (
    flags,
    fork_verdict,
    judge,
    main_adjustment,
    sesoi_sensitivity,
)
from logos_execution.report.package import replicator_report
from logos_execution.validation import prepared, renames, validation_card
from logos_execution.workspace import (
    DataUnavailable,
    base_seed,
    card_for,
    hypothesis_of,
    limits_of,
    lock_of,
    log_event,
    mapping,
    plan_of,
    put,
    snapshot_of,
    validation_frame,
)


def store_results(ws: Workspace, released: UnsealResult) -> None:
    """Write the unseal and the released results. A result whose hash is not its receipt's is not
    trusted: it is left out and recorded as a deviation, and its program is judged as not
    computed."""
    receipts = programs.receipts(ws)
    results: dict[str, Any] = {}
    for entry in released.entries:
        if (
            entry.entry_id in receipts
            and receipts[entry.entry_id]["result_sha256"] == entry.result_sha256
        ):
            results[entry.entry_id] = entry.result
        else:
            programs.deviate(
                ws,
                f"result of {entry.entry_id}",
                "the released result does not match the receipt of the post, so it was not used",
            )
    put(
        ws,
        "unseal",
        {
            "unsealed_at": released.unsealed_at,
            "last_confirmatory_at": released.last_confirmatory_at,
            "approved_by": released.approved_by,
        },
    )
    put(ws, "results", results)
    log_event(
        ws,
        {
            "kind": "unseal",
            "approved_by": released.approved_by,
            "unsealed_at": released.unsealed_at,
            "last_confirmatory_at": released.last_confirmatory_at,
            "entries": sorted(results),
        },
    )


def validate_externally(ctx: RunContext, ws: Workspace) -> None:
    """Run the main program of each hypothesis that names an external validation on all rows of
    the validation source. A source or a variable that cannot be used is a recorded reason, not an
    error."""
    plan, snapshot, limits = plan_of(ws), snapshot_of(ws), limits_of(ws)
    seed = base_seed(lock_of(ws)) + handoff.VALIDATION_OFFSET
    done: dict[str, Any] = {}
    for hid, entry in (plan.external_validation or {}).items():
        source_id = entry["source_id"]
        main = programs.main_program(plan, hid)
        try:
            frame = prepared(validation_frame(ctx, ws, source_id))
        except DataUnavailable as error:
            done[hid] = {"source_id": source_id, "reason": str(error)}
            continue
        mapped, notes = validation_program(main, entry, snapshot)
        if mapped is None:
            done[hid] = {"source_id": source_id, "reason": notes[-1], "notes": notes}
            continue
        try:
            columns = renames(main, mapped, entry.get("unadjusted_for") or [])
            card = validation_card(card_for(ctx, ws, hid, []), columns, snapshot, source_id)
            result = program_result(
                mapped,
                card,
                frame,
                np.ones(len(frame), dtype=bool),
                seed,
                limits.permutation_k,
                kind="validation",
            )
        except Exception as error:  # noqa: BLE001 - a failed validation is a recorded reason
            done[hid] = {
                "source_id": source_id,
                "reason": f"the validation raised {type(error).__name__}",
                "notes": notes,
            }
            continue
        result.pop("seconds")
        done[hid] = {
            "source_id": source_id,
            "experiment_id": mapped.experiment_id,
            "notes": notes,
            "seed": seed,
            "result": result,
        }
    put(ws, "replication", done)


def judge_results(ws: Workspace) -> None:
    """Verdicts of the main programs, the forks and the validations; flags; grades; E-values."""
    plan = plan_of(ws)
    results = handoff.all_results(ws)
    verdicts = judge(plan, results)
    gates = {v["hypothesis_id"]: v["gate"] for v in verdicts}
    adjustment = {v["hypothesis_id"]: main_adjustment(v) for v in verdicts}
    forks = [
        fork_verdict(
            plan,
            r,
            gate=gates[r["hypothesis_id"]],
            adjustment=adjustment[r["hypothesis_id"]],
        )
        for r in results.values()
        if r.get("kind") == programs.FORK
    ]
    validations = [fork_verdict(plan, r) for r in results.values() if r.get("kind") == "validation"]
    raised: dict[str, list[str]] = {}
    for verdict in verdicts:
        hid = verdict["hypothesis_id"]
        control = next(
            (
                r
                for r in results.values()
                if r.get("kind") == programs.NEGATIVE_CONTROL and r["hypothesis_id"] == hid
            ),
            None,
        )
        verdict["flags"] = flags(
            hid,
            verdict["verdict"],
            results.get(verdict["experiment_id"]),
            forks,
            control,
            verdict["alpha"],
        )
        raised[hid] = verdict["flags"]
    sensitivity = sesoi_sensitivity(plan, results, verdicts)
    for verdict in verdicts:
        if verdict["hypothesis_id"] in sensitivity:
            verdict["sesoi_sensitivity"] = sensitivity[verdict["hypothesis_id"]]
    mains = {v["experiment_id"] for v in verdicts}
    grades: dict[str, Any] = {}
    for verdict in [*verdicts, *forks, *validations]:
        hypothesis = hypothesis_of(plan, verdict["hypothesis_id"]) or {}
        exploratory = (
            verdict["experiment_id"] not in mains or hypothesis.get("label") == "exploratory"
        )
        grades[verdict["experiment_id"]] = grade(
            verdict["verdict"], verdict.get("flags") or [], True, exploratory
        )
    evalues = {}
    for hypothesis in plan.hypotheses:
        result = results.get(hypothesis["program"]["experiment_id"]) or {}
        evalues[hypothesis["id"]] = confounding_evalue(
            result.get("estimate"), result.get("outcome_sd"), hypothesis["claim_type"]
        )
    put(ws, "verdicts", [*verdicts, *forks, *validations])
    put(ws, "flags", raised)
    put(ws, "grades", grades)
    put(ws, "evalues", evalues)


def rerun(ctx: RunContext, ws: Workspace) -> None:
    """Compute every program that has a receipt again and compare its hash with the receipt's."""
    plan, reruns = plan_of(ws), {}
    receipts = programs.receipts(ws)
    posted = mapping(ws, "results")
    for slot in programs.slots(plan):
        if slot.entry_id not in receipts:
            continue
        try:
            reruns[slot.entry_id] = programs.compute(ctx, ws, slot)
        except Exception as error:  # noqa: BLE001 - a program that cannot be computed again
            # A program posted as failed twice reproduces when it fails again the same way; any
            # other program that fails now has no result now and is not equal.
            if posted.get(slot.entry_id, {}).get("estimate", 0) is None:
                reruns[slot.entry_id] = programs.failed_twice(slot, programs.failure_reason(error))
    put(ws, "replicator", replicator_report(handoff.package_of(ws), reruns))


def derive(ctx: RunContext, ws: Workspace) -> None:
    """Everything that follows from the released results, in order."""
    validate_externally(ctx, ws)
    judge_results(ws)
    rerun(ctx, ws)
