"""What code does once the Platform has released the results: check each result against its
receipt, run the external validation, judge, flag, grade, compute the confounding E-value and the
sensitivity block of each main verdict, rerun every program for the replicator and test each rival
explanation the plan names (``rivals.py``). No model text enters a number here."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from logos_analysis.finding import computation_state
from logos_analysis.planned_power import planned_power
from logos_analysis.program import prepare
from logos_analysis.registry import Analysis
from logos_analysis.sensitivity import confounding_block
from logos_analysis.verdict import direction_of
from logos_contract.artifacts import AnalysisFamily, program_claim_key
from logos_contract.envelope import UnsealResult
from logos_engine import RunContext
from logos_engine.decisions import of_workspace
from logos_engine.harness import Actor, Workspace

from logos_execution import branches, handoff, programs, rivals, search
from logos_execution.data.controls import control_problem
from logos_execution.data.missingness import (
    incomplete_rows_notes,
    limitation_of,
    unseen_level_reasons,
)
from logos_execution.data.results import program_result
from logos_execution.data.tables import locked_rows
from logos_execution.data.validation import validation_program
from logos_execution.figure_sets import describe_figure_sets
from logos_execution.report.assessment import (
    second_path_differs,
    second_path_unproven,
    with_layers,
)
from logos_execution.report.certainty_words import cell_key
from logos_execution.report.claims import (
    assumption_notes,
    ceiling_notes,
    ceiling_of,
    data_limits,
    failed_musts,
    with_declared_prior,
)
from logos_execution.report.evalue import COMMON_OUTCOME, Contrast, confounding_evalue
from logos_execution.report.grade import (
    UNCONFIRMED_LABEL_NOTE,
    UNCONFIRMED_LABEL_REASON,
    grade,
    identification,
    identification_reason,
    imprecision_reason,
    limiting_codes,
)
from logos_execution.report.judge import (
    ADJUSTMENT_DEPENDENT,
    ADJUSTMENT_FLIPS,
    COMPARISON,
    SCALES_DISAGREE,
    UNCONFIRMED_TIMING,
    adjustment_comparisons,
    adjustment_flip_note,
    adjustment_move_note,
    bad_diagnostics,
    depends_on_adjustment,
    flags,
    fork_verdict,
    judge,
    main_adjustment,
    metric_mismatch,
    realised_power,
    same_margin_claim,
    scale_disagreement,
    sesoi_sensitivity,
    settle_next_step,
    verdict_moves,
)
from logos_execution.report.package import replicator_report
from logos_execution.shape import LINE_POOR, describe_shape, line_is_poor, note_of
from logos_execution.table_one import describe_exposure_groups
from logos_execution.validation import prepared, renames, validation_card
from logos_execution.workspace import (
    DataUnavailable,
    base_seed,
    card_for,
    held,
    hypothesis_of,
    limits_of,
    listing,
    lock_of,
    log_event,
    mapping,
    plan_of,
    put,
    sealed,
    snapshot_of,
    validation_frame,
)


def store_results(ws: Workspace, released: UnsealResult) -> None:
    """Write the unseal and the released results. A result whose hash is not its receipt's is not
    trusted: it is left out and recorded as a deviation, and its program is judged as not
    computed."""
    receipts = programs.receipts(ws)
    results: dict[str, Any] = {}
    # a commit and the confirm result of a committed approach belong to the search, not to a
    # program: it keeps the confirm estimate, and no program is judged by either
    try:
        search.keep_released(ws, released.entries)
    except Exception as error:  # noqa: BLE001  # the search never holds the judging back
        search.drop(
            ws.ctx, ws, f"the released search results could not be read ({type(error).__name__})"
        )
    for entry in released.entries:
        if search.is_search_entry(entry.entry_id):
            continue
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
                actor=Actor.code,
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


def _contrast(analysis: Analysis) -> Contrast | None:
    """The contrast the estimate of a program is read on, from the rows it was computed on: one
    standard deviation of a numeric exposure; for a two-valued exposure, the contrast as fitted
    (the other level against the reference level, or the higher value against the lower one)."""
    row = analysis.row
    name = row.exposure[0]
    column = analysis.frame[name]
    outcome = analysis.frame[row.outcome[0]]
    event_rate = None
    if row.event_level is not None and not pd.api.types.is_numeric_dtype(outcome):
        event_rate = float((outcome == row.event_level).mean())
    if pd.api.types.is_numeric_dtype(column):
        values = np.unique(column.dropna().to_numpy(dtype=float))
        if len(values) == 2:
            fitted = row.family == AnalysisFamily.mean_difference
            return Contrast(
                f"{name} at {values[1]:g} compared with {values[0]:g}",
                1.0 if fitted else float(values[1] - values[0]),
                event_rate,
            )
        spread = float(column.std(ddof=1)) if len(values) > 2 else 0.0
        if not spread > 0:
            return None
        return Contrast(f"one standard deviation of {name} ({spread:.3g})", spread, event_rate)
    levels = sorted(column.dropna().unique())
    if len(levels) != 2 or row.reference_level not in levels:
        return None
    other = next(level for level in levels if level != row.reference_level)
    return Contrast(f"{name} at {other} compared with {row.reference_level}", 1.0, event_rate)


def exposure_contrasts(ctx: RunContext, ws: Workspace) -> dict[str, Contrast | None]:
    """For each hypothesis whose claim is not a prediction, the contrast of its main program (None
    when the rows cannot be rebuilt). The E-value and the sensitivity block are stated on this
    contrast."""
    plan, found = plan_of(ws), {}
    for hypothesis in plan.hypotheses:
        if hypothesis["claim_type"] == "prediction":
            continue
        slot = programs.slot_of(plan, hypothesis["program"]["experiment_id"])
        found[hypothesis["id"]] = None
        if slot is None:
            continue
        try:
            program, card = programs.resolve(ctx, ws, slot)
            data = held(ctx, ws)
        except (DataUnavailable, programs.NotDerived):
            continue
        analysis = prepare(
            program,
            card,
            data.primary,
            programs.seed_of(ws, slot),
            locked_rows(data.labels, program),
        )
        if not isinstance(analysis, str):
            found[hypothesis["id"]] = _contrast(analysis)
    return found


def _margin_estimate(result: dict[str, Any], rule: dict[str, Any]) -> dict[str, Any] | None:
    """The estimate of ``result`` when the margin of ``rule`` can be held against it, else None."""
    estimate = result.get("estimate")
    if estimate is None or rule.get("sesoi") is None or metric_mismatch(estimate, rule):
        return None
    return estimate


def _label_unconfirmed(plan: Any, hid: str) -> bool:
    """True when the main program of ``hid`` adjusts for covariates and the plan leaves their
    timing label unconfirmed."""
    covariates = (hypothesis_of(plan, hid) or {}).get("program", {}).get("covariates")
    entry = plan.robustness.get(hid) or {}
    # a timing the researcher answered but the plan does not follow leaves the label unconfirmed
    return bool(covariates) and (
        entry.get("timing_confirmed") is False or bool(entry.get("timing_plan_differs"))
    )


def _timing_fork_disagrees(
    plan: Any, verdict: dict[str, Any], forks: Sequence[dict[str, Any]]
) -> bool:
    """True when the comparison fork that adds the columns of unconfirmed timing computed a verdict
    that places the effect elsewhere against the margin than the planned verdict of the main
    program (``trivial`` and ``equivalent`` agree); False without that fork or result."""
    entry = plan.robustness.get(verdict["hypothesis_id"]) or {}
    fork = next(
        (f for f in entry.get("forks") or [] if f.get(COMPARISON) == UNCONFIRMED_TIMING), None
    )
    found = fork and next(
        (v for v in forks if v["experiment_id"] == fork["program"]["experiment_id"]), None
    )
    if not found or found["verdict"] == "not_computed":
        return False
    return not same_margin_claim(found["verdict"], verdict["verdict"])


def _assumed(plan: Any, verdict: dict[str, Any], forks: Sequence[dict[str, Any]]) -> list[str]:
    """The note of an unconfirmed timing label that bears on no claim: its fork agrees with the
    main program, or the plan holds no fork that computed."""
    if _label_unconfirmed(plan, verdict["hypothesis_id"]) and not _timing_fork_disagrees(
        plan, verdict, forks
    ):
        return [UNCONFIRMED_LABEL_NOTE]
    return []


def _weaknesses(
    plan: Any,
    verdict: dict[str, Any],
    margin: dict[str, Any] | None,
    sesoi: float | None,
    forks: Sequence[dict[str, Any]],
) -> list[str]:
    """The limits beyond its flags that bear on a main program's claim: an interval that crosses
    the margin, a timing label the plan leaves unconfirmed for an adjusted program when the
    timing fork reaches another verdict than the main program (without that, the label is a note,
    see ``_assumed``), and, for a causal claim, an identification that is fragile. A comparison
    fork bears on the claim only through ``adjustment_flips``. A second computation that differs
    is the computation's own state, not a limit."""
    hid = verdict["hypothesis_id"]
    found: list[str | None] = []
    if margin is not None and sesoi is not None:
        rule = (hypothesis_of(plan, hid) or {}).get("decision_rule") or {}
        found.append(imprecision_reason(margin, sesoi, direction_of(rule)))
    if _label_unconfirmed(plan, hid) and _timing_fork_disagrees(plan, verdict, forks):
        found.append(UNCONFIRMED_LABEL_REASON)
    found.append(
        identification_reason(
            verdict.get("identification"), (hypothesis_of(plan, hid) or {}).get("claim_type", "")
        )
    )
    return [reason for reason in found if reason]


def judge_results(
    ws: Workspace,
    contrasts: dict[str, Contrast | None] | None = None,
    dry_runs: dict[str, Any] | None = None,
) -> None:
    """Verdicts of the main programs, the forks and the validations; flags; grades; E-values.
    ``contrasts`` holds the exposure contrast of each causal hypothesis (``exposure_contrasts``);
    a hypothesis without one gets an E-value gap. ``dry_runs`` are the dry runs by program: the
    rows a main program left out for a missing value, when they differ from the complete rows,
    become a note on its grade."""
    dry_runs = dry_runs or {}
    plan = plan_of(ws)
    results = handoff.all_results(ws)
    verdicts = judge(plan, results)
    if any(r.get("amendment") for r in results.values()):
        locked_plan(plan, verdicts, results, handoff.locked_results(ws))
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
    snapshot = snapshot_of(ws)
    declared_plan = with_declared_prior(plan, of_workspace(ws, plan.decisions))
    unmet = {
        v["hypothesis_id"]: failed_musts(
            snapshot, hypothesis_of(declared_plan, v["hypothesis_id"]) or {}
        )
        for v in verdicts
    }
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
        named = ((plan.robustness.get(hid) or {}).get("negative_control") or {}).get("variable")
        if control is not None and named:
            main = programs.main_program(plan, hid)
            if control_problem(snapshot, main, named):
                control = None  # a refused control is no evidence of bias
        verdict["flags"] = flags(
            hid,
            verdict["verdict"],
            results.get(verdict["experiment_id"]),
            forks,
            control,
            verdict["alpha"],
        )
        if depends_on_adjustment(
            results.get(verdict["experiment_id"]),
            adjustment_comparisons(plan, hid, results),
            (hypothesis_of(plan, hid) or {}).get("program", {}).get("sesoi"),
        ) or verdict_moves(
            verdict["verdict"],
            [f for f in forks if f["hypothesis_id"] == hid and f.get(COMPARISON)],
        ):
            verdict["flags"].append(ADJUSTMENT_DEPENDENT)
        if note := adjustment_flip_note(plan, hid, results):
            verdict["flags"].append(ADJUSTMENT_FLIPS)
            verdict["adjustment_note"] = note
        elif note := adjustment_move_note(plan, hid, results):
            verdict["adjustment_note"] = note
        rule = (hypothesis_of(plan, hid) or {}).get("decision_rule") or {}
        if note := scale_disagreement(rule, results.get(verdict["experiment_id"])):
            verdict["flags"].append(SCALES_DISAGREE)
            verdict["scale_note"] = note
        if line_is_poor(ws, hid):
            verdict["flags"].append(LINE_POOR)
        raised[hid] = verdict["flags"]
    sensitivity = sesoi_sensitivity(plan, results, verdicts)
    for verdict in verdicts:
        if verdict["hypothesis_id"] in sensitivity:
            verdict["sesoi_sensitivity"] = sensitivity[verdict["hypothesis_id"]]
    realised = realised_power(plan, results, verdicts)
    for verdict in verdicts:
        if verdict["hypothesis_id"] in realised:
            verdict["realised_power"] = realised[verdict["hypothesis_id"]]
    held = {h["id"]: h for h in plan.hypotheses}
    for verdict in verdicts:
        # the power the plan computed at the smallest effect of interest and its type M error: a
        # fact beside the verdict, which it never changes
        if found := planned_power(held.get(verdict["hypothesis_id"]) or {}):
            verdict["planned_power"] = found
    for verdict in verdicts:
        # one decision over the table's step, the flags, the failed requirements and the premises
        # the claim turns on: the rule the claim assessment applies (``judge_claim``)
        result = results.get(verdict["experiment_id"])
        settle_next_step(
            plan,
            verdict,
            forks,
            unmet[verdict["hypothesis_id"]],
            unproven=second_path_unproven(result),
            differs=second_path_differs(result),
        )
    # No verdict or flag reads the block; the grade of a causal claim reads its identification.
    for verdict in verdicts:
        result = results.get(verdict["experiment_id"]) or {}
        contrast = (contrasts or {}).get(verdict["hypothesis_id"])
        rare = None
        if contrast is not None and contrast.event_rate is not None:
            rare = contrast.event_rate < COMMON_OUTCOME
        verdict["confounding_sensitivity"] = confounding_block(
            result.get("unmeasured_confounding"),
            result.get("estimate"),
            claim_type=(hypothesis_of(plan, verdict["hypothesis_id"]) or {}).get("claim_type", ""),
            outcome_sd=result.get("outcome_sd"),
            scale=None if contrast is None else contrast.scale,
            rare=rare,
        )
        verdict["identification"] = identification(
            verdict["confounding_sensitivity"], result.get("estimate"), result.get("se_method")
        )
        if ceiling := ceiling_of(plan, verdict["hypothesis_id"]):
            verdict["claim_ceiling"] = ceiling
    evalues = {}
    for hypothesis in plan.hypotheses:
        result = results.get(hypothesis["program"]["experiment_id"]) or {}
        evalues[hypothesis["id"]] = confounding_evalue(
            result.get("estimate"),
            result.get("outcome_sd"),
            hypothesis["claim_type"],
            (contrasts or {}).get(hypothesis["id"]),
            hypothesis["program"].get("family"),
        )
    mains = {v["experiment_id"] for v in verdicts}
    # the assessment the bundle will publish: its codes that cap the claim bear on the grade too
    assessments = {
        v["experiment_id"]: v["assessment"]
        for v in with_layers(
            declared_plan,
            [*verdicts, *forks, *validations],
            results,
            [],  # a deviation or a stop changes the run status, not the codes read here
            [],
            evalues,
        )
        if v["experiment_id"] in mains and "assessment" in v
    }
    grades: dict[str, Any] = {}
    for verdict in [*verdicts, *forks, *validations]:
        hypothesis = hypothesis_of(plan, verdict["hypothesis_id"]) or {}
        exploratory = verdict["experiment_id"] not in mains
        result = results.get(verdict["experiment_id"]) or {}
        rule = hypothesis.get("decision_rule") or {}
        margin = _margin_estimate(result, rule)
        checks = ", ".join(bad_diagnostics(result))
        weaknesses = (
            [
                *_weaknesses(plan, verdict, margin, rule["sesoi"] if margin else None, forks),
                *unseen_level_reasons(result),
            ]
            if verdict["experiment_id"] in mains
            else []
        )
        limitation = (
            limitation_of(results.get(f"{verdict['hypothesis_id']}-sensitivity"))
            if verdict["experiment_id"] in mains
            else None
        )
        grades[verdict["experiment_id"]] = grade(
            verdict["verdict"],
            computation_state(result),
            verdict.get("flags") or [],
            True,
            exploratory,
            limitations=[limitation] if limitation else (),
            failed_musts=unmet[verdict["hypothesis_id"]]
            if verdict["experiment_id"] in mains
            else (),
            notes=[
                *data_limits(
                    snapshot, plan, [(hypothesis.get("program") or {}, result.get("estimate"))]
                ),
                *assumption_notes(snapshot, hypothesis),
                *_assumed(plan, verdict, forks),
                *ceiling_notes(hypothesis.get("claim_type", ""), verdict.get("claim_ceiling")),
                *incomplete_rows_notes(dry_runs.get(verdict["experiment_id"])),
                *([note_of(poor)] if (poor := line_is_poor(ws, verdict["hypothesis_id"])) else []),
            ]
            if verdict["experiment_id"] in mains
            else (),
            flag_reasons={
                flag: verdict[key]
                for flag, key in (
                    (ADJUSTMENT_FLIPS, "adjustment_note"),
                    (SCALES_DISAGREE, "scale_note"),
                )
                if verdict.get(key)
            }
            | (
                {"bad_diagnostic": f"a model diagnostic is bad: {checks}"}
                if "bad_diagnostic" in (verdict.get("flags") or [])
                else {}
            )
            or None,
            weaknesses=weaknesses,
            claim_codes=limiting_codes(
                assessments.get(verdict["experiment_id"]) or {}, hypothesis.get("claim_type", "")
            ),
        )
        if margin is not None:
            verdict["certainty_cell"] = cell_key(
                grades[verdict["experiment_id"]]["grade"], margin, rule["sesoi"]
            )
    put(ws, "verdicts", [*verdicts, *forks, *validations])
    put(ws, "flags", raised)
    put(ws, "grades", grades)
    put(ws, "evalues", evalues)


def locked_plan(
    plan: Any,
    verdicts: list[dict[str, Any]],
    results: dict[str, dict[str, Any]],
    locked: dict[str, dict[str, Any]],
) -> None:
    """Mark the verdict of each main program amended before the unseal with its amendment, and
    add the result of the locked plan as a sensitivity analysis: its estimate and the verdict the
    same Holm family gives it with the locked results. No flag, grade or next step reads it."""
    amended = {
        eid: result["amendment"]
        for eid, result in results.items()
        if result.get("amendment") and eid in locked
    }
    if not amended:
        return
    before = {v["experiment_id"]: v for v in judge(plan, locked)}
    for verdict in verdicts:
        amendment = amended.get(verdict["experiment_id"])
        if amendment is None:
            continue
        verdict["amendment"] = {k: v for k, v in amendment.items() if k != "program"}
        then = before[verdict["experiment_id"]]
        verdict["locked_plan"] = {
            "role": "sensitivity",
            "experiment_id": verdict["experiment_id"],
            "verdict": then["verdict"],
            "p_adjusted": then["p_adjusted"],
            "estimate": locked[verdict["experiment_id"]].get("estimate"),
        }


def rerun(ctx: RunContext, ws: Workspace) -> None:
    """Compute every program that has a receipt again and compare its hash with the receipt's.
    Each program starts with a ``PROGRESS`` event that gives its place and the count."""
    plan, reruns = plan_of(ws), {}
    receipts = programs.receipts(ws)
    posted = mapping(ws, "results")
    again = [s for s in programs.slots(plan, sensitivity=True) if s.entry_id in receipts]
    total = len(again)
    for place, slot in enumerate(again, start=1):
        programs.say_progress(
            ctx, programs.RERUN, place, total, slot.entry_id, slot.hypothesis_id, slot.kind
        )
        try:
            reruns[slot.entry_id] = programs.compute(ctx, ws, slot)
        except Exception as error:  # noqa: BLE001 - a program that cannot be computed again
            # A program posted as failed twice reproduces when it fails again the same way; any
            # other program that fails now has no result now and is not equal.
            if posted.get(slot.entry_id, {}).get("estimate", 0) is None:
                reruns[slot.entry_id] = programs.failed_twice(slot, programs.failure_reason(error))
    put(ws, "replicator", replicator_report(handoff.package_of(ws), reruns))


def label_not_fresh(ctx: RunContext, ws: Workspace) -> None:
    """Mark the verdict of each hypothesis whose claim earlier runs on this dataset file already
    unsealed, with their count and run ids. A first run is left as it is. The label is a fact the
    finding states (its exposure); it changes no verdict, flag, grade or next step."""
    prior = ctx.request.inputs
    if not prior.prior_unseals:
        return
    plan = plan_of(ws)
    mains = {h["program"]["experiment_id"] for h in plan.hypotheses}
    unreadable = prior.earlier_runs("")
    # the rows are the same whatever the claim: every earlier unsealing run on this file saw them
    seen_ids = sorted({r for p in prior.prior_unseals for r in p.run_ids})
    seen_count = len(seen_ids) + max((p.other_owner_count for p in prior.prior_unseals), default=0)
    verdicts = listing(ws, "verdicts")
    for verdict in verdicts:
        if verdict["experiment_id"] not in mains:
            continue
        hypothesis = hypothesis_of(plan, verdict["hypothesis_id"]) or {}
        key = hypothesis.get("claim_key", "")
        direction = (hypothesis.get("decision_rule") or {}).get("direction") or ""
        columns_key = program_claim_key(hypothesis.get("program") or {}, direction)
        label: dict[str, Any] = {}
        earlier = next((e for k in (key, columns_key) if k and (e := prior.earlier_runs(k))), None)
        if earlier:
            label |= {
                "claim_key": key,
                "earlier_runs": earlier.count,
                "run_ids": earlier.run_ids,
            }
        if seen_count:
            label |= {"seen_runs": seen_count, "seen_run_ids": seen_ids}
        if unreadable is not None:
            label["unreadable_run_ids"] = unreadable.run_ids
        if label:
            verdict["not_fresh"] = label
    put(ws, "verdicts", verdicts)


def derive(ctx: RunContext, ws: Workspace) -> None:
    """Everything that follows from the released results, in order. A step whose last object is
    saved is not run again, so a run that a stop cut in the middle finishes only what is missing.
    Nothing here posts to the Platform."""
    if ws.get("replication") is None:
        validate_externally(ctx, ws)
    if ws.get("evalues") is None:  # the last object ``judge_results`` saves
        branches.record_fallbacks(ws, handoff.all_results(ws))
        branches.record_separation_merges(ws, handoff.all_results(ws))
        describe_shape(ctx, ws)
        judge_results(ws, exposure_contrasts(ctx, ws), mapping(ws, "dry_runs"))
    label_not_fresh(ctx, ws)
    if ws.get("replicator") is None:
        rerun(ctx, ws)
    if ws.get(rivals.KEY) is None:
        rivals.run_rival_tests(ws)
    describe_exposure_groups(ctx, ws)
    describe_figure_sets(ctx, ws)


def finish_derivation(ctx: RunContext, ws: Workspace) -> None:
    """On every start of the work step: finish the derivation that a stop cut after the Platform
    released the results. ``request_unseal`` runs it, and a tool call that a stop cut is never run
    again, so without this the replicator, and any judging after the cut, would stay undone. Does
    nothing while the results are sealed or when the derivation is complete."""
    if sealed(ws) or ws.get("results") is None:
        return
    derive(ctx, ws)
