"""The code that runs before the agent: the three inputs, the tables, the lock check, the
rehearsal, the dry runs and the posting of the confirmatory and robustness results to the
Platform's envelope. A model sees nothing of this but the receipts.

Such a result is held in a local variable, posted, and dropped; the workspace keeps the receipt.
So no estimate, interval or p-value of the confirmatory analysis is in the workspace before the
unseal, whatever the agent reads."""

from __future__ import annotations

import json
from typing import Any

from logos_contract.artifacts import (
    BLIND_END_ACCEPTED_PARAM,
    InfoTier,
    Signal,
    SignalKind,
    SignalRefs,
    SignalSeverity,
)
from logos_contract.handoff import AnalysisPlan, DatasetSnapshot, Lock
from logos_engine import RunContext, StepError, research_ledger
from logos_engine.harness import Workspace, add_signal, load_views
from pydantic import ValidationError

from logos_execution import branches, names, programs, rewrite, run_record, search
from logos_execution.data import lockcheck
from logos_execution.data.dryrun import dry_run
from logos_execution.data.missingness import FLAG
from logos_execution.data.rehearsal import rehearse
from logos_execution.data.tables import part_rows, primary_source
from logos_execution.table_one import describe_exposure_groups
from logos_execution.workspace import (
    LIMIT_FIELDS,
    DataUnavailable,
    cards_of,
    held,
    limits_of,
    listing,
    lock_of,
    mapping,
    plan_of,
    put,
    snapshot_of,
)

INVALID_PARAMS = "INVALID_PARAMS"
DATASET_ADVICE = "Run the dataset stage first."
DESIGN_ADVICE = "Run the experiment design stage first."
#: The run parameter that holds the researcher's reason to run the locked plan as it is although
#: the stage ended before the unseal on an earlier run.
ACCEPTED_REASON_PARAM = BLIND_END_ACCEPTED_PARAM
_SHOWN = 3  # problems named in one reason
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


def _fallback_reason(ctx: RunContext) -> str | None:
    """Why a problem found before the unseal does not end this run, or None when it does: the
    returns to the design stage that the settings allow are spent (each send-back starts a new
    iteration; with none allowed, the default, this always holds), or the researcher recorded a
    reason to run the locked plan as it is."""
    accepted = (ctx.params or {}).get(ACCEPTED_REASON_PARAM)
    if isinstance(accepted, str) and accepted.strip():
        return f"the researcher accepted the problem: {accepted.strip()}"
    returns = ctx.request.iteration - 1
    if returns >= ctx.settings.blind_end_returns:
        return f"the {returns} allowed return(s) to the design stage are spent"
    return None


def without_program(plan: AnalysisPlan) -> list[str]:
    """The hypotheses of ``plan`` the design gave no program (no experiment id), in plan order."""
    return [
        str(h.get("id"))
        for h in plan.hypotheses
        if not (h.get("program") or {}).get("experiment_id")
    ]


def prelude_inputs(ctx: RunContext, ws: Workspace) -> None:
    """Read the snapshot, the plan and the lock; match the Platform's files to the sources."""
    snapshot = _read(ctx, names.SNAPSHOT, DatasetSnapshot, "the dataset snapshot", DATASET_ADVICE)
    plan = _read(ctx, names.PLAN, AnalysisPlan, "the analysis plan", DESIGN_ADVICE)
    row_mode = str(getattr(plan, "row_mode", "confirm") or "confirm")
    # an explore round has no lock yet: the researcher locks after the tree, in the next round
    lock = (
        None
        if row_mode == "explore" and ctx.input(names.LOCK) is None
        else _read(ctx, names.LOCK, Lock, "the lock", NO_LOCK_ADVICE)
    )
    if not plan.hypotheses:
        raise StepError(INVALID_PARAMS, "The analysis plan names no hypothesis.")
    if unplanned := without_program(plan):
        # every part of this stage reads each hypothesis through its program: a hypothesis the
        # design left with none cannot be run, and its result cannot be shown as anything
        raise StepError(
            INVALID_PARAMS,
            f"The analysis plan gives {', '.join(unplanned)} no program, so this stage cannot "
            "run or report them. Send the run back to the design stage to give each a program, "
            "or set it aside there with its reason.",
        )
    put(ws, "snapshot", snapshot.model_dump(mode="json"))
    put(ws, "plan", plan.model_dump(mode="json"))
    put(ws, "row_mode", row_mode)
    if lock is not None:
        put(ws, "lock", lock.model_dump(mode="json"))
    research_ledger.seed(
        ws, plan.ledger, asked=research_ledger.asked_of(load_views(ctx), "execution")
    )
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
    put(ws, "blind_fallback", _fallback_reason(ctx))
    for name in ("envelope", "dry_runs", "skipped"):
        put(ws, name, {})
    for name in ("deviations", "envelope_log", "ledger", "blind_end", "blind_warnings"):
        put(ws, name, [])
    run_record.start(ws)


def prelude_lock(ctx: RunContext, ws: Workspace) -> None:
    """Load the tables and check that the plan in hand is the plan that was locked."""
    try:
        found = held(ctx, ws)
    except DataUnavailable as error:
        put(ws, "lock_check", [str(error)])
        return
    files = mapping(ws, "files")
    primary = str(primary_source(snapshot_of(ws)).get("id"))
    if primary in files:
        put(
            ws,
            "files",
            files | {primary: files[primary] | {"content_sha256": found.content_sha256}},
        )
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
    found = held(ctx, ws)
    entries = rehearse(
        plan_of(ws), snapshot_of(ws), found.primary, limits_of(ws).min_cell, found.answers
    )
    put(ws, "rehearsal", entries)


def _clean(ws: Workspace) -> str | None:
    """Why the programs do not run, or None when they may. A rehearsal that is not clean does not
    stop a run whose fallback is set; a plan that differs from its lock always does."""
    if ws.get("lock_check"):
        return "the lock check found problems, so nothing was computed or posted"
    if not clean_rehearsal(ws) and not ws.get("blind_fallback"):
        return "the rehearsal is not clean, so nothing was computed or posted"
    if ws.get("blind_end"):
        return "the run ended before the unseal, so nothing was computed or posted"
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
    ran: dict[str, Any] = {}
    drift: list[dict[str, Any]] = []
    tolerance = branches.drift_tolerance(plan, limits.drift_tolerance)
    sparse_below = branches.sparse_threshold(plan)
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
            sparse_below,
        )
        runs[slot.entry_id] = run
        ran[slot.entry_id] = program
        if run["drift"] is not None and abs(run["drift"]) > tolerance:
            drift.append(
                {
                    "experiment_id": slot.entry_id,
                    "drift": run["drift"],
                    "drift_tolerance": tolerance,
                    "planned_n": planned,
                }
            )
    put(ws, "dry_runs", runs)
    put(ws, "drift", drift)
    branches.follow(ws, {s.entry_id: s.hypothesis_id for s in programs.slots(plan)}, ran)


def _problems(ws: Workspace) -> list[str]:
    """What is wrong with the plan before any result is computed: a plan that is not the locked
    plan, a rehearsal that is not clean, a program that does not build on the confirmation rows.
    Each reads only what the blind rule allows."""
    found: list[str] = []
    if problems := ws.get("lock_check"):
        found.append("the lock check found problems: " + "; ".join(problems[:_SHOWN]))
    elif not clean_rehearsal(ws):
        found.append(
            "the rehearsal is not clean: "
            + "; ".join(
                f"{e['hypothesis_id']}: {e['problem'] or 'the answer or the golden output differs'}"
                for e in (ws.get("rehearsal") or [])
                if not (e["answer_equal"] and e["golden_equal"])
            )
        )
    found += [f"the if-then tree sends the stage back: {s}" for s in listing(ws, branches.PROBLEMS)]
    for entry_id, run in mapping(ws, "dry_runs").items():
        reason = run.get("not_derived") or (run.get("flags") or {}).get("not_computed")
        if reason:
            found.append(
                f"the program {entry_id} does not build on the confirmation rows ({reason})"
            )
    return found


def _warnings(ws: Workspace) -> list[tuple[str, str, str]]:
    """Drift that no registered branch answered and differential missingness: (object, hypothesis
    id, sentence). They also occur on sound plans, so they warn and never end the run."""
    hypothesis_of = {s.entry_id: s.hypothesis_id for s in programs.slots(plan_of(ws))}
    found: list[tuple[str, str, str]] = []
    for item in listing(ws, "drift"):
        if item.get("branch"):
            continue  # a registered branch answered it
        found.append(
            (
                "drift",
                hypothesis_of[item["experiment_id"]],
                f"{item['experiment_id']} analyses rows whose count differs from the planned "
                f"{item['planned_n']} by {abs(item['drift']):.0%}, above the tolerance "
                f"{item['drift_tolerance']:.0%}",
            )
        )
    for entry_id, run in mapping(ws, "dry_runs").items():
        arms = run.get("missingness") or {}
        if arms.get("flag") == FLAG:
            found.append(
                (
                    "differential_missingness",
                    hypothesis_of[entry_id],
                    f"{entry_id} misses cells in the exposure arms at rates that differ by at "
                    f"least {arms['flag_at']:.0%}",
                )
            )
    return found


def _signal(ctx: RunContext, ws: Workspace, object_: str, hypotheses: list[str], text: str) -> None:
    add_signal(
        ws,
        Signal(
            kind=SignalKind.beyond_registered_branch,
            layer="L2",
            severity=SignalSeverity.blocking if object_ == "blind_end" else SignalSeverity.major,
            stage=ctx.engine_key,
            refs=SignalRefs(object=object_, hypotheses=hypotheses),
            info_tier=InfoTier.i1,
            detail=text,
        ),
    )


def prelude_blind_end(ctx: RunContext, ws: Workspace) -> None:
    """Decide, from what the plan and the dry runs show and before anything is posted, whether the
    run ends before the unseal. It does only while the settings allow a return to the design stage
    (``blind_end_returns``, none by default); once the allowed returns are spent, or the researcher
    accepted the problem, the problem is a gap and the locked plan runs as it is. A plan that is
    not the locked plan ends the run in every case.
    An end before the unseal still describes the analysed rows by exposure group, so the writing
    stage has results to start from."""
    problems = _problems(ws)
    fallback = ws.get("blind_fallback")
    stops = [p for p in problems if p.startswith("the lock check")] if fallback else problems
    if stops:
        put(ws, "blind_end", stops)
        _signal(ctx, ws, "blind_end", [], "; ".join(stops))
        describe_exposure_groups(ctx, ws)
    ignored = [f"{p} ({fallback})" for p in problems if p not in stops]
    warned = _warnings(ws)
    put(ws, "blind_warnings", [*ignored, *[sentence for _, _, sentence in warned]])
    if ignored:
        _signal(ctx, ws, "blind_end_ignored", [], "; ".join(ignored))
    for object_, hypothesis_id, sentence in warned:
        _signal(ctx, ws, object_, [hypothesis_id], sentence)


def blind_gaps(ws: Workspace) -> list[str]:
    """The gaps the early end or the warnings leave, in fixed words."""
    ended = [
        f"ended before the unseal: {reason.rstrip('.')}. "
        "The plan needs a change; send the stage back to experiment_design."
        for reason in ws.get("blind_end") or []
    ]
    return [*ended, *[f"warning before the unseal: {w}" for w in ws.get("blind_warnings") or []]]


def prelude_envelope(ctx: RunContext, ws: Workspace) -> None:
    """Compute the confirmatory programs (the main ones), then the robustness programs (forks and
    negative controls), and post each result."""
    if reason := _clean(ws):
        _skip(ws, "envelope", reason)
        return
    programs.post_kind(ctx, ws, programs.CONFIRMATORY)
    programs.post_kind(ctx, ws, programs.ROBUSTNESS)


def prelude_chosen_code(ctx: RunContext, ws: Workspace) -> None:
    """Run once on the confirmation rows, through the runner and the sandbox, the stored code of
    each own-code finding the researcher chose and the plan locked (``search.confirm_chosen``).
    Its result waits in the envelope with the programs', and a second agent rewrites the analysis
    from the locked specification for the comparison after the unseal (``rewrite.py``)."""
    if reason := _clean(ws):
        _skip(ws, "chosen_code", reason)
        return
    search.confirm_chosen(ctx, ws)
    for commit in search.state(ws)["commits"]:
        rewrite.second_computation(ctx, ws, commit["node_id"])


PRELUDE = [
    prelude_inputs,
    prelude_lock,
    prelude_rehearsal,
    prelude_dry_runs,
    prelude_blind_end,
    prelude_envelope,
    prelude_chosen_code,
]
