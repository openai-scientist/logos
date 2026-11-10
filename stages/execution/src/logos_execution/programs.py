"""The programs of a locked plan as the run computes them: the main programs (confirmatory), the
forks and the negative controls (robustness), each on the confirmation part with its own seed.

A program is computed in the engine, over the table the Platform sent, and its result goes to the
Platform's envelope. The result is never kept in the workspace before the unseal: the workspace
holds only the receipt."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from logos_contract.artifacts import AnalysisFamily, DataCard, IndexedExperiment
from logos_contract.envelope import EnvelopeEntry, result_sha256
from logos_contract.handoff import AnalysisPlan
from logos_engine import EnvelopeRefused, RunContext
from logos_engine.harness import Workspace
from logos_engine.publish import PlatformClosed, PlatformError

from logos_execution import branches, names, run_record
from logos_execution.data.controls import control_problem, negative_control_program
from logos_execution.data.missingness import sensitivity_result
from logos_execution.data.results import freedman_lane_body, program_result
from logos_execution.data.tables import part_rows
from logos_execution.workspace import (
    DataUnavailable,
    base_seed,
    card_for,
    held,
    limits_of,
    listing,
    lock_of,
    log_event,
    mapping,
    now,
    plan_of,
    put,
    snapshot_of,
)

MAIN, FORK, NEGATIVE_CONTROL, SENSITIVITY = "main", "fork", "negative_control", "sensitivity"
FREEDMAN_LANE = "freedman_lane"
CONFIRMATORY, ROBUSTNESS = "confirmatory", "robustness"


class NotDerived(Exception):
    """A negative control program the rule cannot derive; the message says why."""


@dataclass(frozen=True)
class Slot:
    """One program of the plan. ``index`` is its place in plan order and sets its seed."""

    index: int
    entry_id: str
    hypothesis_id: str
    kind: str
    envelope_kind: str  # "confirmatory" or "robustness"
    program: dict[str, Any] | None  # the plan's program; None for a negative control
    variable: str | None = None  # the outcome of a negative control


def slots(plan: AnalysisPlan, *, sensitivity: bool = False) -> list[Slot]:
    """Per hypothesis in plan order: the main program (confirmatory), its forks, its negative
    control (robustness). With ``sensitivity``, after them and in the same order, the missing-data
    sensitivity analysis of each main program (robustness), then the Freedman-Lane test of each
    linear main program with a covariate when the plan registers it (robustness); they come last
    so that they move no seed of the programs before them. They are not programs of the plan, so
    the callers that run or list the plan's programs leave them out."""
    found: list[Slot] = []

    def add(entry_id: str, hid: str, kind: str, envelope_kind: str, program, variable=None) -> None:
        found.append(Slot(len(found), entry_id, hid, kind, envelope_kind, program, variable))

    for hypothesis in plan.hypotheses:
        hid = hypothesis["id"]
        main = hypothesis["program"]
        add(main["experiment_id"], hid, MAIN, CONFIRMATORY, main)
        robustness = plan.robustness.get(hid) or {}
        for fork in robustness.get("forks") or []:
            add(fork["program"]["experiment_id"], hid, FORK, ROBUSTNESS, fork["program"])
        variable = (robustness.get("negative_control") or {}).get("variable")
        if variable:
            add(f"{hid}-negative-control", hid, NEGATIVE_CONTROL, ROBUSTNESS, None, variable)
    for hypothesis in plan.hypotheses if sensitivity else []:
        hid = hypothesis["id"]
        add(f"{hid}-sensitivity", hid, SENSITIVITY, ROBUSTNESS, hypothesis["program"])
    for hypothesis in (
        plan.hypotheses if sensitivity and branches.freedman_lane_registered(plan) else []
    ):
        main = hypothesis["program"]
        if main.get("family") == AnalysisFamily.linear_regression and main.get("covariates"):
            add(
                f"{hypothesis['id']}-freedman-lane",
                hypothesis["id"],
                FREEDMAN_LANE,
                ROBUSTNESS,
                main,
            )
    return found


def slot_of(plan: AnalysisPlan, entry_id: str) -> Slot | None:
    return next((s for s in slots(plan) if s.entry_id == entry_id), None)


def seed_of(ws: Workspace, slot: Slot) -> int:
    return base_seed(lock_of(ws)) + slot.index


def main_program(plan: AnalysisPlan, hid: str) -> IndexedExperiment:
    hypothesis = next(h for h in plan.hypotheses if h["id"] == hid)
    return IndexedExperiment.model_validate(hypothesis["program"])


def resolve(ctx: RunContext, ws: Workspace, slot: Slot) -> tuple[IndexedExperiment, DataCard]:
    """The program of the slot and the card it runs with: the card the rehearsal rebuilt for its
    hypothesis, widened by one release for a negative control and for each covariate of a fork
    that the card lacks. ``NotDerived`` when a control or a fork cannot be derived;
    ``DataUnavailable`` when the tables are not there."""
    plan = plan_of(ws)
    if slot.kind == FORK:
        program = IndexedExperiment.model_validate(slot.program)
        card = card_for(ctx, ws, slot.hypothesis_id, [])
        try:
            # a comparison fork may adjust for columns the hypothesis's own release left out
            return program, card_for(ctx, ws, slot.hypothesis_id, list(program.covariates))
        except DataUnavailable as error:
            raise NotDerived(f"{slot.entry_id} was not derived: {error}") from None
    if slot.kind != NEGATIVE_CONTROL:
        return IndexedExperiment.model_validate(slot.program), card_for(
            ctx, ws, slot.hypothesis_id, []
        )
    assert slot.variable is not None
    main = main_program(plan, slot.hypothesis_id)
    if problem := control_problem(snapshot_of(ws), main, slot.variable):
        raise NotDerived(f"the negative control of {slot.hypothesis_id} was refused: {problem}")
    try:
        card = card_for(ctx, ws, slot.hypothesis_id, [slot.variable])
        program, _ = negative_control_program(main, slot.variable, card)
    except (DataUnavailable, ValueError) as error:
        raise NotDerived(
            f"the negative control of {slot.hypothesis_id} was not derived: {error}"
        ) from None
    return program, card


def sensitivity(
    ctx: RunContext, ws: Workspace, slot: Slot, program: IndexedExperiment, card: DataCard
) -> dict[str, Any]:
    """The result of the missing-data sensitivity analysis of a main program. It has no estimate
    of its own (``estimate`` is None, so it is no program result); the analysis sits under
    ``sensitivity``. A computation that raises is a gap there, never a failed run."""
    limits = limits_of(ws)
    found = held(ctx, ws)
    try:
        body = sensitivity_result(
            program,
            card,
            found.primary,
            part_rows(found.labels, names.CONFIRMATION),
            seed_of(ws, slot),
            share_at=limits.missing_data_sensitivity_at,
            imputations=limits.sensitivity_imputations,
            deltas=limits.sensitivity_deltas,
            min_cell=limits.min_cell,
        )
    except Exception as error:  # noqa: BLE001 - a failed analysis is a recorded gap
        reason = f"the sensitivity analysis raised {type(error).__name__}"
        body = {"status": "gap", "gap": reason, "limitation": reason}
    return {
        "experiment_id": slot.entry_id,
        "hypothesis_id": slot.hypothesis_id,
        "kind": slot.kind,
        "estimate": None,
        "not_computed": None,
        "fallback": None,
        "diagnostics": [],
        "permutation_p": None,
        "permutation_floor": None,
        "outcome_sd": None,
        "n_used": 0,
        "sensitivity": body,
    }


def freedman_lane(
    ctx: RunContext, ws: Workspace, slot: Slot, program: IndexedExperiment, card: DataCard
) -> dict[str, Any]:
    """The result of the Freedman-Lane test of a linear main program. It has no estimate of its
    own (``estimate`` is None, so it is no program result); the test sits under
    ``freedman_lane``. A computation that raises is a gap there, never a failed run."""
    found = held(ctx, ws)
    try:
        body = freedman_lane_body(
            program,
            card,
            found.primary,
            part_rows(found.labels, names.CONFIRMATION),
            seed_of(ws, slot),
            limits_of(ws).permutation_k,
        )
    except Exception as error:  # noqa: BLE001 - a failed test is a recorded gap
        body = {"status": "gap", "gap": f"the test raised {type(error).__name__}"}
    return {
        "experiment_id": slot.entry_id,
        "hypothesis_id": slot.hypothesis_id,
        "kind": slot.kind,
        "estimate": None,
        "not_computed": None,
        "fallback": None,
        "diagnostics": [],
        "permutation_p": None,
        "permutation_floor": None,
        "outcome_sd": None,
        "n_used": 0,
        "freedman_lane": body,
    }


def compute(ctx: RunContext, ws: Workspace, slot: Slot) -> dict[str, Any]:
    """The result of the slot's program on the confirmation part, without its run time."""
    program, card = resolve(ctx, ws, slot)
    # the merge the sparse branch chose for this program (an extra analysis runs the main program)
    extra = slot.kind in (SENSITIVITY, FREEDMAN_LANE)
    program = branches.merged(
        ws, slot.program["experiment_id"] if extra else slot.entry_id, program
    )
    found = held(ctx, ws)
    if slot.kind == SENSITIVITY:
        return sensitivity(ctx, ws, slot, program, card)
    if slot.kind == FREEDMAN_LANE:
        return freedman_lane(ctx, ws, slot, program, card)
    result = program_result(
        program,
        card,
        found.primary,
        part_rows(found.labels, names.CONFIRMATION),
        seed_of(ws, slot),
        limits_of(ws).permutation_k,
        kind=slot.kind,
    )
    result.pop("seconds")
    return result


def post(ctx: RunContext, ws: Workspace, slot: Slot, result: dict[str, Any]) -> dict[str, Any]:
    """Put the result into the Platform's envelope; the receipt that stays in the workspace."""
    lock = lock_of(ws)
    entry = EnvelopeEntry(
        lock_id=lock.id,
        spec_hash=lock.spec_hash,
        entry_id=slot.entry_id,
        kind=slot.envelope_kind,  # type: ignore[arg-type]
        job_id=f"local-{slot.entry_id}",
        finished_at=now(),
        result=result,
        result_sha256=result_sha256(result),
    )
    receipt = ctx.envelope_post_blocking(entry)
    log_event(
        ws,
        {
            "kind": "post",
            "entry_id": slot.entry_id,
            "envelope": slot.envelope_kind,
            "job_id": entry.job_id,
            "result_sha256": entry.result_sha256,
            "received_at": receipt.received_at,
        },
    )
    return {
        "envelope": slot.envelope_kind,
        "kind": slot.kind,
        "hypothesis_id": slot.hypothesis_id,
        "job_id": entry.job_id,
        "result_sha256": entry.result_sha256,
        "received_at": receipt.received_at,
    }


def failed_twice(slot: Slot, reason: str) -> dict[str, Any]:
    """The result posted for a program whose computation failed again on a rerun: no estimate, so
    the judge gives its hypothesis the ``not_computed`` row."""
    return {
        "experiment_id": slot.entry_id,
        "hypothesis_id": slot.hypothesis_id,
        "kind": slot.kind,
        "estimate": None,
        "not_computed": f"the computation failed twice: {reason}",
        "fallback": None,
        "diagnostics": [],
        "permutation_p": None,
        "permutation_floor": None,
        "outcome_sd": None,
        "n_used": 0,
    }


def failure_reason(error: Exception) -> str:
    """The plain reason a computation failed, the same each time it fails the same way."""
    if isinstance(error, DataUnavailable):
        return str(error)
    return f"the computation raised {type(error).__name__}"


def compute_and_post(
    ctx: RunContext, ws: Workspace, slot: Slot, *, rerun: bool = False
) -> dict[str, Any]:
    """The workspace entry of the slot: a receipt, ``{"error": reason}`` for a computation that
    raised or a post the Platform did not take, or ``{"not_derived": reason}``. On a ``rerun`` a
    computation that raises again is posted as a result with no estimate; missing data stays an
    error entry, because the computation did not fail. A closed stage run is
    not an entry: it propagates and ends the run."""
    started: str | None = now()
    try:
        result = compute(ctx, ws, slot)
    except NotDerived as error:
        run_record.not_run(ws, slot.entry_id, slot.envelope_kind, str(error))
        return {"not_derived": str(error)}
    except Exception as error:  # noqa: BLE001 - any failure of the computation is the entry's error
        reason = failure_reason(error)
        run_record.attempt(
            ws, slot.entry_id, slot.envelope_kind, started, run_record.exit_reason(error), reason
        )
        if not rerun or isinstance(error, DataUnavailable):
            return {"error": reason}
        result = failed_twice(slot, reason)
        started = None  # the failed attempt is recorded
    try:
        receipt = post(ctx, ws, slot, result)
    except PlatformClosed as closed:
        _ended(ws, slot, started, closed, "the stage run was closed")
        raise
    except EnvelopeRefused as refused:
        why = f"the Platform refused the post ({refused.code}): {refused.message}"
        _ended(ws, slot, started, refused, why)
        return {"error": why}
    except PlatformError as failure:
        code = failure.code or "no code"
        why = f"the Platform could not take the post ({code}): {failure}"
        _ended(ws, slot, started, failure, why)
        return {"error": why}
    _ended(ws, slot, started, None, None)
    return receipt


def _ended(
    ws: Workspace, slot: Slot, started: str | None, error: BaseException | None, why: str | None
) -> None:
    """Record the attempt of a computation that ran and was posted or refused; ``started`` is None
    when a failed computation was recorded already."""
    if started is not None:
        run_record.attempt(
            ws, slot.entry_id, slot.envelope_kind, started, run_record.exit_reason(error), why
        )


def post_kind(ctx: RunContext, ws: Workspace, envelope_kind: str) -> None:
    """Compute and post every program of one envelope kind that has no receipt yet. Each entry is
    written as soon as it exists, so a receipt is never lost when a later post fails."""
    for slot in slots(plan_of(ws), sensitivity=True):
        envelope = mapping(ws, "envelope")
        if slot.envelope_kind != envelope_kind or "result_sha256" in envelope.get(
            slot.entry_id, {}
        ):
            continue
        put(ws, "envelope", {**envelope, slot.entry_id: compute_and_post(ctx, ws, slot)})


def receipts(ws: Workspace) -> dict[str, dict[str, Any]]:
    """The entries that reached the envelope."""
    return {k: v for k, v in mapping(ws, "envelope").items() if "result_sha256" in v}


def deviate(ws: Workspace, what: str, why: str) -> None:
    put(ws, "deviations", [*listing(ws, "deviations"), {"what": what, "why": why, "at": now()}])
