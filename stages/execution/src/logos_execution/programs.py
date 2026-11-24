"""The programs of a locked plan as the run computes them: the main programs (confirmatory), the
forks and the negative controls (robustness), each on the confirmation part with its own seed.

A program is computed in the engine, over the table the Platform sent, and its result goes to the
Platform's envelope. The result is never kept in the workspace before the unseal: the workspace
holds only the receipt."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from logos_contract.artifacts import AnalysisFamily, DataCard, IndexedExperiment
from logos_contract.envelope import EnvelopeEntry, result_sha256
from logos_contract.handoff import AnalysisPlan
from logos_engine import EnvelopeRefused, RunContext
from logos_engine.harness import Actor, Workspace
from logos_engine.publish import PlatformClosed, PlatformError

from logos_execution import branches, local, names, run_record
from logos_execution.data import doubts
from logos_execution.data.controls import control_problem, negative_control_program
from logos_execution.data.missingness import sensitivity_result
from logos_execution.data.results import (
    FORK,
    NO_PERMUTATION,
    freedman_lane_body,
    program_result,
)
from logos_execution.data.tables import part_rows
from logos_execution.second_path import UNPROVEN, second_path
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

MAIN, NEGATIVE_CONTROL, SENSITIVITY = "main", "negative_control", "sensitivity"
FREEDMAN_LANE = "freedman_lane"
DATA_DOUBT = doubts.DATA_DOUBT
CONFIRMATORY, ROBUSTNESS = "confirmatory", "robustness"
#: The suffix of the envelope entry that holds a main program computed again under an amendment.
AMENDED = "-amended"
#: The event that names the program code starts to compute, its place and the count: in the
#: sealed analysis (``SEALED``) and when every program is computed again after the unseal
#: (``RERUN``). Every field comes from the locked plan and none from a result, so while the results
#: are sealed the event says only what the plan already says.
PROGRESS = f"{names.ENGINE_KEY}.progress"
SEALED, RERUN = "sealed", "rerun"
_PHASE_WORDS = {
    SEALED: "Computing the sealed results",
    RERUN: "Computing every result again after the unseal",
}


class NotDerived(Exception):
    """A negative control program the rule cannot derive; the message says why."""


@dataclass(frozen=True)
class Slot:
    """One program of the plan. ``index`` is its place in plan order and sets its seed; a fork
    for doubts about missing cells shares the index of its hypothesis's missing-data sensitivity
    analysis, so that the two report the same imputations."""

    index: int
    entry_id: str
    hypothesis_id: str
    kind: str
    envelope_kind: str  # "confirmatory" or "robustness"
    program: dict[str, Any] | None  # the plan's program; None for a negative control
    variable: str | None = None  # the outcome of a negative control
    requests: tuple[dict[str, Any], ...] = ()  # the doubts of the dataset stage a fork answers


def slots(plan: AnalysisPlan, *, sensitivity: bool = False) -> list[Slot]:
    """Per hypothesis in plan order: the main program (confirmatory), its forks, its negative
    control (robustness). With ``sensitivity``, after them and in the same order, the missing-data
    sensitivity analysis of each main program (robustness), then the Freedman-Lane test of each
    linear main program with a covariate when the plan registers it (robustness), then the forks
    for the doubts the plan carries (robustness); they come last so that they move no seed of the
    programs before them. They are not programs of the plan, so the callers that run or list the
    plan's programs leave them out."""
    found: list[Slot] = []

    def add(
        entry_id: str,
        hid: str,
        kind: str,
        envelope_kind: str,
        program,
        variable=None,
        requests=(),
        index=None,
    ) -> None:
        place = len(found) if index is None else index
        found.append(
            Slot(place, entry_id, hid, kind, envelope_kind, program, variable, tuple(requests))
        )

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
    places = {s.hypothesis_id: s.index for s in found if s.kind == SENSITIVITY}
    for hypothesis in plan.hypotheses if sensitivity else []:
        hid = hypothesis["id"]
        for number, requests in enumerate(doubts.fork_groups(hypothesis), 1):
            add(
                f"{hid}-doubt-{number}",
                hid,
                DATA_DOUBT,
                ROBUSTNESS,
                hypothesis["program"],
                requests=requests,
                index=places[hid] if requests[0]["kind"] == doubts.MISSING_NOT_AT_RANDOM else None,
            )
    return found


def slot_of(plan: AnalysisPlan, entry_id: str) -> Slot | None:
    """The slot with this id, among the programs of the plan and the extra programs that follow
    them (``slots`` with ``sensitivity``), so that a failed extra program can be repaired by id."""
    return next((s for s in slots(plan, sensitivity=True) if s.entry_id == entry_id), None)


def seed_of(ws: Workspace, slot: Slot) -> int:
    return base_seed(lock_of(ws)) + slot.index


def main_program(plan: AnalysisPlan, hid: str) -> IndexedExperiment:
    hypothesis = next(h for h in plan.hypotheses if h["id"] == hid)
    return IndexedExperiment.model_validate(hypothesis["program"])


#: The fields of a fork that may differ from its main program without changing the computation.
_NAMING = ("experiment_id", "plan_section", "role")


def _analysed_rows(dry_run: dict[str, Any] | None) -> int | None:
    """The rows the dry run analysed (its last step), or None when it shows no exact count."""
    steps = (dry_run or {}).get("steps") or []
    rows = steps[-1].get("rows") if steps else None
    return rows if isinstance(rows, int) else None


def main_again(plan: AnalysisPlan, dry_runs: dict[str, Any], slot: Slot) -> str | None:
    """Why a fork would compute its main program again, or None. It does when it differs from the
    main program only by population filters it adds and its dry run analyses as many rows as the
    main program's: a filter that removes no row leaves the same rows, so the fork is no
    robustness check (a trim at a percentile that is the largest value). Only row counts of the
    dry runs are read, never a result."""
    main = main_program(plan, slot.hypothesis_id).model_dump(mode="json")
    fork = IndexedExperiment.model_validate(slot.program).model_dump(mode="json")
    added = [f for f in fork["population"] if f not in main["population"]]
    same = all(fork[k] == main[k] for k in fork if k not in (*_NAMING, "population")) and all(
        f in fork["population"] for f in main["population"]
    )
    rows = _analysed_rows(dry_runs.get(main["experiment_id"]))
    if not added or not same or rows is None or rows != _analysed_rows(dry_runs.get(slot.entry_id)):
        return None
    filters = ", ".join(f["variable"] for f in added)
    return (
        f"{slot.entry_id} was not computed: its filter on {filters} removes none of the {rows} "
        f"rows that {main['experiment_id']} analyses, so it is the main program again and not "
        "a robustness check"
    )


def resolve(ctx: RunContext, ws: Workspace, slot: Slot) -> tuple[IndexedExperiment, DataCard]:
    """The program of the slot and the card it runs with: the card the rehearsal rebuilt for its
    hypothesis, widened by one release for a negative control and for each covariate of a fork
    that the card lacks. ``NotDerived`` when a control or a fork cannot be derived;
    ``DataUnavailable`` when the tables are not there."""
    plan = plan_of(ws)
    if slot.kind == FORK:
        if why := main_again(plan, mapping(ws, "dry_runs"), slot):
            raise NotDerived(why)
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


def data_doubt(
    ctx: RunContext, ws: Workspace, slot: Slot, program: IndexedExperiment, card: DataCard
) -> dict[str, Any]:
    """The result of a fork for doubts of the dataset stage. It has no estimate of its own
    (``estimate`` is None, so it is no program result and no verdict reads it); what the fork found
    sits under ``data_doubt``. A computation that raises is a gap there, never a failed run."""
    found = held(ctx, ws)
    try:
        body = doubts.fork_body(
            list(slot.requests),
            program,
            card,
            found.primary,
            part_rows(found.labels, names.CONFIRMATION),
            seed_of(ws, slot),
            limits_of(ws),
            branches.separation_rows(plan_of(ws)),
        )
    except Exception as error:  # noqa: BLE001 - a failed fork is a recorded gap
        body = {"status": "gap", "gap": f"the fork raised {type(error).__name__}"}
    return no_estimate(slot, data_doubt={"requests": list(slot.requests), **body})


def no_estimate(slot: Slot, **body: Any) -> dict[str, Any]:
    """The result of an extra program: no estimate of its own, so it is no program result and no
    verdict reads it; what it found sits under the one key of ``body``."""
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
        **body,
    }


def compute_local(
    ctx: RunContext, ws: Workspace, slot: Slot, program: IndexedExperiment, card: DataCard
) -> dict[str, Any]:
    """The slot on a Local Node: a main program, a fork or a negative control is a program job;
    an extra analysis that needs the rows is a named gap."""
    if slot.kind == SENSITIVITY:
        reason = local.gap("sensitivity")
        return no_estimate(slot, sensitivity={"status": "gap", "gap": reason, "limitation": reason})
    if slot.kind == FREEDMAN_LANE:
        return no_estimate(
            slot, freedman_lane={"status": "gap", "gap": local.gap("Freedman-Lane test")}
        )
    if slot.kind == DATA_DOUBT:
        return no_estimate(
            slot,
            data_doubt={
                "requests": list(slot.requests),
                "status": "gap",
                "gap": local.gap("data doubt fork"),
            },
        )
    result = local.run_program_job(ctx, ws, slot, program, card)
    if slot.kind == MAIN and result.get("estimate") is not None:
        result["second_path"] = {
            "status": UNPROVEN,
            "reason": local.gap("independent recomputation"),
        }
    return result


def compute(ctx: RunContext, ws: Workspace, slot: Slot) -> dict[str, Any]:
    """The result of the slot's program on the confirmation part, without its run time."""
    program, card = resolve(ctx, ws, slot)
    planned = program
    # the merge the sparse branch chose for this program (an extra analysis runs the main program)
    extra = slot.kind in (SENSITIVITY, FREEDMAN_LANE, DATA_DOUBT)
    program = branches.merged(
        ws, slot.program["experiment_id"] if extra else slot.entry_id, program
    )
    if local.is_local(ctx):
        return compute_local(ctx, ws, slot, program, card)
    found = held(ctx, ws)
    if slot.kind == SENSITIVITY:
        return sensitivity(ctx, ws, slot, program, card)
    if slot.kind == FREEDMAN_LANE:
        return freedman_lane(ctx, ws, slot, program, card)
    if slot.kind == DATA_DOUBT:
        return data_doubt(ctx, ws, slot, program, card)
    result = program_result(
        program,
        card,
        found.primary,
        part_rows(found.labels, names.CONFIRMATION),
        seed_of(ws, slot),
        limits_of(ws).permutation_k,
        kind=slot.kind,
        merge_rare_below=branches.separation_rows(plan_of(ws)),
    )
    result.pop("seconds")
    if slot.kind == MAIN:
        result["second_path"] = second_path_of(ctx, ws, slot.program, program == planned, result)
    return result


def second_path_of(
    ctx: RunContext,
    ws: Workspace,
    program: dict[str, Any],
    as_planned: bool,
    result: dict[str, Any],
) -> dict[str, Any]:
    """The second computation of the estimate of a main program, on the same rows, before the
    result is posted. ``as_planned`` is False when the program ran with levels merged by the
    sparse branch, which the second computation does not apply."""
    if as_planned:
        return second_path(ctx, ws, program, result)
    return {
        "status": UNPROVEN,
        "reason": "the program ran with levels merged by the sparse branch, which the second path "
        "lacks",
    }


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
        # This fixed refusal describes the snapshot's lock and carries no result.
        **(
            {"not_computed": local.PLAN_SEALED}
            if result.get("not_computed") == local.PLAN_SEALED
            else {}
        ),
        # only the status: the numbers of the second path stay in the envelope until the unseal
        **({"second_path": result["second_path"]["status"]} if "second_path" in result else {}),
    }


def amended_entry(entry_id: str) -> str:
    return entry_id + AMENDED


def compute_amended(
    ctx: RunContext, ws: Workspace, program: IndexedExperiment, amendment: dict[str, Any]
) -> dict[str, Any]:
    """The result of a main program under the amendment the researcher approved: the same rows,
    seed, card and merges as the locked main program, with ``amendment`` (which carries the
    amended program) in the result, so its hash covers what changed."""
    plan = plan_of(ws)
    slot = slot_of(plan, program.experiment_id)
    assert slot is not None and slot.kind == MAIN
    card = card_for(ctx, ws, slot.hypothesis_id, [])
    found = held(ctx, ws)
    merged = branches.merged(ws, slot.entry_id, program)
    result = program_result(
        merged,
        card,
        found.primary,
        part_rows(found.labels, names.CONFIRMATION),
        seed_of(ws, slot),
        limits_of(ws).permutation_k,
        kind=MAIN,
        merge_rare_below=branches.separation_rows(plan),
    )
    result.pop("seconds")
    # the amended main is a confirmatory estimate too: it has its second computation, on its own
    # program
    result["second_path"] = second_path_of(
        ctx, ws, program.model_dump(mode="json"), merged == program, result
    )
    return {**result, "amendment": amendment}


def post_amended(ctx: RunContext, ws: Workspace, result: dict[str, Any]) -> dict[str, Any]:
    """Seal the amended result as a second confirmatory entry beside the locked one, which stays
    final; the receipt that stays in the workspace."""
    slot = slot_of(plan_of(ws), result["experiment_id"])
    assert slot is not None
    return post(ctx, ws, replace(slot, entry_id=amended_entry(slot.entry_id)), result)


def failed_twice(slot: Slot, reason: str) -> dict[str, Any]:
    """The result posted for a program whose computation failed again on a rerun: no estimate, so
    the judge gives its hypothesis the ``not_computed`` row. An extra program carries the gap under
    its own key, where the bundle reads it."""
    gap = {"status": "gap", "gap": reason}
    if slot.kind == DATA_DOUBT:
        return no_estimate(slot, data_doubt={"requests": list(slot.requests), **gap})
    if slot.kind == SENSITIVITY:
        return no_estimate(slot, sensitivity={**gap, "limitation": reason})
    if slot.kind == FREEDMAN_LANE:
        return no_estimate(slot, freedman_lane=gap)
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
        **({"permutation_not_run": NO_PERMUTATION} if slot.kind == FORK else {}),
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


def say_progress(
    ctx: RunContext, phase: str, place: int, total: int, entry_id: str, hid: str, kind: str
) -> None:
    """The ``PROGRESS`` event for the program code starts now. It never pauses the run: it is
    sent between two computations of one step, and a pause there would drop the step's work."""
    ctx.emit(
        PROGRESS,
        {
            "phase": phase,
            "place": place,
            "total": total,
            "entry_id": entry_id,
            "hypothesis_id": hid,
            "kind": kind,
        },
        f"{_PHASE_WORDS[phase]}: program {place} of {total}, {entry_id}",
        check=False,
    )


def sealed_order(plan: AnalysisPlan) -> list[Slot]:
    """The programs in the order the sealed analysis computes them: the confirmatory ones, then
    the robustness ones, each in plan order."""
    found = slots(plan, sensitivity=True)
    return [s for kind in (CONFIRMATORY, ROBUSTNESS) for s in found if s.envelope_kind == kind]


def post_kind(ctx: RunContext, ws: Workspace, envelope_kind: str) -> None:
    """Compute and post every program of one envelope kind that has no receipt yet, each after a
    ``PROGRESS`` event with its place among all the programs. Each entry is written as soon as it
    exists, so a receipt is never lost when a later post fails."""
    order = sealed_order(plan_of(ws))
    for place, slot in enumerate(order, start=1):
        envelope = mapping(ws, "envelope")
        if slot.envelope_kind != envelope_kind or "result_sha256" in envelope.get(
            slot.entry_id, {}
        ):
            continue
        say_progress(ctx, SEALED, place, len(order), slot.entry_id, slot.hypothesis_id, slot.kind)
        put(ws, "envelope", {**envelope, slot.entry_id: compute_and_post(ctx, ws, slot)})


def receipts(ws: Workspace) -> dict[str, dict[str, Any]]:
    """The entries that reached the envelope."""
    return {k: v for k, v in mapping(ws, "envelope").items() if "result_sha256" in v}


def deviate(ws: Workspace, what: str, why: str, *, actor: Actor) -> None:
    """Add a deviation to the log; ``actor`` says who wrote it. Only an entry code wrote can change
    the run status of a program."""
    entry = {"what": what, "why": why, "at": now(), "actor": actor.value}
    put(ws, "deviations", [*listing(ws, "deviations"), entry])
