"""The local path: a dataset that stays on the researcher's machine is computed by a Local Node.

The stage sends ``execution`` jobs and gets released answers back; it never sees a row. The
Platform puts the dataset's facts in ``params["dataset"]``; ``storage == "local"`` marks the path.
One ``prelude`` job per run answers the lock check, the rehearsal and the cards of the plan; one
``program`` job per slot answers a program on the confirmation rows. What the Node does not
compute is a named gap, "Not computed on the Local Node: <name>", never a failure."""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

from logos_contract import ExecutionAsk, JobRequest, JobResult
from logos_contract.artifacts import DataCard, IndexedExperiment
from logos_engine import RunContext, StepError
from logos_engine.harness import Workspace

from logos_execution import workspace as w
from logos_execution.data.tables import cleaning_recipe

GAP = "Not computed on the Local Node: "
PLAN_SEALED = "plan_sealed"
PLAN_SEALED_REASON = (
    "This file's confirmation rows are already locked to another analysis plan. "
    "Start the study on a new data file."
)
_START_NODE = "Start the Local Node, then run this stage again."
_KEPT = 2  # runs whose prelude answer is held in memory at once


@dataclass
class Prelude:
    """The answer of a run's prelude job and the cards parsed from it; memory only."""

    execution: dict[str, Any]
    cards: dict[str, DataCard]


_lock = threading.Lock()
_preludes: OrderedDict[str, Prelude] = OrderedDict()


def is_local(ctx: RunContext) -> bool:
    return ((ctx.params or {}).get("dataset") or {}).get("storage") == "local"


def gap(name: str) -> str:
    return f"{GAP}{name}"


def _info(ctx: RunContext) -> dict[str, Any]:
    return (ctx.params or {}).get("dataset") or {}


def _ask(ctx: RunContext, ws: Workspace, **fields: Any) -> JobRequest:
    """The job for this run's plan; a plan with a cleaning recipe is not sent (the Node would
    clean the table another way than the relations answers it)."""
    snapshot = w.snapshot_of(ws)
    if cleaning_recipe(snapshot) is not None:
        raise w.DataUnavailable(gap("cleaning recipe"))
    info = _info(ctx)
    ask = ExecutionAsk(
        filename=info.get("original_filename") or "",
        snapshot=snapshot,
        plan=w.plan_of(ws),
        lock=w.lock_of(ws),
        min_cell=w.limits_of(ws).min_cell,
        **fields,
    )
    return JobRequest(
        kind="execution",
        dataset_version_id=info.get("dataset_version_id") or "",
        snapshot_sha256=info.get("sha256") or "",
        execution=ask,
    )


def _run(ctx: RunContext, request: JobRequest) -> JobResult:
    """Run a job; a refusal is the caller's answer, a technical failure raises."""
    timeout = ctx.settings.local_job_timeout_seconds
    result = ctx.run_job_blocking(request, timeout_seconds=timeout)
    if result.status == "failed_technical" and result.error != "timeout in poll":
        # a rerun would find the same failed job: ask the Node once more
        result = ctx.run_job_blocking(request, timeout_seconds=timeout, fresh=True)
    if result.status in ("done", "not_computed"):
        return result
    if result.status == "snapshot_changed":
        raise StepError(
            "DATASET_CHANGED",
            "The file changed after it was registered. Register it again, then start a new run.",
        )
    if result.error == "timeout in poll":
        raise StepError("RUNNER_OFFLINE", f"No Local Node answered in time. {_START_NODE}")
    raise StepError(
        "RUNNER_FAILED",
        f"The Local Node could not compute ({result.error or 'no reason given'}). {_START_NODE}",
    )


def run_prelude_job(ctx: RunContext, ws: Workspace) -> dict[str, Any]:
    """``{content_sha256, lock_check, rehearsal, cards}`` of the Node's prelude, asked once per
    run and kept in memory, never in the workspace. ``DataUnavailable`` when it is not computed."""
    return _prelude(ctx, ws).execution


def local_cards(ctx: RunContext, ws: Workspace) -> dict[str, DataCard]:
    """The card of each hypothesis, rebuilt from the prelude's release."""
    return _prelude(ctx, ws).cards


def _prelude(ctx: RunContext, ws: Workspace) -> Prelude:
    with _lock:
        if ctx.run_id in _preludes:
            _preludes.move_to_end(ctx.run_id)
            return _preludes[ctx.run_id]
    result = _run(ctx, _ask(ctx, ws, op="prelude"))
    if result.status == "not_computed":
        raise w.DataUnavailable(gap(f"prelude ({result.error})"))
    answer = result.execution
    if not isinstance(answer, dict) or not {"lock_check", "rehearsal", "cards"} <= set(answer):
        raise StepError("RUNNER_FAILED", f"The Local Node sent no prelude. {_START_NODE}")
    found = Prelude(
        answer, {hid: DataCard.model_validate(card) for hid, card in answer["cards"].items()}
    )
    with _lock:
        _preludes[ctx.run_id] = found
        while len(_preludes) > _KEPT:
            _preludes.popitem(last=False)
    return found


def _skeleton(program: IndexedExperiment, kind: str) -> dict[str, Any]:
    """The keys of a ``program_result`` with nothing in them."""
    return {
        "experiment_id": program.experiment_id,
        "hypothesis_id": program.hypothesis_ids[0],
        "kind": kind,
        "estimate": None,
        "not_computed": None,
        "fallback": None,
        "diagnostics": [],
        "se_method": None,
        "permutation_p": None,
        "permutation_floor": None,
        "outcome_sd": None,
        "n_used": 0,
    }


def run_program_job(
    ctx: RunContext, ws: Workspace, slot: Any, program: IndexedExperiment, card: DataCard
) -> dict[str, Any]:
    """The result of ``program`` on the confirmation rows, in the form of ``program_result``
    without its run time. A job the Node does not compute is a result with ``not_computed`` set,
    no estimate and no rows."""
    # Branch decisions read the workspace, which uses this module for Local Node cards.
    from logos_execution import branches  # noqa: PLC0415

    request = _ask(
        ctx,
        ws,
        op="program",
        program=program,
        card=card,
        seed=w.base_seed(w.lock_of(ws)) + slot.index,
        permutation_k=w.limits_of(ws).permutation_k,
        kind=slot.kind,
        merge_rare_below=branches.separation_rows(w.plan_of(ws)),
    )
    result = _run(ctx, request)
    answer = _skeleton(program, slot.kind)
    if result.status == "not_computed":
        return {**answer, "not_computed": result.error}
    if not isinstance(result.execution, dict):
        raise StepError("RUNNER_FAILED", f"The Local Node sent no result. {_START_NODE}")
    # The release leaves out a key that holds nothing; the stage reads every key.
    return {**answer, **result.execution}
