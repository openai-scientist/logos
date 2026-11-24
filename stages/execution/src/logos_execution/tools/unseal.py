"""request_unseal and rerun_program: the two tools around the Platform's envelope."""

from __future__ import annotations

from typing import Any

from logos_contract.actions import CATALOGUE
from logos_contract.envelope import UnsealRequest
from logos_engine import EnvelopeRefused, Tool
from logos_engine.context import RunContext
from logos_engine.harness import Actor, HarnessTool, Workspace, current_workspace
from logos_engine.harness.loop import peek
from logos_engine.narrate import add as add_sentences
from logos_engine.narrate import narrate
from pydantic import BaseModel, Field

from logos_execution import items, judging, programs, search
from logos_execution.names import ENGINE_KEY
from logos_execution.tools.common import refuse
from logos_execution.workspace import lock_of, mapping, plan_of, put, sealed

UNSEAL = CATALOGUE["execution.unseal"]
RERUN = CATALOGUE["execution.rerun"]
#: The items that must be green before the results may be opened. A failed rehearsal, dry run or
#: robustness check is a stated limit, not a refusal.
BEFORE_UNSEAL = ("lock", "confirmatory")
UNSEALED = f"{ENGINE_KEY}.unsealed"
add_sentences(
    {
        "en": {UNSEALED: "The results are opened now; {sealed} confirmatory results were sealed."},
        "vi": {
            UNSEALED: "Đã mở niêm phong kết quả; trước đó có {sealed} kết quả xác nhận bị "
            "niêm phong."
        },
    }
)


def unseal_refusal(ws: Workspace) -> str | None:
    """Why the results cannot be opened yet, or None. The tool's own refusal, and its precheck: a
    call code can already refuse never reaches the pipeline."""
    if ended := ws.get("blind_end"):
        return "the run ended before the unseal: " + "; ".join(ended)
    if unmet := items.unmet(ws, BEFORE_UNSEAL):
        return "these items are not met: " + "; ".join(unmet)
    return None


class NoArgs(BaseModel):
    pass


def _unseal_precheck(args: NoArgs) -> str | None:
    ws = current_workspace()
    return unseal_refusal(ws) if sealed(ws) else None


def _unseal(ctx: RunContext, args: NoArgs) -> dict[str, Any]:
    ws = current_workspace()
    if sealed(ws):
        if reason := unseal_refusal(ws):
            return refuse(reason)
        lock = lock_of(ws)
        named = search.entries_for_unseal(ctx, ws)
        request = UnsealRequest(
            lock_id=lock.id,
            spec_hash=lock.spec_hash,
            # the confirm results of the committed approaches are held by the Platform too, and
            # every result of the lock is named; a search that is not settled is dropped and the
            # list is the programs' alone
            entry_ids=sorted({*programs.receipts(ws), *named}),
            # no click: the Platform holds the order (every result posted and named), the lock was
            # the researcher's decision
            approved_by="auto",
            contract_status={row["key"]: row["state"] for row in peek(items.CONTRACT, ws)},
        )
        try:
            released = ctx.unseal_blocking(request)
        except EnvelopeRefused as refused:
            left_out = search.left_out_ids(refused)
            if not (named or left_out or search.state(ws)["commits"]):
                return refuse(
                    f"the Platform refused the unseal ({refused.code}): {refused.message}"
                )
            # the search was refused: it stops, and the unseal is asked once more with the
            # programs and exactly the held entries the refusal names as left out
            search.drop(ctx, ws, f"the Platform refused the unseal ({refused.code})")
            request = request.model_copy(
                update={"entry_ids": sorted({*programs.receipts(ws), *left_out})}
            )
            try:
                released = ctx.unseal_blocking(request)
            except EnvelopeRefused as again:
                return refuse(f"the Platform refused the unseal ({again.code}): {again.message}")
        judging.store_results(ws, released)
        posted = {e for e in request.entry_ids if not search.is_search_entry(e)}
        sealed_count = sum(
            s.envelope_kind == programs.CONFIRMATORY and s.entry_id in posted
            for s in programs.slots(plan_of(ws))
        )
        ctx.emit(
            UNSEALED,
            {"sealed_results": sealed_count, "posted_results": len(posted)},
            narrate(
                ctx,
                UNSEALED,
                f"results opened after {sealed_count} confirmatory results were sealed",
                sealed=sealed_count,
            ),
            check=False,
        )
    elif ws.get("verdicts") is not None:
        return refuse("the results are unsealed already")
    # a run cut after the unseal and before the judging finishes the judging here
    judging.derive(ctx, ws)
    mains = {s.entry_id for s in programs.slots(plan_of(ws)) if s.kind == programs.MAIN}
    return {
        "ok": True,
        "unsealed_at": mapping(ws, "unseal")["unsealed_at"],
        "verdicts": {
            v["hypothesis_id"]: v["verdict"]
            for v in ws.get("verdicts") or []
            if v["experiment_id"] in mains
        },
        "next": "read verdicts, flags, grades, replication and replicator; then explore",
    }


class RerunArgs(BaseModel):
    entry_id: str = Field(description="The program whose computation failed (see envelope).")


def _rerun(ctx: RunContext, args: RerunArgs) -> dict[str, Any]:
    ws = current_workspace()
    if not sealed(ws):
        return refuse("the envelope is closed: a posted result is final")
    slot = programs.slot_of(plan_of(ws), args.entry_id)
    if slot is None:
        known = ", ".join(s.entry_id for s in programs.slots(plan_of(ws)))
        return refuse(f"{args.entry_id} is not a program of the plan; the programs are {known}")
    entry = mapping(ws, "envelope").get(slot.entry_id) or {}
    if "result_sha256" in entry:
        return refuse(f"{slot.entry_id} was posted: a posted result is final")
    if "error" not in entry:
        return refuse(f"{slot.entry_id} has no error to repair; nothing was computed or posted")
    reason = entry["error"]
    fresh = programs.compute_and_post(ctx, ws, slot, rerun=True)
    put(ws, "envelope", {**mapping(ws, "envelope"), slot.entry_id: fresh})
    programs.deviate(
        ws,
        f"rerun of {slot.entry_id}",
        f"rerun after a technical failure: {reason}",
        actor=Actor.code,
    )
    if "error" in fresh:
        return refuse(f"{slot.entry_id} failed again: {fresh['error']}")
    return {"ok": True, "entry_id": slot.entry_id, "received_at": fresh.get("received_at")}


def unseal_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "request_unseal",
                "Open the results of the confirmatory analysis, once the lock and the "
                "confirmatory analysis are in order. Code then judges each hypothesis, flags and "
                "grades it, runs the external validation and reruns every program to check its "
                "hash. After this call you may explore.",
                NoArgs,
                _unseal,
                mutates=True,
            ),
            UNSEAL.name,
            precheck=_unseal_precheck,
        ),
        HarnessTool(
            Tool(
                "rerun_program",
                "Compute and post again a program whose computation failed before the unseal "
                "(its entry in the object envelope has an error). A posted result is final.",
                RerunArgs,
                _rerun,
                mutates=True,
            ),
            RERUN.name,
        ),
    ]
