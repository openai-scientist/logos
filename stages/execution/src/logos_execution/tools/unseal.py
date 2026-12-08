"""request_unseal: the tool that opens the Platform's envelope, with the researcher's approval."""

from __future__ import annotations

from typing import Any

from logos_contract.actions import CATALOGUE
from logos_contract.envelope import UnsealRequest
from logos_engine import AskOption, EnvelopeRefused, Tool, observe
from logos_engine.context import RunContext
from logos_engine.harness import Actor, Workspace
from logos_engine.narrate import add as add_sentences
from logos_engine.narrate import narrate
from pydantic import BaseModel

from logos_execution import judging, programs, search
from logos_execution.names import ENGINE_KEY
from logos_execution.report_words import say
from logos_execution.tools.common import refuse
from logos_execution.workspace import all_rows_chosen, lock_of, mapping, plan_of, put, sealed

UNSEAL = CATALOGUE["execution.unseal"]
_SHOWN = 3  # problems named in one reason
UNSEALED = f"{ENGINE_KEY}.unsealed"
#: The workspace object that holds what the researcher typed when they did not open the results.
UNSEAL_DECLINED = "unseal_declined"
add_sentences(
    {
        "en": {
            UNSEALED: "The results are opened now. Released: {posted} in all, of which "
            "{sealed} confirmatory and {other} supporting checks."
        },
        "vi": {
            UNSEALED: "Đã mở niêm phong kết quả. Đã mở: {posted} kết quả, trong đó "
            "{sealed} kết quả xác nhận và {other} kiểm tra bổ trợ."
        },
    }
)


def _receipt_problems(ws: Workspace) -> list[str]:
    envelope = mapping(ws, "envelope")
    found: list[str] = []
    for slot in programs.slots(plan_of(ws)):
        if slot.kind != programs.MAIN:
            continue
        entry = envelope.get(slot.entry_id)
        if entry is None:
            found.append(
                f"{slot.entry_id} has no receipt: "
                + (mapping(ws, "skipped").get("envelope") or "it was not posted")
            )
        elif "error" in entry:
            found.append(f"{slot.entry_id} failed: {entry['error']}; call run_locked with it")
    return found


def unseal_refusal(ws: Workspace) -> str | None:
    """Why the results cannot be opened yet, or None: the run ended blind, the plan is not the
    locked plan, or a main program has no posted result. A failed rehearsal, dry run or robustness
    check is a stated limit, not a refusal."""
    if ended := ws.get("blind_end"):
        return "the run ended before the unseal: " + "; ".join(ended)
    problems = [*(ws.get("lock_check") or []), *_receipt_problems(ws)]
    if problems:
        more = f"; and {len(problems) - _SHOWN} more" if len(problems) > _SHOWN else ""
        return "the results cannot be opened yet: " + "; ".join(problems[:_SHOWN]) + more
    return None


class NoArgs(BaseModel):
    pass


#: The options of the question that opens the results; only ``APPROVE`` opens them.
APPROVE, NOT_NOW = "approve", "not_now"
#: The topic label of the question (at most 12 characters).
HEADER = "Open results"


def _opened(ws: Workspace, entry_ids: list[str], lang: str) -> str:
    """One short line per result the unseal opens: its hypothesis and what it is, from the plan's
    programs; an entry of the search has no program and is named as such."""
    by_entry = {s.entry_id: s for s in programs.slots(plan_of(ws), sensitivity=True)}
    lines = []
    for entry_id in entry_ids:
        slot = by_entry.get(entry_id.removesuffix(programs.AMENDED))
        if slot is None:
            lines.append(say("unseal_line_search", lang, entry=entry_id))
        elif slot.kind == programs.FORK:
            lines.append(say("unseal_line_fork", lang, hid=slot.hypothesis_id, entry=entry_id))
        else:
            kind = say(f"unseal_kind_{slot.kind}", lang)
            lines.append(say("unseal_line", lang, hid=slot.hypothesis_id, kind=kind))
    return "\n".join(lines)


def _researcher_approval(
    ctx: RunContext, ws: Workspace, lock_id: str, entry_ids: list[str]
) -> tuple[str, str]:
    """Put the unseal to the researcher (S4) and return ``(gate_id, "")`` when they approved it,
    else ``("", why not)``. An answer the agent or a default gave never opens the results, and
    the stored answer of a question is the same after a stop, so a rerun asks nothing twice."""
    lang = ws.ctx.language
    # a plan locked as exploratory holds no confirmatory result: the question does not call it one
    asked = "unseal_ask_exploratory" if all_rows_chosen(ws) else "unseal_ask"
    answer = ctx.ask(
        say(
            asked,
            lang,
            lock=lock_id,
            n=len(entry_ids),
            opened=_opened(ws, entry_ids, lang),
        ),
        [
            AskOption(
                id=APPROVE,
                label=say("unseal_approve", lang),
                description=say("unseal_approve_does", lang),
            ),
            AskOption(
                id=NOT_NOW,
                label=say("unseal_not_now", lang),
                description=say("unseal_not_now_does", lang),
            ),
        ],
        # the plan is locked and every program committed: opening is the next step. Only the
        # researcher's own answer opens it (below), so the recommendation never opens anything.
        APPROVE,
        say("unseal_why", lang),
        header=HEADER,
        action=UNSEAL.name,
        yours=True,
        data={"lock_id": lock_id, "entry_ids": sorted(entry_ids)},  # what the approval covers
        counted=False,  # code asks, not the agent: it spends none of the agent's questions
    )
    if answer.by != "researcher":
        return "", (
            "only the researcher opens the results, and no researcher answered; the results "
            "stay sealed and the run ends with the unseal open, so do not call it again"
        )
    if answer.option_id != APPROVE or not answer.gate_id:
        words = " ".join(answer.text.split())
        put(ws, UNSEAL_DECLINED, words, Actor.user, answer=answer)
        said = f' They said: "{words}".' if words else ""
        return "", (
            "the researcher did not open the results now; they stay sealed, so do not call "
            f"request_unseal again and finish with the unseal open.{said}"
        )
    return answer.gate_id, ""


def _unseal(ctx: RunContext, ws: Workspace) -> dict[str, Any]:
    if sealed(ws):
        if reason := unseal_refusal(ws):
            return refuse(reason)
        lock = lock_of(ws)
        named = search.entries_for_unseal(ctx, ws)
        # the confirm results of the committed approaches are held by the Platform too, and
        # every result of the lock is named; a search that is not settled is dropped and the
        # list is the programs' alone
        entry_ids = sorted({*programs.receipts(ws), *named})
        gate_id, declined = _researcher_approval(ctx, ws, lock.id, entry_ids)
        if declined:
            return refuse(declined)
        request = UnsealRequest(
            lock_id=lock.id,
            spec_hash=lock.spec_hash,
            entry_ids=entry_ids,
            approved_by="user",
            approval_gate_id=gate_id,
            # the two things the refusal above has just checked
            contract_status={"lock": "green", "confirmatory": "green"},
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
            # a changed set is a new question: the approval covers what was shown, no more
            entry_ids = sorted({*programs.receipts(ws), *left_out})
            gate_id, declined = _researcher_approval(ctx, ws, lock.id, entry_ids)
            if declined:
                return refuse(declined)
            request = request.model_copy(
                update={"entry_ids": entry_ids, "approval_gate_id": gate_id}
            )
            try:
                released = ctx.unseal_blocking(request)
            except EnvelopeRefused as again:
                return refuse(f"the Platform refused the unseal ({again.code}): {again.message}")
        judging.store_results(ws, released)
        # every entry the Platform released, the search's too; a commit holds no result
        posted = {e.entry_id for e in released.entries if e.kind != "commit"}
        sealed_count = sum(
            s.envelope_kind == programs.CONFIRMATORY and s.entry_id in posted
            for s in programs.slots(plan_of(ws))
        )
        ctx.emit(
            UNSEALED,
            {
                "sealed_results": sealed_count,
                "posted_results": len(posted),
                "lock_id": lock.id,
                "spec_hash": lock.spec_hash,
            },
            narrate(
                ctx,
                UNSEALED,
                f"results opened: {len(posted)} in all, {sealed_count} confirmatory",
                posted=len(posted),
                sealed=sealed_count,
                other=len(posted) - sealed_count,
            ),
            check=False,
        )
    elif ws.get("verdicts") is not None:
        return refuse("the results are unsealed already")
    # a run cut after the unseal and before the judging finishes the judging here
    judging.derive(ctx, ws)
    mains = {s.entry_id for s in programs.slots(plan_of(ws)) if s.kind == programs.MAIN}
    observe("computation", sorted(mapping(ws, "results")))
    return {
        "ok": True,
        "unsealed_at": mapping(ws, "unseal")["unsealed_at"],
        "verdicts": {
            v["hypothesis_id"]: v["verdict"]
            for v in ws.get("verdicts") or []
            if v["experiment_id"] in mains
        },
        "next": "read verdicts, flags, grades, replication and replicator; then interpret and "
        "record what you found",
    }


def unseal_tool(ws: Workspace) -> Tool[Any]:
    def run(ctx: RunContext, args: NoArgs) -> dict[str, Any]:
        if sealed(ws) and (reason := unseal_refusal(ws)):
            return refuse(reason)
        return _unseal(ctx, ws)

    return Tool(
        "request_unseal",
        "Open the results of the confirmatory analysis, once the lock and the confirmatory "
        "analysis are in order. The researcher is asked first and only their approval opens "
        "them. Code then judges each hypothesis, flags and grades it, runs the external "
        "validation and reruns every program to check its hash.",
        NoArgs,
        run,
        mutates=True,
    )
