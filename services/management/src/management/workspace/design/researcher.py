"""Collect the human decisions that Experimental Design cannot make."""

from __future__ import annotations

import json
import math
import re
from uuid import UUID

from logos_agent import Option, Refused, Result, ToolSpec, tool
from logos_agent.questions import Context
from sqlalchemy import select

from management.workspace import ask, objects, phases
from management.workspace.design import decision, service
from management.workspace.design.agent import DECIDED
from management.workspace.models import StudyRecord, Workspace
from management.workspace.record import Actor, append_record, study_reads, study_writes

STOP = "design.researcher_answered"
REQUEST = "design.request"
LIMIT = "design.request_limited"
STOPS = frozenset({"sesoi", "level", "lock"})


def _margin(text):
    """Read a value and a source from the researcher's answer."""
    try:
        given = json.loads(text)
    except ValueError:
        given = None
    if isinstance(given, dict):
        value, source = given.get("sesoi"), str(given.get("source") or "").strip()
    else:
        found = re.fullmatch(r"\s*(\d+(?:[.,]\d+)?)\s*[-:—]\s*(.+)", text)
        value, source = (
            (float(found[1].replace(",", ".")), found[2].strip()) if found else (None, "")
        )
    if (
        not isinstance(value, (float, int))
        or isinstance(value, bool)
        or not math.isfinite(value)
        or value <= 0
        or not source
    ):
        return None
    return {
        "sesoi": value,
        "sesoi_basis": "practical",
        "sesoi_source": source,
        "sesoi_unknown": False,
    }


async def pending_requests(db, workspace_id):
    """List Design's outgoing requests without a response or an accepted limitation."""
    rows = await db.scalars(
        select(StudyRecord)
        .where(
            StudyRecord.workspace_id == workspace_id,
            StudyRecord.kind.in_((REQUEST, LIMIT, "request.decided")),
        )
        .order_by(StudyRecord.seq)
    )
    pending = {}
    for event in rows:
        if event.kind == REQUEST:
            pending[event.payload["request_id"]] = event.payload["what"]
        elif event.kind == LIMIT:
            pending.pop(event.payload["request_id"], None)
        else:
            for ref in event.refs:
                pending.pop(ref["id"], None)
    return pending


def toolkit(context, load, may_change, phase_for) -> list[ToolSpec]:
    """Ask for a level, a SESOI or a lock and record approved requests upstream."""
    hooks = ask.AskPlan(sources=("design_read", "read_input"))
    label = f"{context.role}:{context.model}"

    async def _stop(db, subject, stop):
        return await db.scalar(
            select(StudyRecord.payload)
            .where(
                StudyRecord.workspace_id == context.workspace_id,
                StudyRecord.object_id == subject,
                StudyRecord.kind == STOP,
                StudyRecord.payload["stop"].as_string() == stop,
            )
            .order_by(StudyRecord.seq.desc())
            .limit(1)
        )

    async def _refusal(arguments):
        stop, subject = arguments.get("stop"), arguments.get("subject")
        if stop not in STOPS:
            return f"stop is one of {', '.join(sorted(STOPS))}."
        if arguments.get("kind") != "value":
            return "A Design stop requires the researcher's choice (kind=value)."
        async with study_reads(context.app_state, context.workspace_id) as db:
            try:
                workspace, design = await load(db, subject)
                await may_change(db, workspace, design)
                await phase_for(db, "lock" if stop == "lock" else "decision")
            except Refused as error:
                return str(error)
            current = await _stop(db, subject, stop)
            if current:
                return f"The researcher already answered {stop}: {current['answer']}."
        if stop == "lock":
            actor = Actor("agent", context.user_id, label)
            progress = await phases.progress(context.app_state, workspace, actor)
            final = next(row for row in progress["phases"] if row["key"] == "lock")
            required = {"critiqued", "answered", "no_blocker", "package"}
            if any(c["key"] in required and not c["met"] for c in final["exit"]):
                return "Complete protocol critique and the reviewed Design package before lock."
        return None

    @tool(
        reads_outcome=False, changes_data=False, decision=False, title="Ask the researcher",
        asks=ask.asks_for(context.app_state, context.workspace_id, hooks), refuses=_refusal,
    )  # fmt: skip
    async def ask_researcher(
        stop: str,
        subject: str,
        question: str,
        kind: str,
        context: Context,
        options: list[Option],
        explanation: str,
        detail: str | None = None,
    ) -> Result:
        """Ask at sesoi, level, or lock. The subject is a design ID. Use kind=value.

        For level use the options exploration and confirmation. For sesoi ask for a positive
        amount and source in Other (for example '0.02: minimum gain that changes a decision'),
        or offer delegate and unknown. A lock answer sends the researcher to their approval route.
        """
        asked = ask.Asked(question, kind, context, options, explanation, detail=detail)
        given = await ask.ask(workspace_context, hooks, asked)
        if given.response not in ("choose", "answer"):
            return Result(given.data, words=given.words)
        answer = given.text.strip()
        values = {}
        if stop == "level":
            if answer.lower() not in ("exploration", "confirmation"):
                raise Refused("Choose exploration or confirmation.")
            values = {"level": answer.lower()}
        elif stop == "sesoi":
            if answer.lower() == "unknown":
                values = {
                    "sesoi": None,
                    "sesoi_unknown": True,
                    "sesoi_basis": None,
                    "sesoi_source": None,
                }
            elif answer.lower() != "delegate":
                values = _margin(answer)
                if values is None:
                    raise Refused("A SESOI answer needs a positive value and its source.")
        async with study_writes(workspace_context.app_state, workspace_context.workspace_id) as db:
            workspace, design = await load(db, subject, for_update=True)
            await may_change(db, workspace, design)
            await phase_for(db, "lock" if stop == "lock" else "decision")
            if await _stop(db, subject, stop):
                raise Refused(f"The researcher already answered {stop}.")
            await append_record(
                db, workspace.id, kind=STOP,
                payload={"stop": stop, "answer": answer, "summary": f"Researcher answered {stop}."},
                actor_kind="user", actor_user_id=workspace_context.user_id, object_id=subject,
                object_kind=service.KIND,
            )  # fmt: skip
            if values:
                proposed = decision.changed(design, values)
                await append_record(
                    db, workspace.id, kind=DECIDED,
                    payload={"decisions": proposed.decisions.model_dump(mode="json"),
                             "accepted": design.accepted, "field": stop,
                             "summary": f"Researcher's decision at {stop}."},
                    actor_kind="user", actor_user_id=workspace_context.user_id, object_id=subject,
                    object_kind=service.KIND,
                )  # fmt: skip
        if stop == "lock":
            given.data["next"] = "The researcher submits and locks in the Design screen."
        elif answer.lower() == "delegate":
            given.data["next"] = "Suggest the delegated margin with design_propose_sesoi."
        return Result(given.data, words=given.words)

    workspace_context = context

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=True,
        title="Approve delegated SESOI",
    )
    async def design_propose_sesoi(design_id: str, value: float, why_text: str) -> Result:
        """Propose a sourced SESOI after the researcher has explicitly delegated this choice."""
        values = _margin(json.dumps({"sesoi": value, "source": why_text}))
        if values is None:
            raise Refused("Give a positive margin and the reason for it.")
        async with study_writes(context.app_state, context.workspace_id) as db:
            ws, design = await load(db, design_id, for_update=True)
            await may_change(db, ws, design)
            await phase_for(db, "decision")
            answer = await _stop(db, design_id, "sesoi")
            if not answer or answer["answer"].lower() != "delegate":
                raise Refused("The researcher has not delegated the SESOI.")
            if design.decisions and design.decisions.sesoi is not None:
                raise Refused("The design already has a SESOI. The researcher may change it.")
            proposal = decision.changed(design, values)
            await append_record(
                db, ws.id, kind=DECIDED,
                payload={"decisions": proposal.decisions.model_dump(mode="json"),
                         "accepted": design.accepted, "field": "sesoi", "summary": why_text[:400],
                         "delegated": True, "set_by": "agent", "approved_by": str(context.user_id)},
                actor_kind="agent", actor_user_id=context.user_id, actor_label=label,
                object_id=design_id, object_kind=service.KIND,
            )  # fmt: skip
        return Result({"approved": "sesoi"}, words=["approved", "sesoi"])

    @tool(reads_outcome=False, changes_data=False, decision=True, title="Request {to} follow-up")
    async def design_request(to: str, what: str, why_text: str, refs: list[str]) -> Result:
        """Ask the pinned Question or Data Workspace for evidence the design needs."""
        if to not in ("question", "data") or not (what.strip() and why_text.strip()):
            raise Refused("Give a request and its reason for question or data.")
        async with study_writes(context.app_state, context.workspace_id) as db:
            workspace = await db.get(Workspace, context.workspace_id)
            designs = await service.designs_of(db, workspace.id)
            targets = set()
            for d in designs:
                if to == "data":
                    targets.add(UUID(d.data_workspace_id))
                elif d.handoff:
                    qref = d.handoff["question"]
                    pinned = await objects.creation(
                        db, workspace.project_id, qref["id"], qref["version"]
                    )
                    if pinned is not None:
                        targets.add(pinned.workspace_id)
            if len(targets) != 1:
                raise Refused("The design family needs one pinned source for this request.")
            target = await db.get(Workspace, targets.pop())
            if target is None or target.project_id != workspace.project_id or target.kind != to:
                raise Refused("The pinned source is unavailable.")
            made = await objects.create_request(
                db, workspace, target, kind="xin_du_lieu" if to == "data" else "doi_pham_vi",
                message=what.strip()[:600], based_on=[], actor_user_id=context.user_id,
                extra={"why": why_text.strip()[:2000], "evidence": list(dict.fromkeys(refs))},
            )  # fmt: skip
            await append_record(
                db, workspace.id, kind=REQUEST,
                payload={"request_id": made.object_id, "to": to, "what": what[:600],
                         "summary": f"Design requested {to} follow-up."},
                actor_kind="agent", actor_user_id=context.user_id, actor_label=label,
            )  # fmt: skip
        return Result({"requested": made.object_id}, words=[made.object_id, "requested"])

    @tool(reads_outcome=False, changes_data=False, decision=True, title="Record request limitation")
    async def design_limit_request(request_id: str, why_text: str) -> Result:
        """Carry an unanswered request forward with a limitation approved by the researcher."""
        if len(why_text.strip()) < 20:
            raise Refused("Explain what evidence is missing and what it limits.")
        async with study_writes(context.app_state, context.workspace_id) as db:
            if request_id not in await pending_requests(db, context.workspace_id):
                raise Refused("No pending Design request with that ID.")
            await append_record(
                db, context.workspace_id, kind=LIMIT,
                payload={"request_id": request_id, "summary": why_text.strip()[:2000]},
                actor_kind="agent", actor_user_id=context.user_id, actor_label=label,
            )  # fmt: skip
        return Result({"limited": request_id}, words=["limited", request_id])

    return [ask_researcher, design_propose_sesoi, design_request, design_limit_request]
