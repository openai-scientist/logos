"""The independent critique of a question Workspace (its critique phase): one run of the critic's
own model, which reads only what is on the record (the questions, the hypotheses, the source cards,
the gaps and what the data stage settled), never the assistant's conversation, and notes its
objections, each on a question or hypothesis by id.

It changes nothing: the researcher decides on each objection. With no critic model, or the
assistant's own, the critique is recorded as ``not_independent`` and the phase may end without it
(a limitation). A question or hypothesis changed afterwards makes it stale (``phases``)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any
from uuid import UUID

from logos_agent import CellDisclosure, Mode, Refused, Result, Role, Runtime, ToolSpec, tool
from logos_agent.events import TOOL_FINISHED
from logos_question import data_view, framing, phases, proposals, review
from logos_question.objects import CriticCheck, Critique, Gap, Objection, SearchRun, SourceCard

from management.core.errors import APIError
from management.workspace.context import context_toolkit
from management.workspace.models import Workspace
from management.workspace.question import store
from management.workspace.question.agent import shown
from management.workspace.record import Actor, study_reads, study_writes
from management.workspace.turns import (
    StudyRecordPort,
    WorkspaceContext,
    check_api,
    independent_critic,
    settings_for,
)

INSTRUCTIONS = (
    "You are an independent reviewer of a study's research questions, on another model than the "
    "assistant who proposed them. Read the record with question_critic_read and use the context "
    "tools to read relevant source passages and missing context when needed. Then score each "
    "question and hypothesis against this checklist, one point at a time, and do not agree by "
    "default: support (do the quotes of the cited studies say what the claim or the gap says, "
    "or something near it?), chain (does the mechanism follow from the theory, and the "
    "prediction from the mechanism?), refutable (could a result show it wrong?), confounder (a "
    "confounder or rival explanation not named), claim (above what the design allows), measure "
    "(a column that does not measure the concept), feasible (the data cannot answer it). Note "
    "each failed point with question_critic_object, on the id it concerns, with the point as "
    "``check``, in plain words. Do not rewrite anything: the researcher decides."
)


CHECKS = frozenset(CriticCheck.__args__)  # type: ignore[attr-defined]


class _ReviewRecord(StudyRecordPort):
    read_snapshot = False

    async def append(self, event: Mapping[str, Any]) -> None:
        await super().append(event)
        if (
            event.get("type") == TOOL_FINISHED
            and event.get("tool") == "question_critic_read"
            and event.get("status") == "ran"
        ):
            self.read_snapshot = True


def _snapshot(record) -> dict[str, Any]:
    data = data_view.read(record, None, record.facts)
    questions = proposals.questions(record)
    protocol = review.protocol(record)
    purpose = framing.purpose(record)
    return {
        "data": {
            "version": data.version,
            "columns": sorted(data.columns),
            "roles": data.roles,
            "domain": data.domain,
            "domain_known": data.domain_known,
            "looks": len(data.looks),
            "constraints": list(data.constraints),
        },
        "questions": [q.model_dump(mode="json") for q in questions],
        "stop": stopped.model_dump(mode="json") if (stopped := phases.stopped_of(record)) else None,
        "hypotheses": [h.model_dump(mode="json") for h in proposals.hypotheses(record)],
        "sources": [c.model_dump(mode="json") for c in record.items(SourceCard)],
        "gaps": [g.model_dump(mode="json") for g in record.items(Gap)],
        "appraisals": [a.model_dump(mode="json") for a in review.appraisals(record).values()],
        "purpose": purpose.model_dump(mode="json") if purpose else None,
        "protocol": protocol.model_dump(mode="json") if protocol else None,
        "searches": [r.model_dump(mode="json") for r in record.items(SearchRun)],
        "sketches": [
            s.model_dump(mode="json")
            for q in questions
            if (s := framing.sketch(record, q.id)) is not None
        ],
    }


async def critique(app_state, workspace: Workspace, user_id: UUID) -> dict[str, Any]:
    from management.workspace import final_review

    return await final_review.review(
        app_state, workspace.id, user_id, lambda: _critique(app_state, workspace, user_id)
    )


async def _critique(app_state, workspace: Workspace, user_id: UUID) -> dict[str, Any]:
    """Run the critique of ``workspace`` now and record it; returns the critique."""
    await check_api(app_state, Role.CRITIC)
    critic, name, why = independent_critic(app_state)
    reason = why or ""
    actor = Actor("agent", user_id, f"{Role.CRITIC}:{name or 'none'}")
    async with study_reads(app_state, workspace.id) as db:
        record = await store.load(db, workspace)
    on = phases.subjects(record, include_stop=True)
    basis = phases.review_basis(record, include_stop=True)
    if not on:
        raise APIError(409, "NOTHING_TO_CRITIQUE", "Propose a question before the critique")
    objections: list[Objection] = []
    text = ""
    state = "not_independent" if reason else "done"
    if not reason:
        snapshot = _snapshot(record)
        context = WorkspaceContext(
            app_state=app_state,
            workspace_id=workspace.id,
            study_id=workspace.project_id,
            kind=workspace.kind,
            user_id=user_id,
            role=str(Role.CRITIC),
            model=name or "none",
        )
        review_record = _ReviewRecord(context)
        runtime = Runtime(
            model=critic,
            tools=[*_tools(snapshot, on, objections), *context_toolkit(context)],
            instructions=INSTRUCTIONS,
            record=review_record,
            disclosure=CellDisclosure(),
            mode=Mode.TOGETHER,
            role=Role.CRITIC,
            name="critic",
            model_settings=settings_for(app_state, Role.CRITIC),
        )
        outcome = await runtime.run("Review the questions and hypotheses of this study.")
        text = outcome.output or ""
        if outcome.status != "done":
            state = "failed"
            reason = f"The independent review ended with {outcome.status}. Run it again."
        elif not review_record.read_snapshot:
            state = "failed"
            reason = "The critic did not read the snapshot. Run the independent review again."
    made = Critique(
        state=state,
        model=name,
        reason=reason,
        on=on,
        objections=objections,
        text=text,
        basis_sha256=basis,
    )
    async with study_writes(app_state, workspace.id) as db:
        record = await store.load(db, workspace)
        record.append(made)
        await store.flush(db, workspace, record, actor)
    return made.model_dump(mode="json")


def _tools(snapshot: dict[str, Any], on: list[str], objections: list[Objection]) -> list[ToolSpec]:
    @tool(
        reads_outcome=False, changes_data=False, decision=False, title="Read the record to critique"
    )
    async def question_critic_read() -> Result:
        """The study's questions, hypotheses, source cards, gaps and what the data settled."""
        return shown(snapshot, words=on)

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Record an objection")
    async def question_critic_object(
        subject: str,
        text: str,
        check: str = "other",
        severity: str = "high",
        blocking: bool = True,
        clear_when: str = "",
    ) -> Result:
        """Note one objection on a question or hypothesis, by its id, with the point of the
        checklist it fails (``check``: support, chain, refutable, confounder, claim, measure,
        feasible or other). Rate impact high, medium, or low. Mark blocking only if this prevents
        the stated research purpose, and say how the assistant can recheck it in clear_when."""
        if subject not in on:
            raise Refused(f"no question or hypothesis {subject}; object on one of {on}")
        if not text.strip():
            raise Refused("say what the objection is")
        if check not in CHECKS:
            raise Refused(f"check is one of {sorted(CHECKS)}")
        if severity not in {"high", "medium", "low"}:
            raise Refused("severity is high, medium, or low")
        objections.append(
            Objection(
                subject=subject,
                check=check,
                text=text.strip(),
                severity=severity,
                blocking=blocking,
                clear_when=clear_when.strip(),
            )
        )
        return Result({"noted": len(objections)}, words=[subject, text])

    return [question_critic_read, question_critic_object]
