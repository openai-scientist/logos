"""The independent critique of a question Workspace (phase 7): one run of the critic's own model,
which reads only what is on the record (the questions, the hypotheses, the source cards, the gaps
and what the data stage settled), never the assistant's conversation, and notes its objections,
each on a question or hypothesis by id.

It changes nothing: the researcher decides on each objection. With no critic model, or the
assistant's own, the critique is recorded as ``not_independent`` and the phase may end without it
(a limitation). A question or hypothesis changed afterwards makes it stale (``phases``)."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from logos_agent import CellDisclosure, Mode, Refused, Result, Role, Runtime, ToolSpec, tool
from logos_question import data_view, phases, proposals, review
from logos_question.objects import CriticCheck, Critique, Gap, Objection, SourceCard

from management.core.errors import APIError
from management.workspace.data.store import Actor
from management.workspace.models import Workspace
from management.workspace.question import store
from management.workspace.record import study_reads, study_writes
from management.workspace.turns import (
    StudyRecordPort,
    StudySeal,
    WorkspaceContext,
    check_api,
    critic_for,
    model_for,
    settings_for,
)

INSTRUCTIONS = (
    "You are an independent reviewer of a study's research questions, on another model than the "
    "assistant who proposed them. Read the record with question_critic_read. Then score each "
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


def _name(model: Any) -> str:
    return str(getattr(model, "model", None) or type(model).__name__)


def _snapshot(record) -> dict[str, Any]:
    data = data_view.read(record)
    return {
        "data": {
            "version": data.version,
            "columns": sorted(data.columns),
            "roles": data.roles,
            "domain": data.domain,
            "domain_known": data.domain_known,
            "looks": len(data.looks),
        },
        "questions": [q.model_dump(mode="json") for q in proposals.questions(record)],
        "hypotheses": [h.model_dump(mode="json") for h in proposals.hypotheses(record)],
        "sources": [c.model_dump(mode="json") for c in record.items(SourceCard)],
        "gaps": [g.model_dump(mode="json") for g in record.items(Gap)],
        "appraisals": [a.model_dump(mode="json") for a in review.appraisals(record).values()],
    }


async def critique(app_state, workspace: Workspace, user_id: UUID) -> dict[str, Any]:
    """Run the critique of ``workspace`` now and record it; returns the critique."""
    await check_api(app_state, Role.CRITIC)
    critic = critic_for(app_state)
    reason = "missing" if critic is None else ""
    if critic is not None:
        try:
            assistant = model_for(app_state, Role.ASSISTANT)
        except APIError:
            assistant = None
        if assistant is not None and _name(assistant) == _name(critic):
            reason = "same_model"
    name = None if critic is None else _name(critic)
    actor = Actor("agent", user_id, f"{Role.CRITIC}:{name or 'none'}")
    async with study_reads(app_state, workspace.id) as db:
        record = await store.load(db, workspace)
    on = phases.subjects(record)
    if not on:
        raise APIError(409, "NOTHING_TO_CRITIQUE", "Propose a question before the critique")
    objections: list[Objection] = []
    text = ""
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
        runtime = Runtime(
            model=critic,
            tools=_tools(snapshot, on, objections),
            instructions=INSTRUCTIONS,
            record=StudyRecordPort(context),
            seal=StudySeal(context),
            disclosure=CellDisclosure(),
            mode=Mode.TOGETHER,
            role=Role.CRITIC,
            name="critic",
            model_settings=settings_for(app_state, Role.CRITIC),
        )
        outcome = await runtime.run("Review the questions and hypotheses of this study.")
        text = outcome.output or ""
    made = Critique(
        state="not_independent" if reason else "done",
        model=name,
        reason=reason,
        on=on,
        objections=objections,
        text=text,
    )
    async with study_writes(app_state, workspace.id) as db:
        record = await store.load(db, workspace)
        record.append(made)
        await store.flush(db, workspace, record, actor)
    return made.model_dump(mode="json")


def _tools(snapshot: dict[str, Any], on: list[str], objections: list[Objection]) -> list[ToolSpec]:
    @tool(reads_outcome=False, changes_data=False, decision=False, title="Đọc để phản biện")
    async def question_critic_read() -> Result:
        """The study's questions, hypotheses, source cards, gaps and what the data settled."""
        words = [*snapshot["data"]["columns"], *on]
        for group in ("questions", "hypotheses", "sources", "gaps"):
            for item in snapshot[group]:
                words += [str(v) for v in item.values() if isinstance(v, str)]
        return Result(snapshot, words=words)

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Ghi phản biện")
    async def question_critic_object(subject: str, text: str, check: str = "other") -> Result:
        """Note one objection on a question or hypothesis, by its id, with the point of the
        checklist it fails (``check``: support, chain, refutable, confounder, claim, measure,
        feasible or other)."""
        if subject not in on:
            raise Refused(f"no question or hypothesis {subject}; object on one of {on}")
        if not text.strip():
            raise Refused("say what the objection is")
        if check not in CHECKS:
            raise Refused(f"check is one of {sorted(CHECKS)}")
        objections.append(Objection(subject=subject, check=check, text=text.strip()))
        return Result({"noted": len(objections)}, words=[subject, text])

    return [question_critic_read, question_critic_object]
