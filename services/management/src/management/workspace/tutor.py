"""The researcher's tutor in a Workspace whose agent does the work (data, question).

- One conversation per researcher and Workspace, beside the Workspace's working sessions: a
  question asked here does not steer the agent at work, and the agent at work never reads it.
- The tutor reads and explains: it has only the tools its kind lets it have
  (``WorkspaceKind.tutor_tools``), none of which writes; it keeps no plan, opens no Run, asks the
  researcher nothing on a card and answers no card for them.
- Each question goes with what the researcher has on screen (``screen``); the platform adds the
  phase the study is in, what the agent at work is doing and the questions left open.
- Its turns are on the Study Record like any agent's, under its own session."""

from __future__ import annotations

import json
from typing import Any
from uuid import UUID

from logos_agent import Mode, Result, Role, ToolSpec, tool
from logos_agent.events import APPROVAL_DECIDED, APPROVAL_REQUESTED
from sqlalchemy import select

from management.core.errors import APIError
from management.workspace import final_review, kinds
from management.workspace import phases as phase_service
from management.workspace.ask import open_questions
from management.workspace.models import AgentSession, StudyRecord, Workspace
from management.workspace.record import Actor, study_reads, study_writes
from management.workspace.screen import READ_AS_CONTEXT, Screen, block, researcher_lines, short

INSTRUCTIONS = (
    "You are the researcher's tutor in this Workspace. Another agent does the Workspace's work; "
    "you help the researcher understand it well enough to decide for themselves. Answer the "
    "question first, in its first sentence; then, only when it helps, explain. Choose how to "
    "help from the question and the state of the work: say where it fits in the phases and what "
    "it decides, show it on their own data or record, explain the idea at their level and ask "
    "them to predict before you show, look things up for them, or challenge a conclusion and "
    "name its limits. Rest every fact on the record or the data you read with your tools and "
    "cite it by its id; say so when you are not sure. You change nothing: you write no finding, "
    "decision or step, put no question to the researcher on a card and answer none for them. "
    "When they ask you to choose, say which option you lean to and why, and leave the choice to "
    "them. When they want the work done, tell them in one line what to ask the agent at work. "
    "Before you read the outcome, tell them that looking at it is logged and makes later "
    "findings exploratory."
)

#: How much the tutor explains, by the mode the researcher works in; it runs in ``together``.
DEPTH = {
    Mode.GUIDED: (
        "The researcher works in guided mode: explain step by step, and ask them to predict "
        "before you show a result."
    ),
    Mode.TOGETHER: "The researcher works in together mode: answer, then explain briefly.",
    Mode.AUTO: "The researcher works in auto mode: answer in a few lines, without teaching.",
}


def offered(kind: str) -> bool:
    return bool(kinds.kind_of(kind).tutor_tools)


async def _working_mode(db, workspace_id: UUID, user_id: UUID) -> Mode:
    """The mode of the researcher's latest working session, the depth they asked for."""
    mode = await db.scalar(
        select(AgentSession.mode)
        .where(
            AgentSession.workspace_id == workspace_id,
            AgentSession.created_by == user_id,
            AgentSession.design_id.is_(None),
            AgentSession.role != Role.TUTOR.value,
            AgentSession.role != Role.CRITIC.value,
        )
        .order_by(AgentSession.created_at.desc())
        .limit(1)
    )
    return Mode(mode) if mode else Mode.TOGETHER


async def session_for(app_state, workspace: Workspace, user_id: UUID) -> AgentSession:
    """The researcher's tutor in this Workspace. Refused while it is answering."""
    async with study_writes(app_state, workspace.id) as db:
        await db.get(Workspace, workspace.id, with_for_update=True)
        row = await db.scalar(
            select(AgentSession)
            .where(
                AgentSession.workspace_id == workspace.id,
                AgentSession.created_by == user_id,
                AgentSession.role == Role.TUTOR.value,
            )
            .order_by(AgentSession.created_at.desc())
            .limit(1)
        )
        if row is None:
            row = AgentSession(
                workspace_id=workspace.id,
                mode=Mode.TOGETHER.value,
                role=Role.TUTOR.value,
                status="idle",
                created_by=user_id,
            )
            db.add(row)
            await db.flush()
        elif row.status != "idle":
            raise APIError(409, "SESSION_BUSY", "The tutor is still answering.")
        return row


async def screen_text(app_state, workspace: Workspace, user_id: UUID, screen: Screen | None) -> str:
    """The ``<screen>`` block: what the researcher sees, then what the platform knows now."""
    lines = researcher_lines(screen)
    if kinds.kind_of(workspace.kind).phases is not None:
        actor = Actor("user", user_id)
        state = await phase_service.progress(app_state, workspace, actor)
        lines.append(f"The study is in the phase {state['current']}.")
    async with study_reads(app_state, workspace.id) as db:
        working = (
            await db.scalars(
                select(AgentSession).where(
                    AgentSession.workspace_id == workspace.id,
                    AgentSession.design_id.is_(None),
                    AgentSession.role.not_in((Role.TUTOR.value, Role.CRITIC.value)),
                    AgentSession.status != "idle",
                )
            )
        ).all()
        waiting = await _waiting_calls(db, workspace.id, working)
        mode = await _working_mode(db, workspace.id, user_id)
        review = await final_review.review_report(db, workspace)
    if any(w.status == "running" for w in working):
        lines.append("The agent at work is running a turn now: the record may change as you read.")
    for call in waiting:
        lines.append(
            "The agent at work waits for the researcher on: "
            + short(f"{call.get('title') or call.get('tool')} ({call.get('why') or ''}) ", 200)
            + short(json.dumps(call.get("arguments") or {}, ensure_ascii=False), 1500)
        )
    if review is not None and review.get("findings"):
        lines.append(
            f"The independent review ({review['state']}) has {len(review['findings'])} "
            "findings: read them with read_review."
        )
    left = await open_questions(app_state, workspace.id)
    if left:
        lines.append(
            "Questions the researcher left for later: "
            + "; ".join(short(q.get("question") or "", 160) for q in left[:5])
        )
    lines.append(DEPTH[mode])
    lines.append(READ_AS_CONTEXT + " Read the record with your tools for anything more.")
    return block(lines)


async def _waiting_calls(db, workspace_id: UUID, working) -> list[dict[str, Any]]:
    """The calls the agent at work still waits on the researcher for (its question cards, the
    changes it asks to approve): asked and not decided yet, in the latest turn that waits. A turn
    keeps its id across its resumes, so the calls decided before are left out; an older session
    left waiting is not what the researcher is deciding now."""
    turns = [w.turn_id for w in working if w.status == "waiting_approval" and w.turn_id]
    if not turns:
        return []
    rows = (
        await db.scalars(
            select(StudyRecord)
            .where(
                StudyRecord.workspace_id == workspace_id,
                StudyRecord.kind.in_((APPROVAL_REQUESTED, APPROVAL_DECIDED)),
                StudyRecord.payload["turn_id"].as_string().in_(turns),
            )
            .order_by(StudyRecord.seq.asc())
        )
    ).all()
    decided = {r.payload.get("call_id") for r in rows if r.kind == APPROVAL_DECIDED}
    open_calls = [
        r.payload
        for r in rows
        if r.kind == APPROVAL_REQUESTED and r.payload.get("call_id") not in decided
    ]
    latest = open_calls[-1].get("turn_id") if open_calls else None
    return [call for call in open_calls if call.get("turn_id") == latest]


def review_tool(context) -> ToolSpec:
    """The independent review, read without waiting for one that runs."""

    @tool(
        reads_outcome=False, changes_data=False, decision=False, title="Read the independent review"
    )
    async def read_review() -> Result:
        """The latest independent review of this Workspace: its state and each finding (for a
        question Workspace, with the answer given to it); null before any review. It does not
        wait for a review that is running."""
        async with study_reads(context.app_state, context.workspace_id) as db:
            workspace = await db.get(Workspace, context.workspace_id)
            return Result(await final_review.review_report(db, workspace))

    return read_review


async def start(app_state, workspace: Workspace, session: AgentSession, user_id: UUID, text: str):
    """Start a turn of the tutor on ``text`` in the background, within the project's budget. It
    opens no Run: a question is not research work."""
    from management.workspace.turns import (
        ensure_turn_allowed,
        make_runtime,
        set_running,
        turns_of,
    )

    async with study_reads(app_state, workspace.id) as db:
        await ensure_turn_allowed(app_state, db, workspace.project_id)
    session = await set_running(app_state, workspace.id, session.id, waiting=False)
    try:
        runtime = await make_runtime(app_state, workspace, session, user_id)
    except BaseException:
        async with study_writes(app_state, workspace.id) as writes:
            row = await writes.get(AgentSession, session.id)
            row.status = "idle"
        raise
    turns_of(app_state).start(
        app_state, session.id, runtime, workspace.id, text=text, turn_id=session.turn_id, own=True
    )
    return str(session.turn_id)


def tools_of(kind: str, tools: list[Any]) -> list[Any]:
    """The tools a tutor of ``kind`` may use, of those given; any other is withheld."""
    allowed = kinds.kind_of(kind).tutor_tools
    return [t for t in tools if t.name in allowed]
