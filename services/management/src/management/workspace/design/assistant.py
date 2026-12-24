"""The design's assistant as a researcher meets it.

- One conversation per researcher and design. The session's memory survives a reload.
- Each question goes with what the researcher has in front of them: the stage and the part of the
  page they look at, what they asked about from the page, what they changed and did not save, and
  what waits for them. The platform adds what it knows of the design (its status, what still
  blocks it, the dry run). "This" and "here" in a question then mean something to the agent.
- A dry run the researcher started that fails is handed to the agent at once: it reads the
  failure, rewrites the run function (it asks nobody: the plan stays), runs the
  dry run again and waits for it, within the standard's budget of fixes. When the
  cause is in the plan, not in the code, it says what to change and stops.

The question the researcher typed is the first line of the turn's text, so the conversation reads
back from the Study Record as they wrote it; the screen follows after ``screen.SCREEN``."""

from __future__ import annotations

import logging
from typing import Any
from uuid import UUID

from logos_agent import PhaseNow, Role
from logos_design.standard import load, standard_of
from sqlalchemy import select

from management.core.errors import APIError
from management.workspace import settled
from management.workspace.configuration import agent_model
from management.workspace.models import AgentSession, Workspace
from management.workspace.record import study_reads, study_writes
from management.workspace.run_scope import selected_run_id
from management.workspace.screen import (  # noqa: F401 - the design's routes take them from here
    READ_AS_CONTEXT,
    Ask,
    Screen,
    block,
    researcher_lines,
    short,
)
from management.workspace.session_scope import current_sessions

logger = logging.getLogger(__name__)

#: The first words of a turn the platform asked for after a failed dry run.
FAILED_DRY_RUN_PREFIX = "[dry run failed]"


def prefix(design) -> str:
    """The first words of every question about a design: its title and the id its tools take."""
    return f'About the design "{design.title}" (id {design.object_id}): '


def screen_block(view: dict[str, Any], screen: Screen | None) -> str:
    """The screen as the agent reads it: what the researcher sees, then what the platform knows of
    the design now. Context, not a request: the agent answers the question, not this."""
    lines = researcher_lines(screen, step_of="the design")
    protocol = view.get("protocol") or {}
    hypothesis = (view.get("question") or {}).get("hypothesis") or {}
    facts = [f"status {view.get('status')}"]
    if protocol.get("level"):
        facts.append(f"level {protocol['level']}")
    if hypothesis.get("id"):
        facts.append(f"hypothesis {hypothesis['id']}")
    family = view.get("family")
    if family:
        others = [
            m["hypothesis"] for m in family["members"] if m["hypothesis"] != hypothesis.get("id")
        ]
        if others:
            facts.append("handed on with " + ", ".join(others))
    lines.append("The design now: " + ", ".join(facts) + ".")
    dry = view.get("dry_run") or {}
    last = (protocol.get("dry_run") or {}).get("status")
    if dry.get("running"):
        lines.append("A dry run is running.")
    elif last:
        lines.append(
            f"Dry run of this version: {last} ({dry.get('attempts', 0)} of "
            f"{dry.get('budget', 0)} tries used)."
        )
    blockers = view.get("submit_blockers") or []
    if blockers:
        lines.append(
            "What still stops the submission: "
            + "; ".join(short(b["message"], 140) for b in blockers[:5])
            + (f"; and {len(blockers) - 5} more" if len(blockers) > 5 else "")
        )
    lines.append(READ_AS_CONTEXT + " Read the design with its tools for anything more.")
    return block(lines)


def focus_step(view: dict[str, Any], screen: Screen | None) -> str:
    """Choose a valid step from the saved view, taking the screen's current step when known."""
    steps = view["steps"]
    requested = (screen.step or "") if screen is not None else ""
    if requested.isdecimal() and 1 <= int(requested) <= len(steps):
        requested = steps[int(requested) - 1]["step"]
    if requested in {item["step"] for item in steps}:
        return requested
    return next(
        (item["step"] for item in steps if item["state"] in ("open", "running")),
        steps[-1]["step"],
    )


def phase_reader(context, step: str):
    """The design's focal step, supplied to the shared agent and its phase-aware Skills."""
    teaching = load().step(step)
    text = (
        f"Active design: {context.design_id}. Focus: {step} — {teaching['title']}. "
        f"Expected output: {teaching.get('output', teaching['know'])}. "
        "Read saved decisions with design_read. "
        "You may consult other steps of this design as needed."
    )

    async def phase() -> PhaseNow:
        async with study_reads(context.app_state, context.workspace_id) as db:
            before = await settled.note(db, await db.get(Workspace, context.workspace_id))
        return PhaseNow(key=step, text=f"{text}\n\n{before}" if before else text)

    return phase


async def _design_session(db, workspace: Workspace, user_id: UUID, design_id: str) -> AgentSession:
    query = select(AgentSession).where(
        AgentSession.workspace_id == workspace.id,
        AgentSession.created_by == user_id,
        AgentSession.design_id == design_id,
        AgentSession.role == "assistant",
    )
    row = await db.scalar(
        (await current_sessions(db, workspace.id, query))
        .order_by(AgentSession.created_at.desc())
        .limit(1)
        .with_for_update()
    )
    if row is None:
        row = AgentSession(
            workspace_id=workspace.id,
            run_id=await selected_run_id(db, workspace.id),
            role="assistant",
            status="idle",
            created_by=user_id,
            design_id=design_id,
        )
        db.add(row)
        await db.flush()
    elif row.status == "waiting_approval":
        raise APIError(
            409,
            "APPROVAL_WAITING",
            "The assistant waits for your approval of a change: approve or reject it first.",
        )
    elif row.status == "running":
        raise APIError(409, "SESSION_BUSY", "The assistant is still answering.")
    return row


async def session_for(
    app_state, workspace: Workspace, user_id: UUID, design_id: str
) -> AgentSession:
    """Return a design session for callers that do not start a turn."""
    from management.workspace.turns import require_active_run

    async with study_writes(app_state, workspace.id) as db:
        held = await db.get(Workspace, workspace.id, with_for_update=True)
        await require_active_run(db, held)
        return await _design_session(db, held, user_id, design_id)


async def start(
    app_state,
    workspace: Workspace,
    session: AgentSession | None,
    user_id: UUID,
    text: str,
    *,
    step: str | None = None,
    base_seq: int | None = None,
    title: str = "Design assistant",
    said: str | None = None,
    design_id: str | None = None,
) -> str | tuple[str, UUID]:
    """Start a turn of the session on ``text`` in the background, as the workspace's own route
    does: within the project's budget, inside a Run. ``step`` and ``base_seq`` are a design
    session's: a session of no design goes on with the whole Workspace's record. ``said``: the
    researcher's own words in ``text`` (None: the platform wrote it)."""
    from management.workspace.turns import (
        ensure_turn_allowed,
        make_runtime,
        mark_running,
        require_active_run,
        set_running,
        turns_of,
    )

    async with study_reads(app_state, workspace.id) as db:
        await require_active_run(db, workspace)
        await ensure_turn_allowed(app_state, db, workspace.project_id)
    if design_id is not None:
        async with study_writes(app_state, workspace.id) as writes:
            held = await writes.get(Workspace, workspace.id, with_for_update=True)
            await require_active_run(writes, held)
            session = await _design_session(writes, held, user_id, design_id)
            mark_running(
                app_state, session, waiting=False, design_step=step, design_base_seq=base_seq
            )
    else:
        assert session is not None
        session = await set_running(
            app_state,
            workspace.id,
            session.id,
            waiting=False,
            design_step=step,
            design_base_seq=base_seq,
            run_actor=user_id,
            run_title=title,
        )
    try:
        await agent_model(app_state, workspace.id, Role(session.role))
        runtime = await make_runtime(app_state, workspace, session, user_id)
    except BaseException:
        async with study_writes(app_state, workspace.id) as writes:
            row = await writes.get(AgentSession, session.id)
            row.status = "idle"
        raise
    turns_of(app_state).start(
        app_state,
        session.id,
        runtime,
        workspace.id,
        text=text,
        turn_id=session.turn_id,
        own=session.design_id is not None,
        said=said,
    )
    turn_id = str(session.turn_id)
    return (turn_id, session.id) if design_id is not None else turn_id


def fix_text(design, dry: dict[str, Any], attempt: int, allowed: int) -> str:
    """What the assistant is asked after a failed dry run."""
    failing = [
        f"{c['id']}: {short(c.get('error') or 'failed', 300)}"
        + (f" (line {c['line']})" if c.get("line") else "")
        for c in dry.get("configs") or []
        if not c.get("ok")
    ]
    leaks = [
        f"{x['code']} {x['status']}: {short(x.get('detail') or x.get('text') or '', 200)}"
        for x in dry.get("leakage") or []
        if x.get("status") in ("fail", "warn")
    ][:5]
    problems = [short(p.get("message", ""), 200) for p in dry.get("problems") or []][:5]
    parts = [
        f"{FAILED_DRY_RUN_PREFIX} The dry run I started has ended {dry.get('status')} "
        f"(try {attempt} of {allowed}).",
    ]
    if failing:
        parts.append("Failing configurations: " + "; ".join(failing[:6]))
    if problems:
        parts.append("Problems: " + "; ".join(problems))
    if leaks:
        parts.append("Leakage checks: " + "; ".join(leaks))
    parts.append(
        "Find the cause. If it is in the run function, read it (design_read_run_function: it "
        "also gives the platform's own function built from the plan, which matches the plan; "
        "going back to it is often the fix), write the fix (design_write_run_function), start the "
        "dry run "
        "again (design_dry_run) and wait for it (design_dry_run_wait); repeat while tries are "
        "left. If the cause is in the plan, not the code (a configuration that cannot fit these "
        "data, leakage the plan itself causes), change nothing: tell me what to "
        "change and where. Keep it short."
    )
    return prefix(design) + " ".join(parts)


async def fix_dry_run(app_state, workspace_id: UUID, design_id: str, user_id: UUID) -> str | None:
    """Hand a failed dry run to the researcher's assistant; None when it cannot take it now (it is
    answering, or waits for an approval: the screen offers the same request by hand)."""
    from management.workspace.design import run, service

    async with study_reads(app_state, workspace_id) as db:
        workspace = await db.get(Workspace, workspace_id)
        design = await service.design_of(db, workspace_id, design_id)
    if workspace is None or design is None or design.status not in ("draft", "rejected"):
        return None
    made = service.filled(design)
    if made is None or made.protocol.dry_run is None:
        return None
    dry = made.protocol.dry_run.model_dump(mode="json")
    if dry["status"] == "passed":
        return None
    failed = len(run.failures(design, made.protocol))
    standard = standard_of(made.protocol)
    allowed = 1 + int(standard.budgets["dry_run_fixes"])
    if failed >= allowed:
        return None
    try:
        turn_id, _ = await start(
            app_state,
            workspace,
            None,
            user_id,
            fix_text(design, dry, failed, allowed),
            step="dry_run",
            base_seq=design.revision,
            design_id=design_id,
        )
        return turn_id
    except APIError as refused:
        logger.info("dry run fix not started: %s", refused.code)
        return None
