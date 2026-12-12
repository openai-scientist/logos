"""The design's assistant as a researcher meets it.

- One conversation per researcher and design. The session's memory survives a reload.
- Each question goes with what the researcher has in front of them: the stage and the part of the
  page they look at, what they asked about from the page, what they changed and did not save, and
  what waits for them. The platform adds what it knows of the design (its status, what still
  blocks it, the dry run). "This" and "here" in a question then mean something to the agent.
- A dry run the researcher started that fails is handed to the agent at once: it reads the
  failure, rewrites the run function (each change waits for the researcher's approval), runs the
  dry run again and waits for it, within the standard's budget of fixes (BR-ED-19). When the
  cause is in the plan, not in the code, it says what to change and stops.

The question the researcher typed is the first line of the turn's text, so the conversation reads
back from the Study Record as they wrote it; the screen follows after ``SCREEN``."""

from __future__ import annotations

import logging
from typing import Any
from uuid import UUID

from logos_agent import PhaseNow
from logos_design.explain import nine
from logos_design.standard import load
from pydantic import BaseModel, Field
from sqlalchemy import select

from management.core.errors import APIError
from management.workspace import runs
from management.workspace.models import AgentSession, Workspace
from management.workspace.record import study_reads, study_writes

logger = logging.getLogger(__name__)

#: Where the researcher's own words end in a turn's text.
SCREEN = "\n\n<screen>"
#: The first words of a turn the platform asked for after a failed dry run.
FIX = "[dry run failed]"


class Focus(BaseModel):
    """What the researcher asked about from the page (a figure, a part of the plan, a critique
    item, an agent's proposal)."""

    kind: str = Field(min_length=1, max_length=40)
    label: str = Field(min_length=1, max_length=200)
    text: str = Field(default="", max_length=2000)


class Unsaved(BaseModel):
    field: str = Field(min_length=1, max_length=80)
    saved: str = Field(default="", max_length=300)
    draft: str = Field(default="", max_length=300)


class Screen(BaseModel):
    """What the researcher has on screen when they ask; every part is short and optional."""

    stage: str = Field(min_length=1, max_length=40)
    stage_label: str = Field(default="", max_length=120)
    step: str | None = Field(default=None, max_length=10)
    tab: str | None = Field(default=None, max_length=60)
    in_view: list[str] = Field(default_factory=list, max_length=12)
    shown: list[str] = Field(default_factory=list, max_length=16)
    focus: Focus | None = None
    unsaved: list[Unsaved] = Field(default_factory=list, max_length=20)
    waiting: list[str] = Field(default_factory=list, max_length=8)
    editable: bool = True


class Ask(BaseModel):
    text: str = Field(min_length=1, max_length=8000)
    screen: Screen | None = None


def prefix(design) -> str:
    """The first words of every question about a design: its title and the id its tools take."""
    return f'About the design "{design.title}" (id {design.object_id}): '


def _short(text: str, n: int = 200) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[: n - 1] + "…"


def screen_block(view: dict[str, Any], screen: Screen | None) -> str:
    """The screen as the agent reads it: what the researcher sees, then what the platform knows of
    the design now. Context, not a request: the agent answers the question, not this."""
    lines: list[str] = []
    if screen is not None:
        where = f'stage "{screen.stage_label or screen.stage}"'
        if screen.step:
            where += f" (step {screen.step} of the design)"
        if screen.tab:
            where += f', tab "{screen.tab}"'
        lines.append(f"The researcher is on {where}.")
        if screen.in_view:
            lines.append(
                "On their screen now: " + "; ".join(_short(x, 120) for x in screen.in_view)
            )
        if screen.shown:
            lines.append("The figures it shows: " + "; ".join(_short(x, 160) for x in screen.shown))
        if screen.focus is not None:
            f = screen.focus
            about = f"They asked from the page about {f.kind} “{_short(f.label)}”"
            lines.append(about + (f": {_short(f.text, 1200)}" if f.text else "."))
        if screen.unsaved:
            changed = [
                f"{u.field}: saved {_short(u.saved, 80) or '(empty)'} → in their form "
                f"{_short(u.draft, 80) or '(empty)'}"
                for u in screen.unsaved
            ]
            lines.append("Changed in their form, not saved yet: " + "; ".join(changed))
        if screen.waiting:
            lines.append("Waiting for them: " + "; ".join(_short(x, 160) for x in screen.waiting))
        if not screen.editable:
            lines.append("They may read this design only; they cannot change it.")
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
            + "; ".join(_short(b["message"], 140) for b in blockers[:5])
            + (f"; and {len(blockers) - 5} more" if len(blockers) > 5 else "")
        )
    lines.append(
        "Read this as context: 'this', 'here' and 'it' in the question point at it. Answer the "
        "question; do not repeat this block. Read the design with its tools for anything more."
    )
    return SCREEN + "\n" + "\n".join(lines) + "\n</screen>"


def focus_step(view: dict[str, Any], screen: Screen | None) -> str:
    """Choose a valid step from the saved view, taking the screen's current step when known."""
    steps = view["steps"]
    requested = (screen.step or "").upper() if screen is not None else ""
    if requested.isdecimal():
        requested = f"S{requested}"
    if requested in {item["step"] for item in steps}:
        return requested
    return next(
        (item["step"] for item in steps if item["state"] in ("open", "running")),
        steps[-1]["step"],
    )


def phase_reader(context, step: str):
    """The design's focal step, supplied to the shared agent and its phase-aware Skills."""
    standard = load("ed-1.1") if step.startswith("B") else load()
    teaching = standard.step(step)
    text = (
        f"Active design: {context.design_id}. Focus: {step} — {teaching['title']}. "
        f"Expected output: {teaching['output']}. Read saved decisions with design_read. "
        "You may consult other steps of this design as needed."
    )

    async def phase() -> PhaseNow:
        return PhaseNow(key=step, text=text)

    return phase


async def session_for(
    app_state, workspace: Workspace, user_id: UUID, design_id: str
) -> AgentSession:
    """The researcher's conversation about this design. Refused while a turn is pending."""
    async with study_writes(app_state, workspace.id) as db:
        await db.get(Workspace, workspace.id, with_for_update=True)
        row = await db.scalar(
            select(AgentSession)
            .where(
                AgentSession.workspace_id == workspace.id,
                AgentSession.created_by == user_id,
                AgentSession.design_id == design_id,
                AgentSession.role == "assistant",
            )
            .order_by(AgentSession.created_at.desc())
            .limit(1)
        )
        if row is None:
            row = AgentSession(
                workspace_id=workspace.id,
                mode="together",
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


async def start(
    app_state,
    workspace: Workspace,
    session: AgentSession,
    user_id: UUID,
    text: str,
    *,
    step: str,
    base_seq: int,
) -> str:
    """Start a turn of the session on ``text`` in the background, as the workspace's own route
    does: within the project's budget, inside a Run."""
    from management.workspace.turns import (
        ensure_turn_allowed,
        make_runtime,
        set_running,
        turns_of,
    )

    async with study_reads(app_state, workspace.id) as db:
        await ensure_turn_allowed(app_state, db, workspace.project_id)
    session = await set_running(
        app_state,
        workspace.id,
        session.id,
        waiting=False,
        design_step=step,
        design_base_seq=base_seq,
    )
    try:
        runtime = await make_runtime(app_state, workspace, session, user_id)
        async with study_writes(app_state, workspace.id) as writes:
            await runs.ensure_open(
                writes,
                app_state,
                await writes.get(Workspace, workspace.id, with_for_update=True),
                actor_user_id=user_id,
                title="Design assistant",
            )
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
        design_scoped=True,
    )
    return str(session.turn_id)


def fix_text(design, dry: dict[str, Any], attempt: int, allowed: int) -> str:
    """What the assistant is asked after a failed dry run."""
    failing = [
        f"{c['id']}: {_short(c.get('error') or 'failed', 300)}"
        + (f" (line {c['line']})" if c.get("line") else "")
        for c in dry.get("configs") or []
        if not c.get("ok")
    ]
    leaks = [
        f"{x['code']} {x['status']}: {_short(x.get('detail') or x.get('text') or '', 200)}"
        for x in dry.get("leakage") or []
        if x.get("status") in ("fail", "warn")
    ][:5]
    problems = [_short(p.get("message", ""), 200) for p in dry.get("problems") or []][:5]
    parts = [
        f"{FIX} The dry run I started has ended {dry.get('status')} (try {attempt} of {allowed}).",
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
        "going back to it is often the fix), write the fix (design_write_run_function: it waits "
        "for my approval), start the dry run "
        "again (design_dry_run) and wait for it (design_dry_run_wait); repeat while tries are "
        "left. If the cause is in the plan, not the code (a configuration that cannot fit these "
        "data, leakage the plan itself causes), change nothing: tell me in plain words what to "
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
    standard = load(made.protocol.standard)
    allowed = 1 + int(standard.budgets["dry_run_fixes"])
    if failed >= allowed:
        return None
    try:
        session = await session_for(app_state, workspace, user_id, design_id)
        return await start(
            app_state,
            workspace,
            session,
            user_id,
            fix_text(design, dry, failed, allowed),
            step="S8" if nine(standard) else "B5",
            base_seq=design.revision,
        )
    except APIError as refused:
        logger.info("dry run fix not started: %s", refused.code)
        return None
