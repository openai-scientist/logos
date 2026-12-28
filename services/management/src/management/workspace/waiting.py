"""What of the stages waits for one member, across their projects: the kinds the Platform's inbox
lists besides invitations. A Run waits for whoever started it once nothing works in it; a handoff
or a design waits for the managers who can approve it, then for whoever sent it: to change what
was returned, or to hand off what was locked."""

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.clock import as_utc
from management.core.roles import ProjectRole
from management.identity.models import User, UserStatus
from management.inbox.service import InboxItem, register_inbox_provider
from management.projects.models import Project, ProjectMembership
from management.workspace import assigned, pending
from management.workspace.models import AgentSession, StudyRecord, Workspace

RUN_NAMES = {"data": "Data preparation", "question": "Hypothesis", "execution": "Execution"}
#: a run of an experiment, from the record that starts it to the one that ends it
JOB_STARTED, JOB_DONE = "execution.run_started", "execution.run_done"
#: what comes after the development runs: once one of them is there, the opening is decided
OPENING_DECIDED = ("execution.seal_opened", "execution.read", "execution.initial_conclusion")


@dataclass(frozen=True)
class _Mine:
    project: Project
    manages: bool
    #: the only Project Manager: may approve what they sent themselves
    alone: bool

    def approves(self, senders: Iterable[str | None], me: str) -> bool:
        return self.manages and (self.alone or me not in senders)


async def _projects(db: AsyncSession, user_id: UUID) -> dict[UUID, _Mine]:
    """The member's projects that take changes. What was open when a project was completed can
    still be finished, so it stays listed."""
    rows = (
        await db.execute(
            select(Project, ProjectMembership.role_code)
            .join(ProjectMembership, ProjectMembership.project_id == Project.id)
            .where(
                ProjectMembership.user_id == user_id,
                ProjectMembership.status == "active",
                Project.archived_at.is_(None),
            )
        )
    ).all()
    managed = [project.id for project, role in rows if role == ProjectRole.MANAGER]
    shared = set(
        await db.scalars(
            select(ProjectMembership.project_id)
            .join(User, User.id == ProjectMembership.user_id)
            .where(
                ProjectMembership.project_id.in_(managed),
                ProjectMembership.role_code == ProjectRole.MANAGER,
                ProjectMembership.status == "active",
                ProjectMembership.user_id != user_id,
                User.status == UserStatus.ACTIVE,
            )
        )
    )
    return {
        project.id: _Mine(project, role == ProjectRole.MANAGER, project.id not in shared)
        for project, role in rows
    }


def _item(
    kind: str, mine: _Mine, row: StudyRecord, workspace: Workspace, title: str, summary: str,
    **data: Any,
) -> InboxItem:  # fmt: skip
    return InboxItem(
        kind=kind,
        id=str(row.object_id),
        created_at=as_utc(row.created_at),
        project_id=str(mine.project.id),
        project_name=mine.project.name,
        title=title,
        summary=summary,
        data={
            "project_slug": mine.project.slug,
            "stage": workspace.kind,
            "workspace_id": str(workspace.id),
            **data,
        },
    )


async def working(db: AsyncSession, runs: list[tuple[StudyRecord, Workspace]]) -> set[str]:
    """The Runs something works in: a turn of an agent (a question to the tutor changes nothing
    of the research), or an experiment started and not ended within its time. An Execution Run whose
    development runs are in waits for a person to open the sealed rows or to conclude without them,
    also while its assistant still writes about them."""
    ids = [str(row.object_id) for row, _ in runs]
    busy = set(
        await db.scalars(
            select(AgentSession.run_id)
            .where(
                AgentSession.run_id.in_(ids),
                AgentSession.status == "running",
                AgentSession.role != "tutor",
            )
            .execution_options(include_all_runs=True)
        )
    )
    jobs: dict[str, tuple[str, str]] = {}
    developed: dict[str, dict[str, bool]] = {}
    decided: set[str] = set()
    for row in await db.scalars(
        select(StudyRecord)
        .where(
            StudyRecord.workspace_id.in_([w.id for _, w in runs if w.kind == "execution"]),
            StudyRecord.run_id.in_(ids),
            StudyRecord.kind.in_((JOB_STARTED, JOB_DONE, *OPENING_DECIDED)),
        )
        .order_by(StudyRecord.seq)
        .execution_options(include_all_runs=True)
    ):
        if row.kind in OPENING_DECIDED:
            decided.add(str(row.run_id))
            continue
        job = str(row.payload.get("job_id"))
        if row.kind == JOB_DONE and row.payload.get("part") == "development":
            ended = developed.setdefault(str(row.run_id), {})
            if not row.payload.get("fork"):
                ended[str(row.payload.get("design"))] = "failure" not in row.payload
        if row.kind == JOB_STARTED:
            jobs[job] = (str(row.run_id), str(row.payload.get("deadline") or ""))
        else:
            jobs.pop(job, None)
    now = datetime.now(UTC)
    asks = {r for r, ended in developed.items() if ended and all(ended.values())} - decided
    return (busy - asks) | {
        run_id
        for run_id, deadline in jobs.values()
        if deadline and as_utc(datetime.fromisoformat(deadline)) > now
    }


async def stage_runs(db: AsyncSession, user_id: UUID) -> list[InboxItem]:
    projects = await _projects(db, user_id)
    runs = [
        (row, workspace)
        for row, workspace in (await db.execute(pending.stage_runs(list(projects)))).all()
        # a design Run stays open as the place its designs live in: the designs wait, not the Run
        if row.actor_user_id == user_id and workspace.kind in RUN_NAMES
    ]
    busy = await working(db, runs)
    items = []
    for row, workspace in runs:
        if str(row.object_id) in busy:
            continue
        started = row.payload.get("data") or {}
        number = int(started["number"])
        items.append(
            _item(
                "stage_run",
                projects[row.study_id],
                row,
                workspace,
                f"{RUN_NAMES[workspace.kind]} run #{number:03d}",
                started.get("title") or "Open and waiting for you",
                run_id=str(row.object_id),
                run_number=number,
                step="continue",
            )  # fmt: skip
        )
    return items


async def handoffs(db: AsyncSession, user_id: UUID) -> list[InboxItem]:
    projects, me = await _projects(db, user_id), str(user_id)
    rows = await db.execute(
        pending.links(list(projects), ["submitted", "approved", "changes_requested"])
    )
    items = []
    for row, workspace in rows.all():
        mine, data = projects[row.study_id], row.payload.get("data") or {}
        sender = data.get("requested_by")
        if row.status == "submitted":
            if not mine.approves([sender], me):
                continue
            step, summary = "decide", "Waiting for your approval"
        elif sender != me:
            continue
        elif row.status == "approved":
            conditions = (data.get("decision") or {}).get("conditions")
            step = "accept"
            summary = (
                "Approved with conditions: read and accept them"
                if conditions
                else "Approved: accept it to go on"
            )
        else:
            step, summary = "revise", "Returned with changes to make"
        source, target = data["source"], data["target"]
        items.append(
            _item(
                "handoff",
                mine,
                row,
                workspace,
                f"Handoff from {source['workspace_name']} run #{int(source['run_number']):03d} "
                f"to {target['workspace_name']}",
                summary,
                step=step,
            )  # fmt: skip
        )
    return items


async def assignments(db: AsyncSession, user_id: UUID) -> list[InboxItem]:
    """The questions a Project Manager gave the member to design, until a design is submitted."""
    projects = await _projects(db, user_id)
    items = []
    for row, workspace, work in await assigned.open_work(db, list(projects), user_id):
        due = row.payload.get("due")
        item = _item(
            "design",
            projects[row.study_id],
            row,
            workspace,
            work.question or "A question to design",
            f"Assigned to you, due {due}" if due else "Assigned to you",
            step="assigned",
            design_id=work.design_id,
            run_id=work.run_id,
        )
        item.id = str(row.id)  # an assignment is no object of its own
        items.append(item)
    return items


async def designs(db: AsyncSession, user_id: UUID) -> list[InboxItem]:
    projects, me = await _projects(db, user_id), str(user_id)
    rows = (
        await db.execute(
            pending.designs(list(projects), ["draft", "proposed", "rejected", "committed"])
        )
    ).all()
    named: dict[str, tuple[str | None, str | None]] = {}
    sent: dict[str, str | None] = {}
    for made in await db.execute(
        select(
            StudyRecord.object_id,
            StudyRecord.status,
            StudyRecord.actor_user_id,
            StudyRecord.payload["data", "title"].as_string().label("title"),
            StudyRecord.payload["data", "created_by"].as_string().label("created_by"),
        )
        .where(
            StudyRecord.workspace_id.in_({workspace.id for _, workspace in rows}),
            StudyRecord.object_id.in_([row.object_id for row, _ in rows]),
            StudyRecord.object_kind == pending.DESIGN,
        )
        .order_by(StudyRecord.seq)
        .execution_options(include_all_runs=True)
    ):
        named.setdefault(made.object_id, (made.title, made.created_by))
        if made.status == "proposed":
            sent[made.object_id] = made.actor_user_id and str(made.actor_user_id)
    # the designs of one Run are handed on together, once each one ever sent is locked; handing on
    # finishes the Run, so what is locked in an open one still waits for whoever sent it
    unlocked = {
        row.run_id for row, _ in rows if row.status != "committed" and str(row.object_id) in sent
    }
    listed: set[str | None] = set()
    items = []
    for row, workspace in rows:
        mine, (title, author) = projects[row.study_id], named[str(row.object_id)]
        sender = sent.get(str(row.object_id))
        if row.status == "draft":
            continue
        if row.status == "committed":
            if row.run_id in unlocked or row.run_id in listed or sender != me:
                continue
            listed.add(row.run_id)
            step, summary = "hand_on", "Locked: hand it off to Execution"
        elif row.status == "proposed":
            if not mine.approves([author, sender], me):
                continue
            step, summary = "decide", "Waiting for your approval"
        elif sender != me:
            continue
        else:
            step, summary = "revise", "Returned with a reason"
        items.append(
            _item(
                "design",
                mine,
                row,
                workspace,
                title or "Design",
                summary,
                step=step,
                run_id=row.run_id,
            )  # fmt: skip
        )
    return items


register_inbox_provider("stage_run", stage_runs)
register_inbox_provider("handoff", handoffs)
register_inbox_provider("design", designs)
register_inbox_provider("assignment", assignments)
