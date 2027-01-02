"""The project activity feed: a safe, readable projection of the project's audit events and of
the steps its stages wrote in the Study Record (Runs, handoffs, designs).

Only what ``ACTIONS`` and ``RECORDS`` list is shown. Raw audit ``details`` and record payloads
never leave this module: each item carries a normalized action, an English summary, the actor,
the resource it is about and, for settings changes, the allowlisted field changes.
"""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from uuid import UUID

from sqlalchemy import and_, false, func, literal, or_, select, union_all
from sqlalchemy.ext.asyncio import AsyncSession

from management.audit.models import AuditEvent
from management.connections.models import DataConnection
from management.core.urls import avatar_url
from management.datasets.models import Dataset
from management.identity.models import User
from management.projects.models import ProjectFile
from management.projects.schemas.activity import (
    ActivityActor,
    ActivityCategory,
    ActivityChange,
    ActivityItem,
    ActivityResource,
)
from management.projects.settings_service import PRIVATE_FIELDS
from management.workspace.models import StudyRecord, Workspace
from management.workspace.pending import STAGE_KINDS

# Detail keys that may name a resource that no longer exists. Nothing else from `details`
# is ever shown: other keys can hold old values, emails, hosts or file hashes.
LABEL_KEYS = ("name", "title", "filename", "topic")

Describe = Callable[[dict[str, Any]], tuple[str, str]]


@dataclass(frozen=True)
class Entry:
    category: ActivityCategory
    # Which resource the item points at: decides the label lookup and the resource type.
    resource: str
    describe: Describe


def _fixed(action: str, summary: str) -> Describe:
    return lambda _details: (action, summary)


PRODUCTS = {"plus": "Plus", "pro": "Pro", "topup": ""}


def _studies_added(action: str, verb: str) -> Describe:
    def describe(details: dict[str, Any]) -> tuple[str, str]:
        product, credits = PRODUCTS.get(details.get("product")), details.get("credits")
        if product is None or not isinstance(credits, int):
            return action, f"{verb} studies"
        count = f"{credits} {'study' if credits == 1 else 'studies'}"
        said = f"{verb} {product}: {count}" if product else f"{verb} {count}"
        if isinstance(vnd := details.get("vnd"), int):
            said += f" for {vnd:,} VND"
        return action, said + (f" ({details['note']})" if details.get("note") else "")

    return describe


def _study_used(details: dict[str, Any]) -> tuple[str, str]:
    action = "billing.study_used"
    if not details.get("study"):
        return action, "used a study"
    return action, f"used a study for “{details['study']}”, {details.get('left')} left"


ACTIONS: dict[str, Entry] = {
    # billing
    "billing.order_paid": Entry("billing", "project", _studies_added("billing.bought", "bought")),
    "billing.credits_given": Entry("billing", "project", _studies_added("billing.given", "gave")),
    "billing.study_used": Entry("billing", "project", _study_used),
    # data
    "dataset.created": Entry("data", "dataset", _fixed("dataset.created", "added a dataset")),
    "dataset.version_added": Entry(
        "data", "dataset_from_details", _fixed("dataset.version_added", "added a dataset version")
    ),
    "dataset.updated": Entry("data", "dataset", _fixed("dataset.updated", "updated a dataset")),
    "dataset.deleted": Entry("data", "dataset", _fixed("dataset.deleted", "deleted a dataset")),
    "dataset.approved": Entry(
        "data", "dataset", _fixed("dataset.approved", "approved a dataset for use")
    ),
    "dataset.rejected": Entry("data", "dataset", _fixed("dataset.rejected", "rejected a dataset")),
    "project_file.uploaded": Entry(
        "data", "project_file", _fixed("file.uploaded", "uploaded a file")
    ),
    "project_file.deleted": Entry("data", "project_file", _fixed("file.deleted", "deleted a file")),
    "connection.created": Entry(
        "data", "data_connection", _fixed("connection.created", "added a data connection")
    ),
    "connection.renamed": Entry(
        "data", "data_connection", _fixed("connection.renamed", "renamed a data connection")
    ),
    "connection.reauthorized": Entry(
        "data",
        "data_connection",
        _fixed("connection.reauthorized", "reconnected a data connection"),
    ),
    "connection.import_started": Entry(
        "data", "data_connection", _fixed("connection.import_started", "imported data")
    ),
    "connection.deleted": Entry(
        "data", "data_connection", _fixed("connection.deleted", "deleted a data connection")
    ),
    # members: an accepted invitation is recorded as `member_added`, so it shows once.
    "project.member_invited": Entry(
        "members", "member", _fixed("member.invited", "invited a member")
    ),
    "project.member_invite_sent": Entry(
        "members", "member", _fixed("member.invite_resent", "sent an invitation again")
    ),
    "project.member_invite_declined": Entry(
        "members", "member", _fixed("member.invite_declined", "declined an invitation")
    ),
    "project.member_invite_cancelled": Entry(
        "members", "member", _fixed("member.invite_cancelled", "cancelled an invitation")
    ),
    "project.member_added": Entry(
        "members", "member", _fixed("member.joined", "joined the project")
    ),
    "project.member_role_changed": Entry(
        "members", "member", _fixed("member.role_changed", "changed a member's role")
    ),
    "project.member_revoked": Entry(
        "members", "member", _fixed("member.removed", "removed a member")
    ),
    "project.member_left": Entry("members", "member", _fixed("member.left", "left the project")),
    "project.ownership_transferred": Entry(
        "members",
        "project",
        _fixed("project.ownership_transferred", "transferred project ownership"),
    ),
    "project.owner_assigned": Entry(
        "members",
        "project",
        _fixed("project.owner_assigned", "gave the project a new owner as a Platform Admin"),
    ),
    # the report of a study
    "report.commented": Entry(
        "research", "project", _fixed("report.commented", "commented on a report")
    ),
    "report.comment_deleted": Entry(
        "research", "project", _fixed("report.comment_deleted", "deleted a comment on a report")
    ),
    "report.approved": Entry(
        "research", "project", _fixed("report.approved", "approved a report as final")
    ),
    "report.approval_withdrawn": Entry(
        "research",
        "project",
        _fixed("report.approval_withdrawn", "withdrew the approval of a report"),
    ),
    # settings
    "project.settings_updated": Entry(
        "settings", "project", _fixed("settings.updated", "changed project settings")
    ),
    "project.tokens_requested": Entry(
        "settings", "project", _fixed("tokens.requested", "asked for a higher token limit")
    ),
    "project.tokens_decided": Entry(
        "settings", "project", _fixed("tokens.decided", "answered a request for more tokens")
    ),
    "project.updated": Entry(
        "settings", "project", _fixed("project.updated", "updated the project details")
    ),
    "project.archived": Entry(
        "settings", "project", _fixed("project.archived", "archived the project")
    ),
    "project.restored": Entry(
        "settings", "project", _fixed("project.restored", "restored the project")
    ),
    "project.completed": Entry(
        "settings", "project", _fixed("project.completed", "marked the project complete")
    ),
    "project.reopened": Entry(
        "settings", "project", _fixed("project.reopened", "reopened the project")
    ),
}


@dataclass(frozen=True)
class Step:
    """A kind of record of the stages that the feed shows, and its words."""

    action: str
    summary: str
    resource: str
    kind: str
    object_kind: str
    status: str | None = None
    #: Only this version of the object: a design is made once, then changed.
    version: int | None = None
    #: Only what a person did: a step the platform took from it would name nobody.
    by_person: bool = False

    def condition(self):
        parts = [StudyRecord.kind == self.kind, StudyRecord.object_kind == self.object_kind]
        if self.status is not None:
            parts.append(StudyRecord.status == self.status)
        if self.version is not None:
            parts.append(StudyRecord.version == self.version)
        if self.by_person:
            parts.append(StudyRecord.actor_kind == "user")
        return and_(*parts)

    def matches(self, row) -> bool:
        return (
            row.kind == self.kind
            and row.object_kind == self.object_kind
            and self.status in (None, row.status)
            and self.version in (None, row.version)
        )


_RUN, _LINK, _DESIGN = "workspace.run", "link.request", "design.protocol"
RECORDS = (
    Step("stage_run.started", "started a run", "stage_run", "run.started", _RUN),
    *(
        Step(f"stage_run.{status}", summary, "stage_run", "run.finished", _RUN, status=status)
        for status, summary in (
            ("completed", "completed a run"),
            ("failed", "ended a run as failed"),
            ("stopped", "stopped a run"),
            ("abandoned", "abandoned a run"),
        )
    ),
    Step("handoff.requested", "requested a handoff", "handoff", "link.submitted", _LINK),
    Step(
        "handoff.changes_requested",
        "asked for changes to a handoff",
        "handoff",
        "link.changes_requested",
        _LINK,
    ),
    # the lock of a plan stands for the approval of its handoff: the feed shows the lock
    Step(
        "handoff.approved",
        "approved a handoff",
        "handoff",
        "link.approved",
        _LINK,
        by_person=True,
    ),
    Step("handoff.rejected", "rejected a handoff", "handoff", "link.rejected", _LINK),
    Step("handoff.accepted", "accepted a handoff", "handoff", "link.accepted", _LINK),
    Step("handoff.declined", "declined a handoff", "handoff", "link.declined", _LINK),
    Step("handoff.withdrawn", "withdrew a handoff", "handoff", "link.withdrawn", _LINK),
    Step("design.created", "created a design", "design", "object.draft", _DESIGN, version=1),
    Step("design.submitted", "submitted a design", "design", "object.proposed", _DESIGN),
    Step("design.returned", "returned a design", "design", "object.rejected", _DESIGN),
    # approving a design locks it at once, as a new version
    Step("design.locked", "approved and locked a design", "design", "object.committed", _DESIGN),
)
STAGE_LABELS = {
    "data": "Data",
    "question": "Hypothesis",
    "design": "Design",
    "execution": "Execution",
}


def steps_for(category: ActivityCategory | None, action: str | None = None) -> list[Step]:
    if category not in (None, "research"):
        return []
    return [step for step in RECORDS if action in (None, step.action)]


def actions_for(category: ActivityCategory | None, action: str | None = None) -> list[str]:
    found = []
    for raw, entry in ACTIONS.items():
        if category is not None and entry.category != category:
            continue
        if action is not None:
            try:
                if entry.describe({})[0] != action:
                    continue
            except (KeyError, TypeError, ValueError):
                continue
        found.append(raw)
    return found


def activity_catalog() -> list[dict[str, str]]:
    """Every action the feed can show, once each, for a filter."""
    seen: dict[str, dict[str, str]] = {}
    for entry in ACTIONS.values():
        try:
            action, summary = entry.describe({})
        except (KeyError, TypeError, ValueError):
            continue
        seen.setdefault(action, {"action": action, "summary": summary, "category": entry.category})
    for step in RECORDS:
        seen[step.action] = {
            "action": step.action,
            "summary": step.summary,
            "category": "research",
        }
    return sorted(seen.values(), key=lambda item: (item["category"], item["action"]))


def _uuid(value: Any) -> UUID | None:
    try:
        return UUID(str(value))
    except (TypeError, ValueError):
        return None


def _target(row: AuditEvent, entry: Entry) -> tuple[str, UUID | None]:
    """The resource type shown to the client and the id to look up."""
    details = row.details or {}
    match entry.resource:
        case "dataset_from_details":
            return "dataset", _uuid(details.get("dataset_id"))
        case "member":
            return "user", _uuid(details.get("user_id"))
        case "project":
            return "project", row.project_id if entry.category == "billing" else _uuid(
                row.resource_id
            )
        case other:
            return other, _uuid(row.resource_id)


def _changes(row: AuditEvent) -> list[ActivityChange]:
    """Settings changes by field. Private fields name the change but never their values."""
    if row.action != "project.settings_updated":
        return []
    details = row.details or {}
    section = details.get("section")
    values = details.get("values") or {}
    changes = []
    for field in details.get("changed_fields") or []:
        value = values.get(field) if field not in PRIVATE_FIELDS else None
        changes.append(
            ActivityChange(
                field=f"{section}.{field}",
                before=value.get("from") if isinstance(value, dict) else None,
                after=value.get("to") if isinstance(value, dict) else None,
            )
        )
    return changes


LABEL_QUERIES = {
    "dataset": (Dataset, Dataset.name),
    "data_connection": (DataConnection, DataConnection.name),
    "project_file": (ProjectFile, ProjectFile.original_filename),
    "user": (User, User.display_name),
}


async def _labels(
    db: AsyncSession, project_id: UUID, project_name: str, wanted: dict[str, set[UUID]]
) -> dict[tuple[str, UUID], str]:
    """Current names of the resources that still exist, keyed by (type, id)."""
    found: dict[tuple[str, UUID], str] = {}
    for kind, ids in wanted.items():
        if kind == "project":
            found.update({(kind, i): project_name for i in ids if i == project_id})
            continue
        model, column = LABEL_QUERIES[kind]
        query = select(model.id, column).where(model.id.in_(ids))
        if kind != "user":
            # A resource of another project is never named here, even if an id points to it.
            query = query.where(model.project_id == project_id)
        for row_id, name in (await db.execute(query)).all():
            found[(kind, row_id)] = name or ""
    return found


async def list_activity(
    db: AsyncSession,
    *,
    project_id: UUID,
    project_name: str,
    category: ActivityCategory | None,
    from_time: datetime | None,
    to_time: datetime | None,
    limit: int,
    offset: int,
    prefix: str,
    actor_user_id: UUID | None = None,
    action: str | None = None,
) -> tuple[list[ActivityItem], int]:
    def narrowed(query, model):
        if actor_user_id is not None:
            query = query.where(model.actor_user_id == actor_user_id)
        if from_time is not None:
            query = query.where(model.created_at >= from_time)
        if to_time is not None:
            query = query.where(model.created_at < to_time)
        return query

    audits = narrowed(
        select(AuditEvent.id, AuditEvent.created_at, literal("audit").label("source")).where(
            AuditEvent.project_id == project_id,
            AuditEvent.action.in_(actions_for(category, action)),
        ),
        AuditEvent,
    )
    records = narrowed(
        select(StudyRecord.id, StudyRecord.created_at, literal("record").label("source"))
        # Explore is a member's own reading: its Runs are not the project's news.
        .join(Workspace, Workspace.id == StudyRecord.workspace_id)
        .where(
            StudyRecord.study_id == project_id,
            Workspace.kind.in_(STAGE_KINDS),
            or_(false(), *(step.condition() for step in steps_for(category, action))),
        ),
        StudyRecord,
    )
    events = union_all(audits, records).subquery()
    total = int(await db.scalar(select(func.count()).select_from(events)) or 0)
    page = (
        await db.execute(
            select(events.c.id, events.c.source)
            .order_by(events.c.created_at.desc(), events.c.id.desc())
            .limit(limit)
            .offset(offset)
        )
    ).all()
    audit_ids = [event_id for event_id, source in page if source == "audit"]
    rows = (
        (await db.scalars(select(AuditEvent).where(AuditEvent.id.in_(audit_ids)))).all()
        if audit_ids
        else []
    )
    steps = await _record_rows(db, [event_id for event_id, source in page if source == "record"])

    targets = {row.id: _target(row, ACTIONS[row.action]) for row in rows}
    wanted: dict[str, set[UUID]] = {}
    for kind, target_id in targets.values():
        if target_id is not None:
            wanted.setdefault(kind, set()).add(target_id)
    labels = await _labels(db, project_id, project_name, wanted)

    actor_ids = {row.actor_user_id for row in (*rows, *steps) if row.actor_user_id}
    actors: dict[UUID, tuple[str, str | None]] = {}
    if actor_ids:
        result = await db.execute(
            select(User.id, User.display_name, User.avatar_storage_key).where(
                User.id.in_(actor_ids)
            )
        )
        actors = {uid: (name, key) for uid, name, key in result.all()}

    items: dict[UUID, ActivityItem] = {}
    for row in rows:
        entry = ACTIONS[row.action]
        action, summary = entry.describe(row.details or {})
        kind, target_id = targets[row.id]
        label = labels.get((kind, target_id)) if target_id else None
        # A name kept in the audit row stands in only for what that row deleted.
        snapshot = (
            next(
                (row.details[key] for key in LABEL_KEYS if isinstance(row.details.get(key), str)),
                None,
            )
            if row.action.endswith(".deleted") and row.details
            else None
        )
        items[row.id] = ActivityItem(
            id=str(row.id),
            project_id=str(project_id),
            category=entry.category,
            action=action,
            actor=_actor(row.actor_user_id, actors, prefix),
            resource=ActivityResource(
                type=kind,
                id=str(target_id) if target_id else None,
                display_name=label if label is not None else (snapshot or _deleted(kind)),
                available=label is not None,
            ),
            summary=summary,
            changes=_changes(row),
            created_at=row.created_at,
        )
    names = await _record_names(db, project_id, steps)
    for row in steps:
        step = next(step for step in RECORDS if step.matches(row))
        items[row.id] = ActivityItem(
            id=str(row.id),
            project_id=str(project_id),
            category="research",
            action=step.action,
            actor=_actor(row.actor_user_id, actors, prefix),
            resource=ActivityResource(
                type=step.resource,
                id=row.object_id,
                stage=row.stage,
                workspace_id=str(row.workspace_id),
                run_id=row.object_id if step.resource == "stage_run" else row.run_id,
                display_name=_record_label(step, row, names),
                available=True,
            ),
            summary=step.summary,
            changes=[],
            created_at=row.created_at,
        )
    return [items[event_id] for event_id, _ in page], total


async def _record_rows(db: AsyncSession, ids: list[UUID]) -> list[Any]:
    """The records of a page, without their payloads (a locked design's holds its whole plan)."""
    if not ids:
        return []
    source = StudyRecord.payload["data", "source"]
    return list(
        (
            await db.execute(
                select(
                    StudyRecord.id,
                    StudyRecord.workspace_id,
                    StudyRecord.object_id,
                    StudyRecord.object_kind,
                    StudyRecord.kind,
                    StudyRecord.status,
                    StudyRecord.version,
                    StudyRecord.run_id,
                    StudyRecord.actor_user_id,
                    StudyRecord.created_at,
                    Workspace.kind.label("stage"),
                    source["run_number"].as_integer().label("source_run"),
                    StudyRecord.payload["data", "target", "kind"].as_string().label("target"),
                )
                .join(Workspace, Workspace.id == StudyRecord.workspace_id)
                .where(StudyRecord.id.in_(ids))
                .execution_options(include_all_runs=True)
            )
        ).all()
    )


async def _record_names(
    db: AsyncSession, project_id: UUID, rows: list[Any]
) -> dict[str, tuple[str, int | None]]:
    """The title of each Run and design, and a Run's number, from the record that made it."""
    ids = {row.object_id for row in rows if row.object_kind in (_RUN, _DESIGN)}
    if not ids:
        return {}
    found = await db.execute(
        select(
            StudyRecord.object_id,
            StudyRecord.payload["data", "title"].as_string(),
            StudyRecord.payload["data", "number"].as_integer(),
        )
        .where(
            StudyRecord.study_id == project_id,
            StudyRecord.object_id.in_(ids),
            StudyRecord.object_kind.in_((_RUN, _DESIGN)),
            StudyRecord.version == 1,
            StudyRecord.kind.in_(("run.started", "object.draft")),
        )
        .execution_options(include_all_runs=True)
    )
    return {object_id: (title or "", number) for object_id, title, number in found.all()}


def _record_label(step: Step, row: Any, names: dict[str, tuple[str, int | None]]) -> str:
    stage = STAGE_LABELS.get(row.stage, "Research")
    if step.resource == "handoff":
        run = f" run #{row.source_run:03d}" if row.source_run is not None else ""
        return f"{stage}{run} → {STAGE_LABELS.get(row.target, 'next stage')}"
    title, number = names.get(row.object_id, ("", None))
    if step.resource == "design":
        return title or "Untitled design"
    label = f"{stage} run" + (f" #{number:03d}" if number is not None else "")
    return f"{label} · {title}" if title else label


def _deleted(kind: str) -> str:
    return "Deleted user" if kind == "user" else f"Deleted {kind.replace('_', ' ')}"


def _actor(
    user_id: UUID | None, actors: dict[UUID, tuple[str, str | None]], prefix: str
) -> ActivityActor:
    if user_id is None:
        return ActivityActor(user_id=None, display_name="System", avatar_url=None, type="system")
    if user_id not in actors:
        return ActivityActor(
            user_id=None, display_name="Deleted user", avatar_url=None, type="user"
        )
    name, key = actors[user_id]
    return ActivityActor(
        user_id=str(user_id),
        display_name=name,
        avatar_url=avatar_url(prefix, user_id, key),
        type="user",
    )
