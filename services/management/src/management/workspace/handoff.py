"""The request to move a project from the data stage to the question stage.

The requester sends a form: what the data stage holds, copied by code from its record (never
written by an agent), and what only they can say, the purpose and the ethics answers. A Project
Manager approves it, asks for changes (the requester edits and sends it again) or rejects it, with
a reason unless approving. The requester is told and then accepts, which opens the question
Workspace on the data exactly as it was sent, or declines, which starts nothing.

A project holds one handoff at a time: while one waits or stands approved it is the only one, and
once one is accepted no other is sent. A rejected or declined one leaves room for a new one.
"""

import hashlib
import json
from dataclasses import asdict
from datetime import UTC, datetime
from typing import Any, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, Request
from logos_question import data_view, decisions, ethics, framing, phases
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.service import ensure_writable_project, require_project_access
from management.core.errors import APIError
from management.core.responses import ApiResponse, ok
from management.core.roles import ProjectRole
from management.core.sessions import Principal, require_active_csrf, require_active_principal
from management.db.session import get_db
from management.notifications.service import notify_project_members
from management.workspace.models import StageHandoff, Workspace
from management.workspace.question import store
from management.workspace.record import append_record, study_writes

router = APIRouter(tags=["handoffs"])

#: States in which a handoff still holds the project: no other may be sent.
OPEN = ("submitted", "changes_requested", "approved", "accepted")
PENDING_KIND = "handoff_pending_approval"
DECISIONS = {
    "approve": ("approved", "handoff_approved"),
    "changes": ("changes_requested", "handoff_changes_requested"),
    "reject": ("rejected", "handoff_rejected"),
}
UNKNOWN = "Tôi không biết"


class Purpose(BaseModel):
    use: str = Field(min_length=1, max_length=2000)
    users: str = Field(default="", max_length=500)
    #: What answer A and B lead to: not asked on the form, taught in the stage once a question
    #: exists; kept for a requester who already knows.
    if_a: str = Field(default="", max_length=2000)
    if_b: str = Field(default="", max_length=2000)


class HandoffForm(BaseModel):
    """What the requester writes or picks; the rest of the form is copied from the data stage."""

    purpose: Purpose
    #: The data stage's patterns, by id, the requester carries over as draft questions.
    candidates: list[str] = Field(default_factory=list, max_length=50)
    #: The domain, when the requester confirms or corrects what the data stage settled.
    domain: str | None = Field(default=None, max_length=500)
    #: The ethics questions about the data (``purpose``, ``identify``) by key, when the data holds
    #: a sensitive column; the questions about the question are asked later, in the stage.
    ethics: dict[str, str] = Field(default_factory=dict)
    note: str = Field(default="", max_length=4000)


class DecisionBody(BaseModel):
    decision: Literal["approve", "changes", "reject"]
    reason: str = Field(default="", max_length=4000)
    conditions: str = Field(default="", max_length=4000)


class HandoffItem(BaseModel):
    id: UUID
    project_id: UUID
    data_workspace_id: UUID
    data_seq: int
    question_workspace_id: UUID | None
    requested_by: UUID | None
    state: str
    payload: dict[str, Any]
    digest: str
    decided_by: UUID | None
    reason: str | None
    conditions: str | None
    decided_at: datetime | None
    answered_at: datetime | None
    created_at: datetime


def _item(row: StageHandoff) -> HandoffItem:
    return HandoffItem.model_validate(row, from_attributes=True)


def _digest(payload: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def from_dataset(view: data_view.DataView) -> dict[str, Any]:
    """What the data stage holds, as the form shows it: copied from its record, nothing inferred
    but the sensitive columns, which code reads from each column's name and meaning."""
    return {
        "version": view.version,
        "readiness": view.readiness,
        "domain": view.domain,
        "domain_confirmed": view.domain_known,
        "rows": view.rows,
        "holdout_rows": view.confirmation_rows,
        "columns": [
            {
                "name": name,
                "role": view.confirmed.get(name) or view.roles.get(name),
                "role_confirmed": name in view.confirmed,
                "known_before_outcome": view.known_before.get(name),
                "attribute": name in view.attributes,
                "sensitive": view.sensitive.get(name),
                "distinct": view.distinct.get(name),
            }
            for name in sorted(view.columns)
        ],
        "findings": [
            {"id": c.pattern, "question": c.text, "columns": list(c.columns)}
            for c in view.candidates
        ],
        "looks": len(view.looks),
        "issues": [asdict(issue) for issue in view.issues],
        "skipped_checks": sorted(view.skipped),
        "row_order_verified": view.order_verified,
        #: What code sees about whether a person can be identified, for the requester to confirm.
        "identify_seen": ethics.identify_seen(view),
    }


async def _snapshot(request: Request, db: AsyncSession, data: Workspace, principal: Principal):
    readiness = await store.readiness_of(
        request.app.state, data, store.Actor("user", principal.user.id, None)
    )
    lines = await store.data_lines(db, data, data.last_seq)
    view = data_view.read(store.QuestionRecord(lines, []), readiness)
    return data.last_seq, from_dataset(view)


def _payload(form: HandoffForm, dataset: dict[str, Any]) -> dict[str, Any]:
    known = {f["id"] for f in dataset["findings"]}
    unknown = [c for c in form.candidates if c not in known]
    if unknown:
        raise APIError(422, "HANDOFF_INVALID", f"No such finding of the data stage: {unknown}")
    wrong = set(form.ethics) - set(ethics.DATA_KEYS)
    if wrong:
        raise APIError(
            422,
            "HANDOFF_INVALID",
            f"The form asks only the ethics questions about the data {list(ethics.DATA_KEYS)}; "
            f"not {sorted(wrong)}",
        )
    sensitive = [c["name"] for c in dataset["columns"] if c["sensitive"]]
    # Shown to the manager; the question stage asks what is left once a question uses one.
    unanswered = (
        [k for k in ethics.DATA_KEYS if not form.ethics.get(k, "").strip()] if sensitive else []
    )
    return {
        "from_dataset": dataset,
        **form.model_dump(mode="json"),
        "ethics_unanswered": unanswered,
    }


async def _handoff(db: AsyncSession, project_id: UUID, handoff_id: UUID) -> StageHandoff:
    row = await db.get(StageHandoff, handoff_id, with_for_update=True)
    if row is None or row.project_id != project_id:
        raise APIError(404, "NOT_FOUND", "Handoff was not found")
    return row


def _requester(row: StageHandoff, principal: Principal) -> None:
    if row.requested_by != principal.user.id:
        raise APIError(403, "NOT_REQUESTER", "Only the person who sent the handoff may do this")


def _state(row: StageHandoff, *allowed: str) -> None:
    if row.state not in allowed:
        raise APIError(409, "HANDOFF_STATE", f"The handoff is {row.state}")


async def _ask_managers(db: AsyncSession, row: StageHandoff) -> None:
    await notify_project_members(
        db,
        row.project_id,
        PENDING_KIND,
        actor_user_id=row.requested_by,
        roles=[ProjectRole.MANAGER],
        exclude_user_id=row.requested_by,
    )


@router.get("/{project_id}/handoffs", response_model=ApiResponse[list[HandoffItem]])
async def list_handoffs(
    project_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[HandoffItem]]:
    await require_project_access(db, principal, project_id)
    rows = await db.scalars(
        select(StageHandoff)
        .where(StageHandoff.project_id == project_id)
        .order_by(StageHandoff.created_at.desc())
    )
    return ok([_item(r) for r in rows])


@router.get("/{project_id}/handoffs/{handoff_id}", response_model=ApiResponse[HandoffItem])
async def read_handoff(
    project_id: UUID,
    handoff_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[HandoffItem]:
    await require_project_access(db, principal, project_id)
    row = await db.get(StageHandoff, handoff_id)
    if row is None or row.project_id != project_id:
        raise APIError(404, "NOT_FOUND", "Handoff was not found")
    return ok(_item(row))


@router.post("/{project_id}/handoffs", status_code=201, response_model=ApiResponse[HandoffItem])
async def send_handoff(
    project_id: UUID,
    body: HandoffForm,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[HandoffItem]:
    """Send the form to the Project Managers, with the data stage as it stands now."""
    project, _ = await require_project_access(db, principal, project_id, contribute=True, lock=True)
    ensure_writable_project(project)
    held = await db.scalar(
        select(StageHandoff.state).where(
            StageHandoff.project_id == project_id, StageHandoff.state.in_(OPEN)
        )
    )
    if held is not None:
        raise APIError(
            409,
            "HANDOFF_OPEN",
            f"The project already has a handoff that is {held}: edit it, or wait for its answer",
        )
    data = await db.scalar(
        select(Workspace)
        .where(Workspace.project_id == project_id, Workspace.kind == "data")
        .order_by(Workspace.created_at.desc())
        .limit(1)
    )
    if data is None:
        raise APIError(409, "NO_DATA_WORKSPACE", "Open a data Workspace before the handoff")
    seq, dataset = await _snapshot(request, db, data, principal)
    payload = _payload(body, dataset)
    row = StageHandoff(
        project_id=project_id,
        data_workspace_id=data.id,
        data_seq=seq,
        requested_by=principal.user.id,
        state="submitted",
        payload=payload,
        digest=_digest(payload),
    )
    db.add(row)
    await db.flush()
    await _ask_managers(db, row)
    await db.commit()
    return ok(_item(row))


@router.put("/{project_id}/handoffs/{handoff_id}", response_model=ApiResponse[HandoffItem])
async def edit_handoff(
    project_id: UUID,
    handoff_id: UUID,
    body: HandoffForm,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[HandoffItem]:
    """Edit a handoff no manager has approved yet; it is sent again on the data as it stands."""
    project, _ = await require_project_access(db, principal, project_id, contribute=True)
    ensure_writable_project(project)
    row = await _handoff(db, project_id, handoff_id)
    _requester(row, principal)
    _state(row, "submitted", "changes_requested")
    data = await db.get(Workspace, row.data_workspace_id)
    seq, dataset = await _snapshot(request, db, data, principal)
    payload = _payload(body, dataset)
    asked_again = row.state == "changes_requested"
    row.payload, row.digest, row.data_seq = payload, _digest(payload), seq
    row.state, row.updated_at = "submitted", datetime.now(UTC)
    if asked_again:
        await _ask_managers(db, row)
    await db.commit()
    return ok(_item(row))


@router.post(
    "/{project_id}/handoffs/{handoff_id}/decision", response_model=ApiResponse[HandoffItem]
)
async def decide_handoff(
    project_id: UUID,
    handoff_id: UUID,
    body: DecisionBody,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[HandoffItem]:
    """A Project Manager approves, asks for changes, or rejects; the last two need a reason."""
    project, _ = await require_project_access(db, principal, project_id, manage=True)
    ensure_writable_project(project)
    row = await _handoff(db, project_id, handoff_id)
    _state(row, "submitted")
    if body.decision != "approve" and not body.reason.strip():
        raise APIError(422, "REASON_REQUIRED", "Say why, so the requester knows what to change")
    state, kind = DECISIONS[body.decision]
    now = datetime.now(UTC)
    row.state, row.decided_by, row.decided_at, row.updated_at = state, principal.user.id, now, now
    row.reason = body.reason.strip() or None
    row.conditions = body.conditions.strip() or None
    if row.requested_by is not None:
        await notify_project_members(
            db,
            project_id,
            kind,
            actor_user_id=principal.user.id,
            only_user_id=row.requested_by,
            note=row.reason,
        )
    await db.commit()
    return ok(_item(row))


@router.post("/{project_id}/handoffs/{handoff_id}/decline", response_model=ApiResponse[HandoffItem])
async def decline_handoff(
    project_id: UUID,
    handoff_id: UUID,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[HandoffItem]:
    """The requester does not go on: nothing starts."""
    await require_project_access(db, principal, project_id, contribute=True)
    row = await _handoff(db, project_id, handoff_id)
    _requester(row, principal)
    _state(row, "approved")
    row.state = "declined"
    row.answered_at = row.updated_at = datetime.now(UTC)
    await db.commit()
    return ok(_item(row))


def seed(record: store.QuestionRecord, payload: dict[str, Any], by: str) -> None:
    """What the form settled, written on the question record so the stage never asks it again:
    the purpose, the domain the requester confirmed, the ethics answers, and the findings they
    carried over, which the stage then frames as its draft questions (after looking)."""
    framing.write_purpose(record, by=by, **payload["purpose"])
    if payload.get("domain"):
        decisions.record_decision(
            record, stop=phases.DOMAIN, subject="domain", choice=payload["domain"], by=by
        )
    for pattern in payload.get("candidates", []):
        decisions.record_decision(
            record, stop=data_view.CARRY, subject=pattern, choice="carried", by=by
        )
    for key, answer in payload.get("ethics", {}).items():
        known = answer.strip() != UNKNOWN
        decisions.record_decision(
            record, stop=ethics.ETHICS, subject=key, choice=answer, known=known, by=by
        )


@router.post("/{project_id}/handoffs/{handoff_id}/accept", response_model=ApiResponse[HandoffItem])
async def accept_handoff(
    project_id: UUID,
    handoff_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[HandoffItem]:
    """The requester goes on: the question Workspace opens on the data as it was approved."""
    project, _ = await require_project_access(db, principal, project_id, contribute=True)
    ensure_writable_project(project)
    row = await _handoff(db, project_id, handoff_id)
    _requester(row, principal)
    _state(row, "approved")
    uid = principal.user.id
    await db.rollback()  # the writes below run in the Study Record's own session
    async with study_writes(request.app.state) as writes:
        row = await writes.get(StageHandoff, handoff_id, with_for_update=True)
        _state(row, "approved")
        workspace = Workspace(project_id=project_id, kind="question", name="Câu hỏi & Giả thuyết")
        workspace.created_by = uid
        writes.add(workspace)
        await writes.flush()
        await append_record(
            writes,
            workspace.id,
            kind="workspace.created",
            payload={
                "summary": "Mở stage Câu hỏi từ handoff đã được duyệt.",
                "handoff_id": str(row.id),
                "digest": row.digest,
                "conditions": row.conditions,
            },
            actor_kind="user",
            actor_user_id=uid,
        )
        row.state, row.question_workspace_id = "accepted", workspace.id
        row.answered_at = row.updated_at = datetime.now(UTC)
        await writes.flush()
        record = await store.load(writes, workspace)
        seed(record, row.payload, str(uid))
        await store.flush(writes, workspace, record, store.Actor("user", uid, None))
        item = _item(row)
    return ok(item)
