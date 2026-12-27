"""What people say about the report of a study: comments, and a Project Manager's approval.

An approval is a label on the report. It opens nothing and blocks nothing: files download with
or without it."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from typing import Annotated, Any
from uuid import UUID

from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.service import (
    ensure_writable_project,
    lock_project_scope,
    require_project_access,
)
from management.audit.service import record_audit
from management.core.errors import APIError
from management.core.responses import ApiResponse, ok
from management.core.roles import ProjectRole
from management.core.sessions import Principal, require_active_csrf, require_active_principal
from management.core.urls import api_prefix, avatar_url
from management.db.session import get_db
from management.identity.models import User
from management.identity.service import display_name_or_local_part
from management.notifications.service import notify_project_members
from management.projects.models import ReportApproval, ReportComment
from management.workspace import studies

router = APIRouter(prefix="/{project_id}/research", tags=["report feedback"])
Study = Annotated[str, Query(max_length=64, description="A study's ``id``")]
Line = Annotated[str, Query(max_length=64, description="The ``id`` of one of its ``lines``")]


class CommentIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    body: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]


class CommentItem(BaseModel):
    id: str
    study_id: str
    author_user_id: str
    author_name: str
    author_avatar_url: str | None
    body: str
    created_at: datetime
    edited_at: datetime | None


class ApprovalItem(BaseModel):
    study_id: str
    line_id: str
    approved_by_user_id: str
    approved_by_name: str
    approved_at: datetime
    current: bool = Field(description="False when a stage of the report changed since.")


def _comment(row: ReportComment, author: User, prefix: str) -> CommentItem:
    return CommentItem(
        id=str(row.id),
        study_id=row.study_id,
        author_user_id=str(row.author_user_id),
        author_name=display_name_or_local_part(author.display_name, author.email),
        author_avatar_url=avatar_url(prefix, author.id, author.avatar_storage_key),
        body=row.body,
        created_at=row.created_at,
        edited_at=row.edited_at,
    )


def fingerprint(runs: dict[str, dict[str, Any] | None]) -> str:
    """The Runs a report is made from, and how each ended."""
    said = {
        stage: run and [run["id"], run["status"], str(run["finished_at"])]
        for stage, run in runs.items()
    }
    return hashlib.sha256(json.dumps(said, sort_keys=True).encode()).hexdigest()


async def _study(db: AsyncSession, project_id: UUID, study_id: str) -> dict[str, Any]:
    found = (await studies.studies_of(db, project_id))["studies"]
    study = next((s for s in found if s["id"] == study_id), None)
    if study is None:
        raise APIError(404, "NOT_FOUND", "This study is not in the project")
    return study


def _audit(db, request: Request, principal: Principal, project_id: UUID, action: str, row) -> None:
    record_audit(
        db,
        actor_user_id=principal.user.id,
        action=action,
        resource_type="project",
        resource_id=project_id,
        project_id=project_id,
        request_id=getattr(request.state, "request_id", None),
        details={"study_id": row.study_id},
    )


@router.get("/comments", response_model=ApiResponse[list[CommentItem]])
async def list_comments(
    project_id: UUID,
    study: Study,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
    prefix: str = Depends(api_prefix),
) -> ApiResponse[list[CommentItem]]:
    """The comments on the report of one study, the oldest first."""
    await require_project_access(db, principal, project_id)
    rows = await db.execute(
        select(ReportComment, User)
        .join(User, User.id == ReportComment.author_user_id)
        .where(ReportComment.project_id == project_id, ReportComment.study_id == study)
        .order_by(ReportComment.created_at, ReportComment.id)
    )
    return ok([_comment(row, author, prefix) for row, author in rows.all()])


@router.post("/comments", response_model=ApiResponse[CommentItem], status_code=201)
async def add_comment(
    project_id: UUID,
    study: Study,
    body: CommentIn,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
    prefix: str = Depends(api_prefix),
) -> ApiResponse[CommentItem]:
    """Comment on the report of a study. The other members of the project are told."""
    project, _ = await require_project_access(db, principal, project_id, contribute=True)
    ensure_writable_project(project)
    await _study(db, project_id, study)
    row = ReportComment(
        project_id=project_id, study_id=study, author_user_id=principal.user.id, body=body.body
    )
    db.add(row)
    await db.flush()
    _audit(db, request, principal, project_id, "report.commented", row)
    await notify_project_members(
        db,
        project_id,
        "run_commented",
        actor_user_id=principal.user.id,
        exclude_user_id=principal.user.id,
        subject_id=study,
    )
    return ok(_comment(row, principal.user, prefix), "Comment added")


async def _own_comment(db: AsyncSession, project_id: UUID, comment_id: UUID) -> ReportComment:
    row = await db.get(ReportComment, comment_id, with_for_update=True)
    if row is None or row.project_id != project_id:
        raise APIError(404, "NOT_FOUND", "Comment was not found")
    return row


@router.patch("/comments/{comment_id}", response_model=ApiResponse[CommentItem])
async def edit_comment(
    project_id: UUID,
    comment_id: UUID,
    body: CommentIn,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
    prefix: str = Depends(api_prefix),
) -> ApiResponse[CommentItem]:
    """Its author changes the words of a comment."""
    project, _ = await require_project_access(db, principal, project_id, contribute=True)
    ensure_writable_project(project)
    row = await _own_comment(db, project_id, comment_id)
    if row.author_user_id != principal.user.id:
        raise APIError(403, "NOT_YOUR_COMMENT", "Only its author can edit a comment")
    if row.body != body.body:
        row.body, row.edited_at = body.body, datetime.now(UTC)
        await db.flush()
    return ok(_comment(row, principal.user, prefix), "Comment saved")


@router.delete("/comments/{comment_id}", response_model=ApiResponse[None])
async def delete_comment(
    project_id: UUID,
    comment_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[None]:
    """Its author, or a Project Manager, removes a comment."""
    project, membership = await require_project_access(db, principal, project_id, contribute=True)
    ensure_writable_project(project)
    row = await _own_comment(db, project_id, comment_id)
    if row.author_user_id != principal.user.id and membership.role_code != ProjectRole.MANAGER:
        raise APIError(
            403, "NOT_YOUR_COMMENT", "Only its author or a Project Manager can delete a comment"
        )
    _audit(db, request, principal, project_id, "report.comment_deleted", row)
    await db.delete(row)
    return ok(None, "Comment deleted")


@router.get("/approvals", response_model=ApiResponse[list[ApprovalItem]])
async def list_approvals(
    project_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[ApprovalItem]]:
    """The approvals that stand in the project, at most one for each line of a study."""
    await require_project_access(db, principal, project_id)
    rows = (
        await db.execute(
            select(ReportApproval, User)
            .join(User, User.id == ReportApproval.approved_by_user_id)
            .where(ReportApproval.project_id == project_id, ReportApproval.withdrawn_at.is_(None))
            .order_by(ReportApproval.approved_at.desc())
        )
    ).all()
    if not rows:
        return ok([])
    by_id = {s["id"]: s for s in (await studies.studies_of(db, project_id))["studies"]}
    items = []
    for row, person in rows:
        study = by_id.get(row.study_id)
        runs = studies.runs_in(study, row.line_id) if study else None
        if runs is not None:
            items.append(_approval(row, person, fingerprint(runs) == row.fingerprint))
    return ok(items)


def _approval(row: ReportApproval, person: User, current: bool) -> ApprovalItem:
    return ApprovalItem(
        study_id=row.study_id,
        line_id=row.line_id,
        approved_by_user_id=str(row.approved_by_user_id),
        approved_by_name=display_name_or_local_part(person.display_name, person.email),
        approved_at=row.approved_at,
        current=current,
    )


async def _standing(
    db: AsyncSession, project_id: UUID, study_id: str, line_id: str
) -> ReportApproval | None:
    return await db.scalar(
        select(ReportApproval).where(
            ReportApproval.project_id == project_id,
            ReportApproval.study_id == study_id,
            ReportApproval.line_id == line_id,
            ReportApproval.withdrawn_at.is_(None),
        )
    )


@router.put("/approval", response_model=ApiResponse[ApprovalItem])
async def approve_report(
    project_id: UUID,
    study: Study,
    line: Line,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[ApprovalItem]:
    """A Project Manager marks the report as the final one. It can be given again after the
    report changed; the earlier one is then replaced."""
    await lock_project_scope(db, project_id)
    project, _ = await require_project_access(db, principal, project_id, manage=True, lock=True)
    ensure_writable_project(project)
    runs = studies.runs_in(await _study(db, project_id, study), line)
    if runs is None:
        raise APIError(404, "NOT_FOUND", "This study has no such result")
    execution = runs["execution"]
    if execution is None or execution["status"] != "completed":
        raise APIError(
            409,
            "REPORT_NOT_FINISHED",
            "The report is not finished: approve it once its Execution run is completed",
        )
    now = fingerprint(runs)
    row = await _standing(db, project_id, study, line)
    if row is not None and row.fingerprint == now:
        person = await db.get(User, row.approved_by_user_id)
        return ok(_approval(row, person, True), "Report approved")
    if row is not None:
        row.withdrawn_at = datetime.now(UTC)
        await db.flush()
    row = ReportApproval(
        project_id=project_id,
        study_id=study,
        line_id=line,
        fingerprint=now,
        approved_by_user_id=principal.user.id,
    )
    db.add(row)
    await db.flush()
    _audit(db, request, principal, project_id, "report.approved", row)
    return ok(_approval(row, principal.user, True), "Report approved")


@router.delete("/approval", response_model=ApiResponse[None])
async def withdraw_approval(
    project_id: UUID,
    study: Study,
    line: Line,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[None]:
    """A Project Manager takes the approval of a report back."""
    await lock_project_scope(db, project_id)
    project, _ = await require_project_access(db, principal, project_id, manage=True, lock=True)
    ensure_writable_project(project)
    row = await _standing(db, project_id, study, line)
    if row is None:
        raise APIError(404, "NOT_FOUND", "This report is not approved")
    row.withdrawn_at = datetime.now(UTC)
    _audit(db, request, principal, project_id, "report.approval_withdrawn", row)
    return ok(None, "Approval withdrawn")
