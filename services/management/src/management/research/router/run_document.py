"""The paper of a writing run as the researcher edits it.

Version 0 is the paper the engine delivered (its artifacts); each save is a new version, made from
the latest one, with each sentence saying who wrote it and, once changed, who changed it, when and
what it said before. A change is checked again by the engine on the rules its stage holds the
paper to: the check says where a rule breaks and never refuses the change."""

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.service import ensure_writable_project, require_project_access
from management.core.errors import APIError
from management.core.responses import ApiResponse, ok
from management.core.sessions import Principal, require_active_csrf, require_active_principal
from management.db.session import get_db
from management.research.engines.client import EngineRejected, EngineUnavailable
from management.research.models import StageRun, WritingDocumentVersion
from management.research.schemas.runs import RUN_ERRORS
from management.research.service import get_run
from management.research.stage_runs import append_run_event

router = APIRouter(prefix="/projects/{project_id}/runs/{run_id}/document", tags=["run document"])

WRITING = "writing"


class Edited(BaseModel):
    model_config = ConfigDict(extra="forbid")

    by: Literal["user"] = "user"
    at: datetime
    user_id: str | None = None
    #: The sentence as it was first written, and by whom.
    from_text: str = Field(max_length=4000)
    from_origin: Literal["model", "code", "author", "user"]


class DocSentence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=4000)
    role: str = Field(default="", max_length=40)
    origin: Literal["model", "code", "author", "user"]
    check: str = Field(default="pending", max_length=20)
    statements: list[str] = Field(default_factory=list, max_length=40)
    edited: Edited | None = None


class DocParagraph(BaseModel):
    model_config = ConfigDict(extra="forbid")

    paragraph_id: str = Field(min_length=1, max_length=80)
    sentences: list[DocSentence] = Field(max_length=60)


class DocSection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    section_id: str = Field(min_length=1, max_length=60)
    heading: str = Field(max_length=200)
    paragraphs: list[DocParagraph] = Field(max_length=120)


class DocPaper(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(max_length=400)
    abstract: str = Field(max_length=8000)
    keywords: list[str] = Field(default_factory=list, max_length=12)
    sections: list[DocSection] = Field(max_length=30)
    back_matter: list[DocSection] = Field(default_factory=list, max_length=20)


class Change(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal[
        "sentence_edited",
        "sentence_added",
        "sentence_removed",
        "paragraph_added",
        "paragraph_removed",
        "paragraph_moved",
        "section_moved",
        "heading_edited",
        "front_edited",
    ]
    where: str = Field(max_length=200)
    note: str = Field(default="", max_length=400)


class SaveIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    base_n: int = Field(ge=0, description="The version the change was made from.")
    paper: DocPaper
    changes: list[Change] = Field(default_factory=list, max_length=500)


class CheckIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    #: The sections a change touched, each scored on the rules of its stage.
    sections: list[DocSection] = Field(default_factory=list, max_length=30)
    #: Every section of the body handed over, in the order it stands, when the order is to be
    #: checked (a section or paragraph was moved); and every section's id there, those not
    #: written yet included.
    paper: list[DocSection] = Field(default_factory=list, max_length=30)
    order: list[str] = Field(default_factory=list, max_length=40)

    @model_validator(mode="after")
    def _something(self) -> "CheckIn":
        if not self.sections and not self.paper:
            raise ValueError("send the sections to check, or the paper whose order to check")
        return self


class VersionItem(BaseModel):
    n: int
    base_n: int
    restored_from: int | None
    changes: list[dict[str, Any]]
    user_id: str | None
    created_at: datetime


class VersionOut(VersionItem):
    paper: dict[str, Any]


def _item(v: WritingDocumentVersion) -> VersionItem:
    return VersionItem(
        n=v.n,
        base_n=v.base_n,
        restored_from=v.restored_from,
        changes=v.changes,
        user_id=str(v.user_id) if v.user_id else None,
        created_at=v.created_at,
    )


def _out(v: WritingDocumentVersion) -> VersionOut:
    return VersionOut(**_item(v).model_dump(), paper=v.paper)


async def _latest(db: AsyncSession, run_id: UUID) -> WritingDocumentVersion | None:
    return await db.scalar(
        select(WritingDocumentVersion)
        .where(WritingDocumentVersion.run_id == run_id)
        .order_by(WritingDocumentVersion.n.desc())
        .limit(1)
    )


async def _writing_stage(db: AsyncSession, run_id: UUID) -> StageRun:
    stage = await db.scalar(
        select(StageRun)
        .where(
            StageRun.research_run_id == run_id,
            StageRun.engine_key == WRITING,
            StageRun.engine_run_id.is_not(None),
        )
        .order_by(StageRun.created_at.desc())
        .limit(1)
    )
    if stage is None:
        raise APIError(404, "DOCUMENT_NOT_FOUND", "This run has no written paper")
    return stage


async def _save(
    db: AsyncSession,
    principal: Principal,
    project_id: UUID,
    run_id: UUID,
    base_n: int,
    paper: dict[str, Any],
    changes: list[dict[str, Any]],
    restored_from: int | None = None,
) -> WritingDocumentVersion:
    project, _ = await require_project_access(db, principal, project_id, contribute=True)
    ensure_writable_project(project)
    run = await get_run(db, project_id, run_id, lock=True)  # one save of a run at a time
    stage = await _writing_stage(db, run.id)
    latest = await _latest(db, run.id)
    n = latest.n if latest else 0
    if base_n != n:
        raise APIError(
            409,
            "DOCUMENT_CHANGED",
            f"The paper was saved since version {base_n}; it is at version {n} now",
            reason="stale_base",
        )
    version = WritingDocumentVersion(
        run_id=run.id,
        n=n + 1,
        base_n=base_n,
        paper=paper,
        changes=changes,
        restored_from=restored_from,
        user_id=principal.user.id,
    )
    db.add(version)
    await db.flush()
    append_run_event(
        db,
        run,
        stage,
        "writing.document_saved",
        {"n": version.n, "changes": len(changes), "restored_from": restored_from},
        actor="user",
        summary=(
            f"Paper restored to version {restored_from}"
            if restored_from is not None
            else f"Paper saved: version {version.n}, {len(changes)} change(s)"
        ),
    )
    return version


@router.get(
    "",
    response_model=ApiResponse[VersionOut | None],
    summary="The paper as last saved",
    description="The latest saved version, or null while the paper is as the engine wrote it.",
    responses=RUN_ERRORS,
)
async def get_document(
    project_id: UUID,
    run_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db),
):
    await require_project_access(db, principal, project_id)
    run = await get_run(db, project_id, run_id)
    latest = await _latest(db, run.id)
    return ok(_out(latest) if latest else None)


@router.get(
    "/versions",
    response_model=ApiResponse[list[VersionItem]],
    summary="The saved versions of the paper, newest first",
    responses=RUN_ERRORS,
)
async def list_versions(
    project_id: UUID,
    run_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db),
):
    await require_project_access(db, principal, project_id)
    run = await get_run(db, project_id, run_id)
    rows = await db.scalars(
        select(WritingDocumentVersion)
        .where(WritingDocumentVersion.run_id == run.id)
        .order_by(WritingDocumentVersion.n.desc())
    )
    return ok([_item(v) for v in rows])


@router.get(
    "/versions/{n}",
    response_model=ApiResponse[VersionOut],
    summary="One saved version of the paper",
    responses=RUN_ERRORS,
)
async def get_version(
    project_id: UUID,
    run_id: UUID,
    n: int,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db),
):
    await require_project_access(db, principal, project_id)
    run = await get_run(db, project_id, run_id)
    v = await db.scalar(
        select(WritingDocumentVersion).where(
            WritingDocumentVersion.run_id == run.id, WritingDocumentVersion.n == n
        )
    )
    if v is None:
        raise APIError(404, "VERSION_NOT_FOUND", f"No version {n} of this paper")
    return ok(_out(v))


@router.post(
    "/versions",
    response_model=ApiResponse[VersionOut],
    status_code=201,
    summary="Save the paper as edited",
    description=(
        "Saves a new version made from `base_n`. Answers 409 DOCUMENT_CHANGED when the paper was "
        "saved since then: read the latest version and apply the change to it."
    ),
    responses=RUN_ERRORS,
)
async def save_version(
    project_id: UUID,
    run_id: UUID,
    body: SaveIn,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db),
):
    version = await _save(
        db,
        principal,
        project_id,
        run_id,
        body.base_n,
        body.paper.model_dump(mode="json", exclude_none=True),
        [c.model_dump(mode="json") for c in body.changes],
    )
    return ok(_out(version), "Paper saved")


@router.post(
    "/versions/{n}/restore",
    response_model=ApiResponse[VersionOut],
    status_code=201,
    summary="Restore an earlier version of the paper",
    description="Saves the paper of version `n` as a new version; no version is deleted.",
    responses=RUN_ERRORS,
)
async def restore_version(
    project_id: UUID,
    run_id: UUID,
    n: int,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db),
):
    await require_project_access(db, principal, project_id)
    run = await get_run(db, project_id, run_id)
    old = await db.scalar(
        select(WritingDocumentVersion).where(
            WritingDocumentVersion.run_id == run.id, WritingDocumentVersion.n == n
        )
    )
    if old is None:
        raise APIError(404, "VERSION_NOT_FOUND", f"No version {n} of this paper")
    latest = await db.scalar(
        select(func.max(WritingDocumentVersion.n)).where(WritingDocumentVersion.run_id == run.id)
    )
    version = await _save(
        db, principal, project_id, run_id, latest or 0, old.paper, [], restored_from=n
    )
    return ok(_out(version), "Paper restored")


@router.post(
    "/check",
    summary="Check sections of the paper as edited",
    description=(
        "The engine scores each section sent on the rules its stage held it to and answers, by "
        "section, each rule that fails, where and why. Nothing is saved."
    ),
    responses=RUN_ERRORS,
)
async def check_sections(
    project_id: UUID,
    run_id: UUID,
    body: CheckIn,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db),
):
    # The check spends the engine's time on a change: only someone who may make it asks for one.
    project, _ = await require_project_access(db, principal, project_id, contribute=True)
    ensure_writable_project(project)
    run = await get_run(db, project_id, run_id)
    stage = await _writing_stage(db, run.id)
    engine_run_id = stage.engine_run_id or ""
    try:
        found = await request.app.state.engines.get(WRITING).tool(
            engine_run_id, "check_document", body.model_dump(mode="json", exclude_none=True)
        )
    except EngineUnavailable:
        raise APIError(503, "ENGINE_UNAVAILABLE", "Engine could not be reached") from None
    except EngineRejected as exc:
        raise APIError(
            502 if exc.status_code >= 500 else 409,
            exc.code,
            exc.detail or "The engine could not check the paper",
        ) from None
    return ok(found)


class PrintIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    texts: list[str] = Field(max_length=2000)


@router.post(
    "/print",
    summary="The paper's words as the printed paper sets them",
    description=(
        "The writing engine sets each text as the paper prints it (one spelling, the running case "
        "of each term, counts in the paper's number style) and gives the line the draft opens "
        "with. Nothing is saved or changed."
    ),
    responses=RUN_ERRORS,
)
async def print_view(
    project_id: UUID,
    run_id: UUID,
    body: PrintIn,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db),
):
    await require_project_access(db, principal, project_id)
    run = await get_run(db, project_id, run_id)
    stage = await _writing_stage(db, run.id)
    try:
        shown = await request.app.state.engines.get(WRITING).tool(
            stage.engine_run_id or "", "print_view", body.model_dump(mode="json")
        )
    except EngineUnavailable:
        raise APIError(503, "ENGINE_UNAVAILABLE", "Engine could not be reached") from None
    except EngineRejected as exc:
        raise APIError(
            502 if exc.status_code >= 500 else 409,
            exc.code,
            exc.detail or "The engine could not set the paper",
        ) from None
    return ok(shown)
