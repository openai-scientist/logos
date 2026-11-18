import io
import json
import zipfile
from datetime import UTC, datetime
from typing import Any, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, Query
from fastapi.responses import Response
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.service import require_project_access
from management.core.errors import APIError
from management.core.responses import ApiResponse, ErrorResponse, ok
from management.core.sessions import Principal, require_active_principal
from management.db.session import get_db
from management.infra.file_store import FileStore, attachment_headers, get_file_store, safe_filename
from management.research.models import ResearchRun, RunArtifact, StageDecision, StageRun
from management.research.package import (
    OBJECT_ROLES,
    RECORDS,
    STORY,
    figure_files,
    manifest,
    references_bib,
    report_html,
    report_md,
)
from management.research.service import get_run

router = APIRouter(prefix="/projects/{project_id}/runs/{run_id}/research-package", tags=["runs"])

NOT_FOUND = {404: {"model": ErrorResponse, "description": "The run or its package was not found"}}
EXECUTION_STAGE = "execution"
#: The only kinds of file a package holds: computed results and words. A table of rows is never
#: one of them, whatever a stage stored under the run.
MEMBER_SUFFIXES = (".json", ".md")
REPORT_SCHEMAS = (RECORDS, STORY)


class ResearchPackage(BaseModel):
    """The manifest of the research package; its keys are those of ``package.manifest``."""

    schema_id: str = Field(alias="schema")
    package_hash: str
    pinned: dict[str, Any]
    files: list[dict[str, Any]]
    inputs: list[dict[str, Any]]
    summary: list[dict[str, Any]]
    decisions: list[dict[str, Any]]
    open_questions: list[dict[str, Any]]
    generated_at: str | None = None


def member_path(artifact: RunArtifact) -> str:
    if artifact.schema_id in OBJECT_ROLES:
        return f"objects/{artifact.schema_id.replace('/', '.')}.json"
    return f"files/{safe_filename(artifact.filename, 'file')}"


async def _newest_accepted(
    db: AsyncSession, run: ResearchRun
) -> list[tuple[RunArtifact, StageRun]]:
    rows = (
        await db.execute(
            select(RunArtifact, StageRun)
            .join(StageRun, StageRun.id == RunArtifact.stage_run_id)
            .where(RunArtifact.run_id == run.id, StageRun.status == "ACCEPTED")
            .order_by(
                StageRun.iteration, StageRun.created_at, RunArtifact.version, RunArtifact.created_at
            )
        )
    ).all()
    return [(artifact, stage) for artifact, stage in rows]


async def build_package(
    db: AsyncSession, store: FileStore, run: ResearchRun
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, bytes]]:
    """The objects, the file rows and the bytes of every member of the run's package.

    The members are the newest accepted object of each schema and the report files of the
    accepted Execution stage; nothing else of the run, and never a dataset."""
    found = await _newest_accepted(db, run)
    execution = [s for _, s in found if s.stage_key == EXECUTION_STAGE]
    if not execution:
        raise APIError(
            404, "NOT_FOUND", "The research package is not there: Execution is not accepted"
        )
    last_execution = execution[-1].id
    chosen: dict[str, RunArtifact] = {}
    for artifact, stage in found:
        if artifact.schema_id in OBJECT_ROLES:
            chosen[artifact.schema_id] = artifact
        elif stage.id == last_execution and (
            artifact.schema_id in REPORT_SCHEMAS or artifact.filename.endswith(".md")
        ):
            chosen[artifact.filename] = artifact
    members = {
        member_path(a): a
        for a in chosen.values()
        if a.filename.endswith(MEMBER_SUFFIXES) and await store.exists(a.storage_key)
    }
    # End the transaction now so reading the files does not hold a database connection.
    await db.commit()
    blobs: dict[str, bytes] = {}
    for path, artifact in members.items():
        blobs[path] = b"".join([chunk async for chunk in store.open(artifact.storage_key)])
    objects = {
        a.schema_id: json.loads(blobs[path])
        for path, a in members.items()
        if a.schema_id in OBJECT_ROLES
    }
    files = [
        {
            "path": path,
            "schema": a.schema_id,
            "sha256": a.sha256,
            "size_bytes": a.size_bytes,
            "media_type": a.content_type,
        }
        for path, a in members.items()
    ]
    return objects, files, blobs


def _answer_words(payload: dict[str, Any]) -> str | None:
    """What an answer said: its text or chosen option, then the word it gave each named field."""
    said = payload.get("text") or payload.get("option_id") or payload.get("note")
    params = payload.get("params")
    given = (
        [f"{k}={v.strip()}" for k, v in params.items() if isinstance(v, str) and v.strip()]
        if isinstance(params, dict)
        else []
    )
    parts = [said.strip()] if isinstance(said, str) and said.strip() else []
    return ", ".join([*parts, *given]) or None


async def run_answers(db: AsyncSession, run: ResearchRun) -> list[dict[str, Any]]:
    """The decisions and answers given on the run's stages, oldest first, as plain rows for the
    report's table of who decided what. The Platform records who gave each (the researcher, the AI
    PI or the system) and nothing finer."""
    rows = (
        await db.execute(
            select(StageDecision, StageRun)
            .join(StageRun, StageRun.id == StageDecision.stage_run_id)
            .where(StageRun.research_run_id == run.id, StageDecision.status == "applied")
            .order_by(StageDecision.decided_at)
        )
    ).all()
    return [
        {
            "stage": stage.stage_key,
            "action": decision.action,
            "actor": decision.actor,
            "at": decision.decided_at.isoformat() if decision.decided_at else None,
            "topic": (decision.payload or {}).get("topic"),
            "question": (decision.payload or {}).get("question"),
            "answer": _answer_words(decision.payload or {}),
            "reason": decision.reason,
        }
        for decision, stage in rows
    ]


async def _built(
    db: AsyncSession, store: FileStore, project_id: UUID, run_id: UUID, principal: Principal
):
    await require_project_access(db, principal, project_id)
    run = await get_run(db, project_id, run_id)
    objects, files, blobs = await build_package(db, store, run)
    return objects, manifest(objects, files), blobs, await run_answers(db, run)


@router.get(
    "",
    response_model=ApiResponse[ResearchPackage],
    summary="The manifest of a run's research package",
    description="Built on request from the accepted artifacts of the run: the same artifacts give "
    "the same package_hash.",
    responses=NOT_FOUND,
)
async def get_package(
    project_id: UUID,
    run_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db),
    store: FileStore = Depends(get_file_store),
) -> ApiResponse[ResearchPackage]:
    _, built, _, _ = await _built(db, store, project_id, run_id, principal)
    return ok(ResearchPackage.model_validate(built))


@router.get(
    "/report",
    summary="The report of a run's research package, as Markdown or as one HTML page",
    description="Markdown by default; `format=html` returns one self-contained page with the "
    "figures inline.",
    response_class=Response,
    responses={200: {"content": {"text/markdown": {}, "text/html": {}}}, **NOT_FOUND},
)
async def get_report(
    project_id: UUID,
    run_id: UUID,
    report_format: Literal["markdown", "html"] = Query("markdown", alias="format"),
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db),
    store: FileStore = Depends(get_file_store),
) -> Response:
    objects, built, _, answers = await _built(db, store, project_id, run_id, principal)
    if report_format == "html":
        return Response(report_html(objects, built, answers), media_type="text/html; charset=utf-8")
    return Response(report_md(objects, built, answers), media_type="text/markdown; charset=utf-8")


@router.get(
    "/export",
    summary="Download a run's research package as a zip",
    description="The manifest, the report as Markdown and as HTML, its figures, the references "
    "and the member files. No dataset file.",
    response_class=Response,
    responses={200: {"content": {"application/zip": {}}}, **NOT_FOUND},
)
async def export_package(
    project_id: UUID,
    run_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db),
    store: FileStore = Depends(get_file_store),
) -> Response:
    objects, built, blobs, answers = await _built(db, store, project_id, run_id, principal)
    stamped = {**built, "generated_at": datetime.now(UTC).isoformat()}
    spool = io.BytesIO()
    with zipfile.ZipFile(spool, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("research_package.json", json.dumps(stamped, ensure_ascii=False, indent=2))
        archive.writestr("research_report.md", report_md(objects, built, answers))
        archive.writestr("report.html", report_html(objects, built, answers))
        archive.writestr("references.bib", references_bib(objects))
        for path, drawing in sorted(figure_files(objects, built, answers).items()):
            archive.writestr(path, drawing)
        for path, body in sorted(blobs.items()):
            archive.writestr(path, body)
    body = spool.getvalue()
    return Response(
        body,
        media_type="application/zip",
        headers={
            **attachment_headers(f"research-package-{built['package_hash'][:12]}.zip"),
            "Content-Length": str(len(body)),
        },
    )
