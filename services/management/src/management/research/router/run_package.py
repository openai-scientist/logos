import asyncio
import io
import json
import zipfile
from datetime import UTC, datetime
from typing import Any, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import Response
from logos_contract.handoff_decisions import ANSWER_SELECTED, COLUMN_TIME, Decision
from logos_contract.handoff_finding import ResearchFinding, order_words, with_selection
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.service import lock_project_scope, require_project_access
from management.audit.service import record_audit
from management.core.errors import APIError
from management.core.responses import ApiResponse, ErrorResponse, ok
from management.core.sessions import Principal, require_active_csrf, require_active_principal
from management.datasets.governance import ensure_versions_allowed
from management.db.session import get_db
from management.infra.file_store import FileStore, attachment_headers, get_file_store
from management.research.case import run_posture
from management.research.models import StageDecision
from management.research.orchestrator import start_manuscript_run
from management.research.package import (
    erp,
    figure_files,
    manifest,
    package_readme,
    references_bib,
    report_html,
    report_md,
    table_files,
)
from management.research.package.common import EXPLORATORY_LABEL
from management.research.package.finding import (
    asked_columns,
    findings_of,
    hypothesis_exposure,
    selects_under,
)
from management.research.package.stories import (
    export_files,
    figure_file,
    present,
    table_file,
)
from management.research.package.stories import report_html as story_html
from management.research.package_build import (
    EXECUTION_STAGE,
    answered,
    build_package,
    ensure_labelled,
    erp_run,
    newest_accepted,
    package_now,
    seal_is_open,
    stage_stories,
    stated_limits,
)
from management.research.platform_settings import load_platform_settings
from management.research.project_budget import ensure_can_start_run, ensure_within_budget
from management.research.project_record import record_premise
from management.research.schemas.erp import ErpFull, ErpOverview
from management.research.schemas.runs import RUN_ERRORS
from management.research.schemas.stories import RunStories, StageStoryView, StoryStepView
from management.research.service import get_run
from management.research.translation import translate

router = APIRouter(prefix="/projects/{project_id}/runs/{run_id}/research-package", tags=["runs"])

NOT_FOUND = {404: {"model": ErrorResponse, "description": "The run or its package was not found"}}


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
    stated_limits: list[dict[str, Any]] = Field(
        default_factory=list,
        description="The limits each accepted stage stated for itself: stage, item, label, reason.",
    )
    run_mode: Literal["exploratory", "confirmatory"] | None = Field(
        default=None,
        description="exploratory unless the case is a test or a compare, or the PI's charter "
        "says confirmatory.",
    )
    label: str | None = Field(
        default=None,
        description="Set on a package of an exploratory run; every summary row carries it too.",
    )
    generated_at: str | None = None


async def _built(
    db: AsyncSession, store: FileStore, project_id: UUID, run_id: UUID, principal: Principal
):
    await require_project_access(db, principal, project_id)
    run = await get_run(db, project_id, run_id)
    await ensure_versions_allowed(
        db, project_id, (run.dataset_version_id, run.validation_dataset_version_id)
    )
    return await package_now(db, store, run)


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
    db: AsyncSession = Depends(get_db, scope="function"),
    store: FileStore = Depends(get_file_store),
) -> ApiResponse[ResearchPackage]:
    _, built, _, _ = await _built(db, store, project_id, run_id, principal)
    return ok(ResearchPackage.model_validate(built))


@router.get(
    "/report",
    summary="The report of a run's research package, as Markdown or as one HTML page",
    description="Markdown by default; `format=html` returns one self-contained page with the "
    "figures inline. The Markdown of a run whose project is read in Vietnamese comes in "
    "Vietnamese where every number is kept; `original=true` returns it as built.",
    response_class=Response,
    responses={200: {"content": {"text/markdown": {}, "text/html": {}}}, **NOT_FOUND},
)
async def get_report(
    project_id: UUID,
    run_id: UUID,
    request: Request,
    report_format: Literal["markdown", "html"] = Query("markdown", alias="format"),
    original: bool = Query(False, description="The report as built, never translated."),
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
    store: FileStore = Depends(get_file_store),
) -> Response:
    objects, built, _, said = await _built(db, store, project_id, run_id, principal)
    run = await get_run(db, project_id, run_id)
    if report_format == "html":
        return Response(
            report_html(objects, built, **said, case=run.research_case),
            media_type="text/html; charset=utf-8",
        )
    text = report_md(objects, built, **said, case=run.research_case)
    if not original:
        text = await translate(db, request.app.state, run, text)
    return Response(text, media_type="text/markdown; charset=utf-8")


@router.get(
    "/export",
    summary="Download a run's research package as a zip",
    description="The manifest, the report as Markdown and as HTML, its figures, the references, "
    "the results and checks as CSV, the exploration record, the reporting checklist, the second "
    "computation as source, a README and the member files. No dataset file.",
    response_class=Response,
    responses={200: {"content": {"application/zip": {}}}, **NOT_FOUND},
)
async def export_package(
    project_id: UUID,
    run_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
    store: FileStore = Depends(get_file_store),
) -> Response:
    objects, built, blobs, said = await _built(db, store, project_id, run_id, principal)
    ensure_labelled(objects, built, said)
    case = (await get_run(db, project_id, run_id)).research_case
    stamped = {**built, "generated_at": datetime.now(UTC).isoformat()}
    record_audit(
        db,
        actor_user_id=principal.user.id,
        action="data.delivered",
        resource_type="research_run",
        resource_id=run_id,
        project_id=project_id,
        details={"what": "research_package", "package_hash": built["package_hash"]},
    )
    spool = io.BytesIO()
    with zipfile.ZipFile(spool, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("research_package.json", json.dumps(stamped, ensure_ascii=False, indent=2))
        archive.writestr("research_report.md", report_md(objects, built, **said, case=case))
        archive.writestr("report.html", report_html(objects, built, **said, case=case))
        archive.writestr("references.bib", references_bib(objects))
        for path, drawing in sorted(figure_files(objects, built, **said).items()):
            archive.writestr(path, drawing)
        for path, text in sorted(table_files(objects).items()):
            archive.writestr(path, text)
        for path, body in sorted(blobs.items()):
            archive.writestr(path, body)
        archive.writestr("README.md", package_readme(archive.namelist()))
    body = spool.getvalue()
    return Response(
        body,
        media_type="application/zip",
        headers={
            **attachment_headers(f"research-package-{built['package_hash'][:12]}.zip"),
            "Content-Length": str(len(body)),
        },
    )


async def _stories(
    db: AsyncSession, store: FileStore, project_id: UUID, run_id: UUID, principal: Principal
) -> dict[str, dict[str, Any]]:
    """The story of each accepted stage of the run, laid out; a run needs no Execution for the
    stories of its earlier stages."""
    await require_project_access(db, principal, project_id)
    run = await get_run(db, project_id, run_id)
    await ensure_versions_allowed(
        db, project_id, (run.dataset_version_id, run.validation_dataset_version_id)
    )
    label = EXPLORATORY_LABEL if run_posture(run) == "exploratory" else None
    found = await stage_stories(db, store, run)
    # drawing takes seconds: off the event loop, like every route below that draws
    return await asyncio.to_thread(
        lambda: {stage: present(stage, raw, label) for stage, raw in found.items()}
    )


async def _story(
    db: AsyncSession,
    store: FileStore,
    project_id: UUID,
    run_id: UUID,
    principal: Principal,
    stage: str,
) -> dict[str, Any]:
    views = await _stories(db, store, project_id, run_id, principal)
    if stage not in views:
        raise APIError(404, "NOT_FOUND", "No accepted story of this stage is there")
    return views[stage]


def _file(body: bytes, filename: str) -> Response:
    media = {"svg": "image/svg+xml", "png": "image/png", "csv": "text/csv; charset=utf-8"}
    return Response(
        body,
        media_type=media[filename.rpartition(".")[2]],
        headers=attachment_headers(filename),
    )


@router.get(
    "/stories",
    response_model=ApiResponse[RunStories],
    summary="The steps each accepted stage of a run has a story of",
    description="Built on request from the accepted artifacts of the run; a stage not yet "
    "accepted is not listed.",
    responses=NOT_FOUND,
)
async def get_stories(
    project_id: UUID,
    run_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
    store: FileStore = Depends(get_file_store),
) -> ApiResponse[RunStories]:
    views = await _stories(db, store, project_id, run_id, principal)
    stages = [
        {
            **view,
            "steps": [
                {
                    "key": step["key"],
                    "title": step["title"],
                    **{
                        name: len(step[name])
                        for name in ("figures", "tables", "code", "limitations", "decisions")
                    },
                }
                for step in view["steps"]
            ],
        }
        for view in views.values()
    ]
    return ok(RunStories.model_validate({"stages": stages}))


@router.get(
    "/stories/{stage}",
    response_model=ApiResponse[StageStoryView],
    summary="The report of one stage as structured data",
    description="Every step with its figures (and the rows each is drawn from), tables, code, "
    "limits and decisions. A figure with no drawing says why. 404 when no accepted run of the "
    "stage published a story.",
    responses=NOT_FOUND,
)
async def get_stage_story(
    project_id: UUID,
    run_id: UUID,
    stage: str,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
    store: FileStore = Depends(get_file_store),
) -> ApiResponse[StageStoryView]:
    view = await _story(db, store, project_id, run_id, principal, stage)
    return ok(StageStoryView.model_validate(view))


@router.get(
    "/stories/{stage}/steps/{step}",
    response_model=ApiResponse[StoryStepView],
    summary="The story of one step of a stage",
    responses=NOT_FOUND,
)
async def get_step_story(
    project_id: UUID,
    run_id: UUID,
    stage: str,
    step: str,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
    store: FileStore = Depends(get_file_store),
) -> ApiResponse[StoryStepView]:
    view = await _story(db, store, project_id, run_id, principal, stage)
    found = next((s for s in view["steps"] if s["key"] == step), None)
    if found is None:
        raise APIError(404, "NOT_FOUND", "The story of this stage has no such step")
    return ok(StoryStepView.model_validate(found))


@router.get(
    "/stories/{stage}/figures/{filename}",
    summary="One figure of a stage's story as SVG, PNG or the CSV of its rows",
    response_class=Response,
    responses={
        200: {"content": {"image/svg+xml": {}, "image/png": {}, "text/csv": {}}},
        **NOT_FOUND,
    },
)
async def get_story_figure(
    project_id: UUID,
    run_id: UUID,
    stage: str,
    filename: str,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
    store: FileStore = Depends(get_file_store),
) -> Response:
    view = await _story(db, store, project_id, run_id, principal, stage)
    body = await asyncio.to_thread(figure_file, view, filename)
    if body is None:
        raise APIError(404, "NOT_FOUND", "The story of this stage has no such figure file")
    return _file(body, filename)


@router.get(
    "/stories/{stage}/tables/{filename}",
    summary="One table of a stage's story as CSV",
    response_class=Response,
    responses={200: {"content": {"text/csv": {}}}, **NOT_FOUND},
)
async def get_story_table(
    project_id: UUID,
    run_id: UUID,
    stage: str,
    filename: str,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
    store: FileStore = Depends(get_file_store),
) -> Response:
    view = await _story(db, store, project_id, run_id, principal, stage)
    body = table_file(view, filename)
    if body is None:
        raise APIError(404, "NOT_FOUND", "The story of this stage has no such table")
    return _file(body, filename)


@router.get(
    "/stories/{stage}/report",
    summary="The report of one stage as one HTML page with its figures inline",
    response_class=Response,
    responses={200: {"content": {"text/html": {}}}, **NOT_FOUND},
)
async def get_story_report(
    project_id: UUID,
    run_id: UUID,
    stage: str,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
    store: FileStore = Depends(get_file_store),
) -> Response:
    view = await _story(db, store, project_id, run_id, principal, stage)
    page = await asyncio.to_thread(story_html, view)
    return Response(page, media_type="text/html; charset=utf-8")


@router.get(
    "/stories/{stage}/export",
    summary="Download the report of one stage as a zip",
    description="The report page, each figure as SVG and PNG with the CSV of its rows, each "
    "table as CSV and the code files. No dataset file.",
    response_class=Response,
    responses={200: {"content": {"application/zip": {}}}, **NOT_FOUND},
)
async def export_story(
    project_id: UUID,
    run_id: UUID,
    stage: str,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
    store: FileStore = Depends(get_file_store),
) -> Response:
    view = await _story(db, store, project_id, run_id, principal, stage)
    spool = io.BytesIO()
    with zipfile.ZipFile(spool, "w", zipfile.ZIP_DEFLATED) as archive:
        for path, body in (await asyncio.to_thread(export_files, view)).items():
            archive.writestr(path, body)
    record_audit(
        db,
        actor_user_id=principal.user.id,
        action="data.delivered",
        resource_type="research_run",
        resource_id=run_id,
        project_id=project_id,
        details={"what": "stage_story", "stage": view["stage"]},
    )
    body = spool.getvalue()
    return Response(
        body,
        media_type="application/zip",
        headers={
            **attachment_headers(f"{view['stage']}-report.zip"),
            "Content-Length": str(len(body)),
        },
    )


async def _erp(
    db: AsyncSession, store: FileStore, project_id: UUID, run_id: UUID, principal: Principal
) -> erp.Run:
    await require_project_access(db, principal, project_id)
    run = await get_run(db, project_id, run_id)
    await ensure_versions_allowed(
        db, project_id, (run.dataset_version_id, run.validation_dataset_version_id)
    )
    return await erp_run(db, store, run)


@router.get(
    "/erp",
    response_model=ApiResponse[ErpOverview],
    summary="The research overview of a run's experiment result package",
    description="What opens first: the answer to each hypothesis with execution status, verdict "
    "and claim on separate lines, the key figures, the estimates, the limits that change a claim "
    "and the next work. Built over what the stages have handed over so far: every section that is "
    "missing, stale or under reassessment is named with its reason. 404 before any handoff.",
    responses=NOT_FOUND,
)
async def get_erp(
    project_id: UUID,
    run_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
    store: FileStore = Depends(get_file_store),
) -> ApiResponse[ErpOverview]:
    found = await _erp(db, store, project_id, run_id, principal)
    return ok(ErpOverview.model_validate(await asyncio.to_thread(erp.overview, found)))


@router.get(
    "/erp/full",
    response_model=ApiResponse[ErpFull],
    summary="The full research package of a run as structured data",
    responses=NOT_FOUND,
)
async def get_erp_full(
    project_id: UUID,
    run_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
    store: FileStore = Depends(get_file_store),
) -> ApiResponse[ErpFull]:
    found = await _erp(db, store, project_id, run_id, principal)
    return ok(ErpFull.model_validate(await asyncio.to_thread(erp.full, found)))


@router.get(
    "/erp/report",
    summary="The experiment result package as one HTML page with its figures inline",
    response_class=Response,
    responses={200: {"content": {"text/html": {}}}, **NOT_FOUND},
)
async def get_erp_report(
    project_id: UUID,
    run_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
    store: FileStore = Depends(get_file_store),
) -> Response:
    found = await _erp(db, store, project_id, run_id, principal)
    page = await asyncio.to_thread(lambda: erp.report_html(erp.overview(found), erp.full(found)))
    return Response(page, media_type="text/html; charset=utf-8")


@router.get(
    "/erp/export",
    summary="Download the experiment result package as a zip",
    description="The report page, both levels as data, each figure as SVG, PNG, CSV and its "
    "Vega-Lite specification, the tables and the three kinds of reproducibility. No dataset file.",
    response_class=Response,
    responses={200: {"content": {"application/zip": {}}}, **NOT_FOUND},
)
async def export_erp(
    project_id: UUID,
    run_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
    store: FileStore = Depends(get_file_store),
) -> Response:
    found = await _erp(db, store, project_id, run_id, principal)
    spool = io.BytesIO()
    with zipfile.ZipFile(spool, "w", zipfile.ZIP_DEFLATED) as archive:
        for path, body in (await asyncio.to_thread(erp.export_files, found)).items():
            archive.writestr(path, body)
    record_audit(
        db,
        actor_user_id=principal.user.id,
        action="data.delivered",
        resource_type="research_run",
        resource_id=run_id,
        project_id=project_id,
        details={"what": "experiment_result_package"},
    )
    body = spool.getvalue()
    return Response(
        body,
        media_type="application/zip",
        headers={
            **attachment_headers("experiment-result-package.zip"),
            "Content-Length": str(len(body)),
        },
    )


class ManuscriptIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    package_hash: str = Field(
        min_length=1, description="The package_hash of the package the manuscript is written from."
    )
    token_budget: int | None = Field(
        default=None, gt=0, description="The manuscript run's token budget; the default if unset."
    )


class ManuscriptStarted(BaseModel):
    run_id: UUID
    source_run_id: UUID
    package_hash: str


@router.post(
    "/manuscript",
    response_model=ApiResponse[ManuscriptStarted],
    status_code=201,
    summary="Start a manuscript from a completed run's research package",
    description="Starts a new run of the manuscript pipeline that reads a copy of this package; "
    "the run and its package stay as they are. 409 PACKAGE_CHANGED when package_hash is not the "
    "package's hash now, 403 RUN_OWNER_REQUIRED for anyone but the run's owner.",
    responses={**RUN_ERRORS, **NOT_FOUND},
)
async def start_manuscript(
    project_id: UUID,
    run_id: UUID,
    body: ManuscriptIn,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
    store: FileStore = Depends(get_file_store),
) -> ApiResponse[ManuscriptStarted]:
    await lock_project_scope(db, project_id)
    project, _ = await require_project_access(db, principal, project_id, contribute=True, lock=True)
    if project.status == "completed":
        raise APIError(409, "PROJECT_COMPLETED", "Reopen the project before starting a run")
    run = await get_run(db, project_id, run_id, lock=True)
    if run.created_by_user_id != principal.user.id:
        raise APIError(403, "RUN_OWNER_REQUIRED", "Only the run's owner can ask for a manuscript")
    await ensure_within_budget(db, project_id)
    await ensure_can_start_run(db, principal.user.id)
    platform = await load_platform_settings(db)
    budget = body.token_budget or platform.run_default_token_budget
    if budget > platform.run_max_token_budget:
        raise APIError(
            422,
            "BUDGET_OUT_OF_RANGE",
            f"The budget must be above 0 and at most {platform.run_max_token_budget} tokens",
        )
    said = await answered(db, run)
    objects, files, _ = await build_package(db, store, run, release=False)
    package_hash = manifest(
        objects,
        files,
        run_mode=run_posture(run),
        limits=await stated_limits(db, run),
        open_seal=await seal_is_open(db, run),
        **said,
    )["package_hash"]
    if package_hash != body.package_hash:
        raise APIError(
            409,
            "PACKAGE_CHANGED",
            "The research package changed since you read it: read it again, then ask again.",
        )
    started = await start_manuscript_run(
        db,
        request.app.state,
        project=project,
        source=run,
        user_id=principal.user.id,
        package_hash=package_hash,
        token_budget=budget,
    )
    return ok(
        ManuscriptStarted(run_id=started.id, source_run_id=run.id, package_hash=package_hash),
        "Manuscript started",
    )


#: What the stored record says of every selection: the reply came after the results were open.
SELECTED_AFTER = (
    "The researcher stated this order after the results were open; it selects one of the answers "
    "locked before the unseal and computes nothing."
)


class SelectionIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    package_hash: str = Field(
        min_length=1, description="The package_hash of the package the reply was given on."
    )
    hypothesis_id: str = Field(min_length=1, description="The hypothesis whose finding it is.")
    reply: Literal["before", "after"] | None = Field(
        default=None,
        description="The researcher's reply to the finding's decisive question: whether its "
        "columns were recorded before or after the exposure. Give this or replies.",
    )
    replies: dict[str, Literal["before", "after", "unknown"]] | None = Field(
        default=None,
        description="One reply per column of the finding's questions: before, after, or "
        "unknown when the researcher does not know. Give this or reply.",
    )

    @model_validator(mode="after")
    def _one_form(self) -> "SelectionIn":
        if (self.reply is None) == (self.replies is None):
            raise ValueError("give reply or replies, not both")
        return self


def _by_reply(finding: ResearchFinding, word: str) -> tuple[str, str, str]:
    asked = finding.decisive.replies if finding.decisive else []
    reply = next(r for r in asked if r.reply == word)
    if reply.selects is None:
        raise APIError(422, "NO_LOCKED_ANSWER", "No answer was locked for this reply")
    return reply.selects, word, reply.words


def _selected(finding: ResearchFinding, body: SelectionIn) -> tuple[str, Any, str]:
    """The program the researcher's reply selects, the order the record keeps and its words: by
    the one reply to the decisive question, or by one reply per column of ``questions``. 422
    NO_LOCKED_ANSWER when the replies leave a column unknown or no locked answer holds under
    them, with what would compute it."""
    if body.reply is not None:
        return _by_reply(finding, body.reply)
    replies = body.replies or {}
    asked = asked_columns(finding)
    if set(replies) != set(asked):
        raise APIError(422, "NO_LOCKED_ANSWER", f"Give one reply for each of {', '.join(asked)}")
    unknown = [c for c in asked if replies[c] == "unknown"]
    if unknown:
        raise APIError(
            422,
            "NO_LOCKED_ANSWER",
            f"The order of {', '.join(unknown)} is not known, so no single locked answer is "
            "selected: the answers under each of its orders stand",
        )
    order = {c: replies[c] for c in asked}
    if not finding.combinations and len(set(order.values())) == 1:
        # a finding written before the questions: one word for every column is its one reply
        return _by_reply(finding, next(iter(order.values())))
    selects, missing = selects_under(finding, order)
    if selects is None:
        raise APIError(422, "NO_LOCKED_ANSWER", f"No answer was computed for this order: {missing}")
    return selects, order, order_words(order)


def _column_questions(finding: ResearchFinding) -> dict[str, str]:
    """The question each asked column was put in: its own, or the decisive question."""
    whole = finding.decisive.question if finding.decisive else None
    own = {q.column: q.question for q in finding.questions}
    return {c: own.get(c) or whole or "" for c in asked_columns(finding)}


@router.post(
    "/selection",
    response_model=ApiResponse[ResearchFinding],
    status_code=201,
    summary="Select the locked answer of a conditional finding by the researcher's reply",
    description="Stores the reply as the researcher's decision, given after the results were "
    "open, and returns the finding with the answer it selects marked. Nothing is computed or "
    "unsealed. 409 PACKAGE_CHANGED when package_hash is not the package's hash now, 403 "
    "RUN_OWNER_REQUIRED for anyone but the run's owner, 409 RUN_NOT_COMPLETED, 404 when the "
    "bundle holds no finding of the hypothesis, 409 NOT_CONDITIONAL when the finding asks no "
    "question, 422 NO_LOCKED_ANSWER when no locked answer holds under the reply (with replies: "
    "a column left unknown, or an order no locked program computed), 409 ALREADY_SELECTED when "
    "the same reply is the one stored already. A different reply supersedes the stored one, "
    "which is kept. The order of each column is kept as the researcher's for every later run on "
    "the same file, and the package, its open questions and its package_hash follow it.",
    responses={**RUN_ERRORS, **NOT_FOUND},
)
async def select_answer(
    project_id: UUID,
    run_id: UUID,
    body: SelectionIn,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
    store: FileStore = Depends(get_file_store),
) -> ApiResponse[ResearchFinding]:
    await lock_project_scope(db, project_id)
    await require_project_access(db, principal, project_id, contribute=True, lock=True)
    run = await get_run(db, project_id, run_id, lock=True)
    if run.created_by_user_id != principal.user.id:
        raise APIError(403, "RUN_OWNER_REQUIRED", "Only the run's owner can answer for the run")
    if run.status != "completed":
        raise APIError(409, "RUN_NOT_COMPLETED", "A locked answer is selected on a completed run")
    said = await answered(db, run)
    objects, files, _ = await build_package(db, store, run, release=False)
    built = manifest(
        objects,
        files,
        run_mode=run_posture(run),
        limits=await stated_limits(db, run),
        open_seal=await seal_is_open(db, run),
        **said,
    )
    if built["package_hash"] != body.package_hash:
        raise APIError(
            409,
            "PACKAGE_CHANGED",
            "The research package changed since you read it: read it again, then answer again.",
        )
    finding = findings_of(objects).get(body.hypothesis_id)
    if finding is None:
        raise APIError(404, "NOT_FOUND", "The bundle holds no finding of this hypothesis")
    if finding.decisive is None:
        raise APIError(409, "NOT_CONDITIONAL", "This finding turns on no open question")
    selects, order, words = _selected(finding, body)
    execution = next(
        s for _, s in reversed(await newest_accepted(db, run)) if s.stage_key == EXECUTION_STAGE
    )
    gate_id = f"{ANSWER_SELECTED}:{finding.hypothesis_id}"
    stored = list(
        await db.scalars(
            select(StageDecision)
            .where(
                StageDecision.stage_run_id == execution.id,
                or_(StageDecision.gate_id == gate_id, StageDecision.gate_id.like(f"{gate_id}#%")),
            )
            .order_by(StageDecision.decided_at)
        )
    )
    newest = (stored[-1].payload or {}).get(ANSWER_SELECTED) if stored else None
    value = {"experiment_id": selects, "columns": finding.decisive.columns, "order": order}
    if isinstance(newest, dict) and newest.get("value") == value:
        raise APIError(409, "ALREADY_SELECTED", "This reply is the one stored already")
    n = len(stored) + 1
    now = datetime.now(UTC)
    record = Decision(
        id=f"{gate_id}#{n}",
        kind=ANSWER_SELECTED,
        subject=finding.hypothesis_id,
        value=value,
        by="researcher",
        reason=f"{words}. {SELECTED_AFTER}",
        answer_ref=f"{gate_id}#{n}",
        status="confirmed",
        stage="platform",
        at=now.isoformat(),
    )
    db.add(
        StageDecision(
            stage_run_id=execution.id,
            gate_id=gate_id if n == 1 else f"{gate_id}#{n}",
            action="answer_gate",
            actor="user",
            decided_by_user_id=principal.user.id,
            reason=SELECTED_AFTER,
            payload={
                "topic": ANSWER_SELECTED,
                "question": finding.decisive.question,
                "text": words,
                "package_hash": body.package_hash,
                ANSWER_SELECTED: record.model_dump(mode="json"),
            },
            decided_at=now,
        )
    )
    # the order of each column is a fact of the file the researcher stated: a later run on the
    # same file takes it, and a newer statement supersedes it
    asked = _column_questions(finding)
    for column, word in (order if isinstance(order, dict) else dict.fromkeys(asked, order)).items():
        await record_premise(
            db,
            run,
            Decision(
                id=f"{COLUMN_TIME}:{column}#{record.id}",
                kind=COLUMN_TIME,
                subject=column,
                value=word,
                by="researcher",
                reason=record.reason,
                evidence_refs=[record.id],
                answer_ref=record.id,
                status="confirmed",
                stage="platform",
                at=now.isoformat(),
            ),
            stage_run_id=execution.id,
            question=asked.get(column),
            observed_at=now,
            # the order is about this hypothesis's exposure, and holds only for it
            exposure=hypothesis_exposure(objects, finding.hypothesis_id),
        )
    await db.commit()
    return ok(with_selection(finding, record), "Answer selected")
