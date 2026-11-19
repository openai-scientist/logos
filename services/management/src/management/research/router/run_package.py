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
from management.core.errors import APIError
from management.core.responses import ApiResponse, ErrorResponse, ok
from management.core.sessions import Principal, require_active_csrf, require_active_principal
from management.db.session import get_db
from management.infra.file_store import FileStore, attachment_headers, get_file_store, safe_filename
from management.research.models import ResearchRun, RunArtifact, StageDecision, StageRun
from management.research.orchestrator import start_manuscript_run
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
from management.research.package.finding import (
    asked_columns,
    findings_of,
    hypothesis_exposure,
    selects_under,
)
from management.research.platform_settings import load_platform_settings
from management.research.project_budget import ensure_can_start_run, ensure_within_budget
from management.research.project_record import record_premise, run_premises
from management.research.schemas.runs import RUN_ERRORS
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
    db: AsyncSession, store: FileStore, run: ResearchRun, *, release: bool = True
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, bytes]]:
    """The objects, the file rows and the bytes of every member of the run's package.

    The members are the newest accepted object of each schema and the report files of the
    accepted Execution stage; nothing else of the run, and never a dataset. With `release` the
    transaction ends before the files are read; without it the caller's locks stay held."""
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
    if release:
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
            "selection": (decision.payload or {}).get(ANSWER_SELECTED),
        }
        for decision, stage in rows
    ]


async def _answered(db: AsyncSession, run: ResearchRun) -> dict[str, Any]:
    """What the researcher said that the package reads its findings under: the run's own
    answers and the premises in force on its file (``findings_of``)."""
    return {"answers": await run_answers(db, run), "premises": await run_premises(db, run)}


async def _built(
    db: AsyncSession, store: FileStore, project_id: UUID, run_id: UUID, principal: Principal
):
    await require_project_access(db, principal, project_id)
    run = await get_run(db, project_id, run_id)
    said = await _answered(db, run)
    objects, files, blobs = await build_package(db, store, run)
    return objects, manifest(objects, files, **said), blobs, said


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
    objects, built, _, said = await _built(db, store, project_id, run_id, principal)
    if report_format == "html":
        return Response(report_html(objects, built, **said), media_type="text/html; charset=utf-8")
    return Response(report_md(objects, built, **said), media_type="text/markdown; charset=utf-8")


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
    objects, built, blobs, said = await _built(db, store, project_id, run_id, principal)
    stamped = {**built, "generated_at": datetime.now(UTC).isoformat()}
    spool = io.BytesIO()
    with zipfile.ZipFile(spool, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("research_package.json", json.dumps(stamped, ensure_ascii=False, indent=2))
        archive.writestr("research_report.md", report_md(objects, built, **said))
        archive.writestr("report.html", report_html(objects, built, **said))
        archive.writestr("references.bib", references_bib(objects))
        for path, drawing in sorted(figure_files(objects, built, **said).items()):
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
    db: AsyncSession = Depends(get_db),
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
    said = await _answered(db, run)
    objects, files, _ = await build_package(db, store, run, release=False)
    package_hash = manifest(objects, files, **said)["package_hash"]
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
    db: AsyncSession = Depends(get_db),
    store: FileStore = Depends(get_file_store),
) -> ApiResponse[ResearchFinding]:
    await lock_project_scope(db, project_id)
    await require_project_access(db, principal, project_id, contribute=True, lock=True)
    run = await get_run(db, project_id, run_id, lock=True)
    if run.created_by_user_id != principal.user.id:
        raise APIError(403, "RUN_OWNER_REQUIRED", "Only the run's owner can answer for the run")
    if run.status != "completed":
        raise APIError(409, "RUN_NOT_COMPLETED", "A locked answer is selected on a completed run")
    said = await _answered(db, run)
    objects, files, _ = await build_package(db, store, run, release=False)
    if manifest(objects, files, **said)["package_hash"] != body.package_hash:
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
        s for _, s in reversed(await _newest_accepted(db, run)) if s.stage_key == EXECUTION_STAGE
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
