"""The routes of a data Workspace: the checks and their findings, the seal, the steps of the
Working Revision (read, preview; they change through ``revisions/{n}/steps``), clean versions,
comparison, verify and the coverage card; the picture story (Vega-Lite specs), the chart of the
outcome behind its gate, the handoff (timing questions, purpose views, constraints, readiness),
the progress of the nine phases, and the features and patterns (read). Heavy work answers with
a job (202); its state and result are read from ``jobs/{id}``.

Only counts, summaries, findings and specs leave: never a row of data. A person outside the
project gets the same refusal as on the other routes of the project."""

from __future__ import annotations

from typing import Any, Literal
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, File, Request, UploadFile
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.service import ensure_writable_project, require_project_access
from management.core.errors import APIError
from management.core.responses import ApiResponse, ok
from management.core.sessions import Principal, require_active_csrf, require_active_principal
from management.datasets.models import Dataset
from management.datasets.models import DatasetVersion as PlatformVersion
from management.db.session import get_db
from management.skills import service as skill_registry
from management.workspace.data import critic, dossier, service
from management.workspace.data.agent import (
    ASK_ANSWERED,
    ASK_OPEN,
    SKILL_UPGRADED,
    defer_item,
    enter_phase,
    known_of,
    skill_entries,
    skills_off,
    waiting_calls,
)
from management.workspace.data.jobs import KNOWN, job_state, jobs_of, refusal
from management.workspace.data.lifecycle import opening
from management.workspace.data.store import Actor
from management.workspace.data.tables import TABLE_NAME, ParentUnreadable, cached_parent
from management.workspace.models import Workspace
from management.workspace.record import append_record, study_reads, study_writes

#: Mounted under the Workspace router's ``/projects``.
router = APIRouter(prefix="/{project_id}/workspaces/{workspace_id}/data", tags=["workspace data"])


class JobItem(BaseModel):
    id: str
    kind: str | None
    status: Literal["queued", "finished", "failed"]
    result: Any = None
    error: str | None = None


class ChecksRun(BaseModel):
    dataset_version_id: UUID
    outcome: str | None = Field(default=None, max_length=200)
    positive: str | None = Field(default=None, max_length=200)


class SealDecision(BaseModel):
    method: Literal["none", "random", "tail_by_order", "by_time", "by_group"]
    fraction: float | None = Field(default=None, ge=0, lt=1)
    columns: list[str] = Field(default_factory=list)


class Classification(BaseModel):
    status: Literal["error", "signal", "unknown"]
    reason: str = Field(min_length=1, max_length=4000)


class Comparison(BaseModel):
    a: str = Field(min_length=1, max_length=100)
    b: str = Field(min_length=1, max_length=100)


class Restoration(BaseModel):
    reason: str = Field(default="", max_length=4000)


class RoleConfirmation(BaseModel):
    role: str = Field(min_length=1, max_length=60)


class ParamsChangeAsk(BaseModel):
    field: str = Field(min_length=1, max_length=100)
    value: Any
    reason: str = Field(min_length=1, max_length=4000)


class ContextCorrection(BaseModel):
    reason: str = Field(min_length=1, max_length=4000)
    domain: str | None = Field(default=None, max_length=1000)
    datasheet: dict[str, str] = Field(default_factory=dict)


class VerifyRun(BaseModel):
    version: str | None = Field(default=None, max_length=100)


class OutcomeAsk(BaseModel):
    """The prediction stated before the chart of the outcome: the columns expected to beat the
    noise bar and a note. One of them is required."""

    expected: list[str] = Field(default_factory=list, max_length=200)
    note: str | None = Field(default=None, max_length=4000)


class TimingAnswer(BaseModel):
    column: str = Field(min_length=1, max_length=200)
    known_before: bool
    reason: str = Field(min_length=1, max_length=4000)


class RowFilter(BaseModel):
    column: str = Field(min_length=1, max_length=200)
    op: Literal["==", "!=", "<", "<=", ">", ">=", "in", "not_in", "not_missing"]
    value: Any = None
    reason: str = Field(min_length=1, max_length=4000)


class PhaseChange(BaseModel):
    """A change of phase the researcher makes: where to, what was done, and why (required to go
    back to an earlier phase)."""

    to: str = Field(min_length=1, max_length=40)
    summary: str = Field(min_length=1, max_length=4000)
    reason: str | None = Field(default=None, max_length=4000)


class PurposeViewCreate(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    purpose: str = Field(min_length=1, max_length=4000)
    columns: list[str] = Field(min_length=1, max_length=2000)
    filters: list[RowFilter] = Field(default_factory=list, max_length=50)
    reason: str = Field(min_length=1, max_length=4000)


async def _data_workspace(
    db: AsyncSession, principal: Principal, project_id: UUID, workspace_id: UUID, *, write: bool
) -> Workspace:
    project, _ = await require_project_access(db, principal, project_id, contribute=write)
    if write:
        ensure_writable_project(project)
    row = await db.get(Workspace, workspace_id)
    if row is None or row.project_id != project_id:
        raise APIError(404, "NOT_FOUND", "Workspace was not found")
    if row.kind != "data":
        raise APIError(409, "NOT_A_DATA_WORKSPACE", "This route is for a data Workspace")
    return row


def _user(principal: Principal) -> Actor:
    return Actor("user", principal.user.id, None)


def _by(principal: Principal) -> str:
    return str(principal.user.id)


async def _run(request: Request, workspace: Workspace, principal: Principal, work) -> Any:
    try:
        return await jobs_of(request.app.state).run(
            request.app.state, workspace.id, work, _user(principal)
        )
    except KNOWN as error:
        raise refusal(error) from error


async def _job(request: Request, workspace: Workspace, principal: Principal, kind, work):
    jobs = jobs_of(request.app.state)
    job_id = await jobs.submit(request.app.state, workspace.id, kind, work, _user(principal))
    return ok(JobItem(id=job_id, kind=kind, status="queued"))


@router.post("/checks", status_code=202, response_model=ApiResponse[JobItem])
async def run_checks(
    project_id: UUID,
    workspace_id: UUID,
    body: ChecksRun,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[JobItem]:
    """Read a dataset version of the project into layers 0 and 1 and run the check suite; the
    checks that read the outcome wait for the seal, unless the Workspace was opened with a
    purpose (``data/open``): it may go without a seal, and every read of the outcome is then
    recorded as a Look on all rows. An intake or a published version is read as its table."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=True)
    version = await db.get(PlatformVersion, body.dataset_version_id)
    dataset = None if version is None else await db.get(Dataset, version.dataset_id)
    if version is None or dataset is None or dataset.project_id != project_id:
        raise APIError(404, "NOT_FOUND", "Dataset version was not found")
    store = request.app.state.file_store
    if version.kind != "raw":
        try:
            data = await cached_parent(request.app.state, db, version)
        except ParentUnreadable as error:
            raise APIError(409, "PARENT_UNREADABLE", str(error), reason=error.code) from error
        name = TABLE_NAME
    else:
        if version.storage != "platform" or not version.storage_key:
            raise APIError(
                422, "PLATFORM_STORAGE_REQUIRED", "Only a version stored on the platform"
            )
        data = b"".join([chunk async for chunk in store.open(version.storage_key)])
        name = version.original_filename
    version_id = str(version.id)
    unsealed = await opening(db, workspace) is not None
    await db.commit()
    return await _job(
        request,
        workspace,
        principal,
        "checks",
        lambda r: service.run_checks(
            r,
            data,
            name,
            version_id,
            outcome=body.outcome,
            positive=body.positive,
            allow_unsealed=unsealed,
        ),
    )


@router.post("/seal", status_code=202, response_model=ApiResponse[JobItem])
async def decide_seal(
    project_id: UUID,
    workspace_id: UUID,
    body: SealDecision,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[JobItem]:
    """Seal the latest data version (once: another decision on the same content is refused) and
    run the suite again, the outcome read on the exploration rows only."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=True)
    await db.commit()
    return await _job(
        request,
        workspace,
        principal,
        "seal",
        lambda r: service.seal(r, body.method, body.fraction, body.columns),
    )


@router.get("/findings", response_model=ApiResponse[list[dict[str, Any]]])
async def list_findings(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    source: Literal["library", "agent", "rejected"] | None = None,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[dict[str, Any]]]:
    """The latest version of every finding of the latest data version, rejected ones included;
    with ``source``, those of the library, of the agent (with the runs and looks counted when it
    was added) or rejected (with the reason, the evidence and every version)."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=False)
    await db.commit()
    if source is None:
        return ok(await _run(request, workspace, principal, service.findings))
    return ok(await _run(request, workspace, principal, lambda r: service.findings_of(r, source)))


@router.post("/findings/{finding_id}/restore", response_model=ApiResponse[dict[str, Any]])
async def restore_finding(
    project_id: UUID,
    workspace_id: UUID,
    finding_id: str,
    body: Restoration,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """Take back the agent's rejection of a finding: it is as before the rejection, and its
    history shows both opinions."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=True)
    await db.commit()
    by = _by(principal)
    return ok(
        await _run(
            request,
            workspace,
            principal,
            lambda r: service.restore(r, finding_id, body.reason, by),
        )
    )


@router.get("/dictionary", response_model=ApiResponse[dict[str, Any]])
async def read_dictionary(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """What each column means, its unit and role, the checked quote ("có nguồn") or none
    ("chưa có nguồn"), and the source documents."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=False)
    await db.commit()
    return ok(await _run(request, workspace, principal, service.dictionary))


@router.post("/dictionary/{column}/confirm", response_model=ApiResponse[dict[str, Any]])
async def confirm_column(
    project_id: UUID,
    workspace_id: UUID,
    column: str,
    body: RoleConfirmation,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """The researcher confirms a column's role."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=True)
    await db.commit()
    by = _by(principal)
    made = await _run(
        request, workspace, principal, lambda r: service.confirm(r, column, body.role, by)
    )
    await service.mark_stale_after_role(request.app.state, workspace.id, made, made["stale"])
    return ok(made)


@router.post("/documents", response_model=ApiResponse[dict[str, Any]], status_code=201)
async def upload_document(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    file: UploadFile = File(description="A TXT, Markdown, HTML or PDF file describing the data"),
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """Keep a file that describes the data (a data dictionary, a codebook, a paper) as a source
    document: its text and the hash of the file, in the Study Record under who uploaded it. The
    size limit is the Workspace's ``document_max_bytes``; a scanned PDF has no text and is
    refused."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=True)
    await db.commit()
    limits = await _run(request, workspace, principal, service.params)
    most = limits["params"]["document_max_bytes"]
    data = await file.read(most + 1)
    if len(data) > most:
        raise APIError(413, "FILE_TOO_LARGE", f"A document is at most {most} bytes")
    name = (file.filename or "document").replace("\\", "/").rsplit("/", 1)[-1][-200:]
    return ok(
        await _run(request, workspace, principal, lambda r: service.upload_document(r, name, data))
    )


@router.get("/runs/{run_id}", response_model=ApiResponse[dict[str, Any]])
async def read_run(
    project_id: UUID,
    workspace_id: UUID,
    run_id: str,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """A run of the agent's code: the command, the hashes of the tables and the image, how it
    ended and its output after the disclosure check (never a row)."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=False)
    await db.commit()
    found = await _run(request, workspace, principal, lambda r: service.run_of(r, run_id))
    if found is None:
        raise APIError(404, "NOT_FOUND", "Run was not found")
    return ok(found)


@router.post("/findings/{finding_id}/classification", response_model=ApiResponse[dict[str, Any]])
async def classify_finding(
    project_id: UUID,
    workspace_id: UUID,
    finding_id: str,
    body: Classification,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """A new version of the finding: an error, a signal, or still unknown, with why."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=True)
    await db.commit()
    by = _by(principal)
    return ok(
        await _run(
            request,
            workspace,
            principal,
            lambda r: service.classify(r, finding_id, body.status, body.reason, by),
        )
    )


@router.get("/steps", response_model=ApiResponse[list[dict[str, Any]]])
async def list_steps(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[dict[str, Any]]]:
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=False)
    await db.commit()
    return ok(await _run(request, workspace, principal, service.steps))


@router.post("/steps/{step_id}/preview", status_code=202, response_model=ApiResponse[JobItem])
async def preview_step(
    project_id: UUID,
    workspace_id: UUID,
    step_id: str,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[JobItem]:
    """The measured effect of the step on the exploration rows, and its row-locality signal."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=True)
    await db.commit()
    return await _job(
        request, workspace, principal, "preview", lambda r: service.preview(r, step_id)
    )


@router.get("/versions", response_model=ApiResponse[list[dict[str, Any]]])
async def list_versions(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[dict[str, Any]]]:
    """The clean versions of the latest data version, each with its recipe."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=False)
    await db.commit()
    return ok(await _run(request, workspace, principal, service.versions))


@router.post("/compare", status_code=202, response_model=ApiResponse[JobItem])
async def compare_versions(
    project_id: UUID,
    workspace_id: UUID,
    body: Comparison,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[JobItem]:
    """Four answers about two clean versions: which steps differ, their effect, why, who
    approved."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=True)
    await db.commit()
    return await _job(
        request, workspace, principal, "compare", lambda r: service.compare(r, body.a, body.b)
    )


@router.post("/verify", status_code=202, response_model=ApiResponse[JobItem])
async def verify_version(
    project_id: UUID,
    workspace_id: UUID,
    body: VerifyRun,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[JobItem]:
    """The five conditions on a clean version (the head now by default), with the
    rebuild in a new process, and its label."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=True)
    await db.commit()
    answer = await _job(
        request, workspace, principal, "verify", lambda r: service.verify(r, body.version)
    )
    # the verification starts the independent critique, by code: the assistant cannot skip it
    verifying = jobs_of(request.app.state).tasks.get(answer.data.id)
    critic.critics_of(request.app.state).start(
        request.app.state, workspace.id, principal.user.id, after=verifying, only_if_needed=True
    )
    return answer


class Decision(BaseModel):
    choice: Literal["assistant", "critic", "neither"]
    reason: str = Field(min_length=1, max_length=4000)


@router.post("/critique", status_code=202, response_model=ApiResponse[dict[str, Any]])
async def start_critic_review(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """Run the independent critique again now: a blind analysis on the critic's own model,
    locked, then the comparison with the assistant's work. Its state is read from
    ``critique``."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=True)
    await db.commit()
    started = critic.critics_of(request.app.state).start(
        request.app.state, workspace.id, principal.user.id
    )
    if not started:
        raise APIError(409, "CRITIQUE_RUNNING", "A critique of this Workspace is running")
    return ok({"state": "running"})


@router.get("/critique", response_model=ApiResponse[dict[str, Any] | None])
async def read_critic_review(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any] | None]:
    """The latest critique: its state (running, done, not_independent, stale), the critic's
    own findings, each difference with how code judged it, and the limitations it puts on the
    label."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=False)
    await db.commit()
    if critic.critics_of(request.app.state).running(workspace.id):
        return ok({"state": "running"})
    async with study_reads(request.app.state, workspace.id) as reads:
        return ok(await critic.latest(reads, workspace))


@router.post("/critique/disagreements/{index}/decision", response_model=ApiResponse[dict[str, Any]])
async def decide_disagreement(
    project_id: UUID,
    workspace_id: UUID,
    index: int,
    body: Decision,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """The researcher decides an open difference (whose treatment to keep, and why); it leaves
    the label. Nothing is applied by itself: a step goes through its own review."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=True)
    await db.commit()
    return ok(
        await critic.resolve(
            request.app.state, workspace, principal.user.id, index, body.choice, body.reason
        )
    )


@router.get("/coverage", response_model=ApiResponse[dict[str, Any]])
async def read_coverage(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """For each kind of error of the catalogue: checked (by which checks), not applicable (why)
    or not checked. A read: the card is computed, not written to the record, so it has no id."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=False)
    await db.commit()
    return ok(
        await _run(
            request,
            workspace,
            principal,
            lambda r: {**service.coverage_card(service.cleaning(r), keep=False), "id": None},
        )
    )


@router.get("/features", response_model=ApiResponse[list[dict[str, Any]]])
async def list_features(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[dict[str, Any]]]:
    """Every feature in its latest state: its formula, source columns, why, how it learns, its
    claim, and the runs and looks the study record held when it was made."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=False)
    await db.commit()
    return ok(await _run(request, workspace, principal, service.features))


@router.get("/patterns", response_model=ApiResponse[list[dict[str, Any]]])
async def list_patterns(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[dict[str, Any]]]:
    """Every pattern in its latest state, with its run, its claim, the runs and looks beside it
    and the candidate question it raises (generated after looking)."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=False)
    await db.commit()
    return ok(await _run(request, workspace, principal, service.patterns))


@router.get("/jobs/{job_id}", response_model=ApiResponse[JobItem])
async def read_job(
    project_id: UUID,
    workspace_id: UUID,
    job_id: str,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[JobItem]:
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=False)
    await db.commit()
    async with study_reads(request.app.state, workspace.id) as reads:
        state = await job_state(reads, workspace.id, job_id)
    if state is None:
        raise APIError(404, "NOT_FOUND", "Job was not found")
    return ok(JobItem(**state))


# ---- phase 6: the picture story and the gate of the outcome --------------------------------------


@router.post("/eda", status_code=202, response_model=ApiResponse[JobItem])
async def tell_story(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[JobItem]:
    """The charts of the latest data version in seven layers, each a Vega-Lite 5 spec of
    summaries with its explanation in three levels, n and the part of the rows it read. The chart
    of the outcome is not among them: it opens through ``eda/outcome``."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=True)
    await db.commit()
    return await _job(request, workspace, principal, "eda", service.eda)


@router.post("/eda/outcome", response_model=ApiResponse[dict[str, Any]])
async def show_outcome(
    project_id: UUID,
    workspace_id: UUID,
    body: OutcomeAsk,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """Each column's relation with the outcome against the noise bar of shuffles, labelled
    exploratory. Refused before the seal (409 NOT_SEALED), unless the Workspace was opened with a
    purpose (``data/open``) and may go without one, and without a prediction (422
    PREDICTION_REQUIRED); otherwise the prediction and the look based on it are recorded
    first."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=True)
    unsealed = await opening(db, workspace) is not None
    await db.commit()
    expected, note = list(body.expected), body.note
    return ok(
        await _run(
            request,
            workspace,
            principal,
            lambda r: service.outcome(r, expected, note, allow_unsealed=unsealed),
        )
    )


# ---- phase 8: the handoff --------------------------------------------------------------------


@router.get("/handoff/questions", response_model=ApiResponse[list[dict[str, Any]]])
async def list_timing_questions(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[dict[str, Any]]]:
    """For each column related to the outcome above the noise bar: is it known before the
    outcome? With the answer once given."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=False)
    await db.commit()
    return ok(await _run(request, workspace, principal, service.timing_questions))


@router.post("/handoff/answers", status_code=201, response_model=ApiResponse[dict[str, Any]])
async def answer_timing(
    project_id: UUID,
    workspace_id: UUID,
    body: TimingAnswer,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """Whether a column is known before the outcome; one known only after it is handed on as a
    forbidden predictor. A later answer on the same column replaces this one."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=True)
    await db.commit()
    by = _by(principal)
    asked = body.model_dump()
    return ok(
        await _run(
            request,
            workspace,
            principal,
            lambda r: service.answer_timing(
                r, asked["column"], asked["known_before"], asked["reason"], by
            ),
        )
    )


@router.post("/handoff/views", status_code=201, response_model=ApiResponse[dict[str, Any]])
async def create_purpose_view(
    project_id: UUID,
    workspace_id: UUID,
    body: PurposeViewCreate,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """Layer 3: the columns and rows of the clean version for one purpose, every row
    filter with why. Rows are never chosen by the outcome, and a view that holds the outcome may
    not hold a forbidden column."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=True)
    await db.commit()
    by = _by(principal)
    asked = body.model_dump()
    return ok(
        await _run(request, workspace, principal, lambda r: service.purpose_view(r, by, **asked))
    )


@router.get("/handoff", response_model=ApiResponse[dict[str, Any]])
async def read_handoff(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """The handoff document of the clean version, valid against the versioned schema
    ``handoff/schema``: constraints, purpose views, readiness, verification, open questions."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=False)
    await db.commit()
    return ok(await _run(request, workspace, principal, service.handoff))


@router.get("/handoff/schema", response_model=ApiResponse[dict[str, Any]])
async def read_handoff_schema(
    project_id: UUID,
    workspace_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    await _data_workspace(db, principal, project_id, workspace_id, write=False)
    await db.commit()
    return ok(service.handoff_core.SCHEMA)


@router.get("/progress", response_model=ApiResponse[dict[str, Any]])
async def read_progress(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """The nine phases with their state, the constraints, the limitations, the coverage card and
    the clean label. The handoff is done while a version published from the Workspace's recipe
    is active."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=False)
    await db.commit()
    critique = await critic.state_of(request.app.state, workspace)
    known = await known_of(request.app.state, workspace.id)
    return ok(
        await _run(
            request,
            workspace,
            principal,
            lambda r: service.progress(r, critique=critique, known=known),
        )  # fmt: skip
    )


class DecisionAsk(BaseModel):
    """The researcher's response to an item of work: ``decide`` (with a choice offered or a
    value of their own), ``delegate`` (the system applies the kind's default), ``defer`` (later)
    or ``not_applicable``. Nothing but ``response`` is required. ``prediction``: in guided mode,
    what they expect, when the item's card waits in a turn."""

    response: Literal["decide", "delegate", "defer", "not_applicable"]
    value: Any = None
    reason: str = Field(default="", max_length=4000)
    prediction: str | None = Field(default=None, max_length=4000)


@router.post("/decisions/{item_id}", response_model=ApiResponse[dict[str, Any]])
async def decide_item(
    project_id: UUID,
    workspace_id: UUID,
    item_id: str,
    body: DecisionAsk,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """Decide one item of work (``progress.decisions``) through the service of its kind. An
    item whose card waits in a turn of the agent is answered on that card (as ``…/approvals``
    does), never a second time. The seal is clicked here too (``decide`` with the method, or
    the seal proposed). The answer is kept as the researcher's word on that item and value."""
    from management.workspace.models import AgentSession
    from management.workspace.router import Decision, Decisions, resume_decided

    state = request.app.state
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=True)
    await db.commit()
    if body.response == "defer":
        await defer_item(state, workspace.id, principal.user.id, item_id, True)
        return ok({"item": item_id, "deferred": True})
    calls = await waiting_calls(state, workspace.id)
    if item_id in calls and calls[item_id].get("turn_id"):
        session = await db.scalar(
            select(AgentSession).where(
                AgentSession.workspace_id == workspace.id,
                AgentSession.turn_id == str(calls[item_id]["turn_id"]),
                AgentSession.status == "waiting_approval",
            )
        )
        if session is not None:
            yes = body.response == "decide" and (body.value is None or service._yes(body.value))
            asked = Decisions(decisions=[Decision(
                call_id=calls[item_id]["call_id"], approve=yes, prediction=body.prediction,
            )])  # fmt: skip
            started = await resume_decided(request, db, workspace, session, asked, principal)
            return ok({"item": item_id, "card": calls[item_id]["call_id"],
                       "turn_id": started.data.turn_id})  # fmt: skip
    if item_id.startswith("disagreement:") and body.response == "decide":
        choice = str(body.value or "")
        if choice not in ("assistant", "critic", "neither"):
            raise APIError(422, "VALIDATION_ERROR", "choose assistant, critic or neither")
        index = int(item_id.removeprefix("disagreement:"))
        return ok(
            await critic.resolve(state, workspace, principal.user.id, index, choice,
                                 body.reason or "the researcher chose")
        )  # fmt: skip
    known = await known_of(state, workspace.id)
    by = _by(principal)
    made = await _run(
        request, workspace, principal,
        lambda r: service.decide(r, item_id, body.response, body.value, body.reason, by, known),
    )  # fmt: skip
    if made.get("stale") and made.get("declaration"):
        await service.mark_stale_after_outcome(
            state, workspace.id, made["declaration"], made["stale"]
        )
    asked_about = [
        r for r in await _asked(state, workspace.id) if item_id in (r.get("items") or [])
    ]
    if asked_about and body.response == "decide":
        async with study_writes(state, workspace.id) as writes:
            await append_record(
                writes, workspace.id, kind=ASK_ANSWERED,
                payload={"summary": f"Bạn trả lời: {item_id} = {body.value}",
                         "answer_id": str(uuid4()), "item": item_id,
                         "value": "none" if body.value is None else str(body.value),
                         "answer": str(body.value if body.value is not None else "none"),
                         "question": asked_about[-1].get("question")},
                actor_kind="user", actor_user_id=principal.user.id, actor_label=None,
            )  # fmt: skip
    return ok(made)


async def _asked(state, workspace_id: UUID) -> list[dict[str, Any]]:
    """The questions the agent asked (``ask.open``), each its payload."""
    from sqlalchemy import select

    from management.workspace.models import StudyRecord

    async with study_reads(state, workspace_id) as reads:
        rows = await reads.scalars(
            select(StudyRecord)
            .where(StudyRecord.workspace_id == workspace_id, StudyRecord.kind == ASK_OPEN)
            .order_by(StudyRecord.seq.asc())
        )
        return [dict(r.payload or {}) for r in rows]


@router.post("/phase", status_code=201, response_model=ApiResponse[dict[str, Any]])
async def change_phase(
    project_id: UUID,
    workspace_id: UUID,
    body: PhaseChange,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """Move the Workspace to another phase: a summary of the phase left (with its counts and the
    exit conditions not met, each an open limitation when moving forward) and the phase entered.
    Going back to an earlier phase needs a reason."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=True)
    await db.commit()
    known = await known_of(request.app.state, workspace.id)
    by = _by(principal)
    changed = await _run(
        request,
        workspace,
        principal,
        lambda r: service.change_phase(
            r, body.to, by=by, summary=body.summary, reason=body.reason, known=known
        ),
    )
    # the deterministic work of the phase entered, by code (``agent.enter_phase``)
    await enter_phase(request.app.state, workspace.id, principal.user.id, body.to)
    return ok(changed)


@router.get("/params", response_model=ApiResponse[dict[str, Any]])
async def read_params(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """The Workspace's thresholds, every change made to them (who, old, new, why) and the bounds
    of the integrity rules no change crosses."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=False)
    await db.commit()
    return ok(await _run(request, workspace, principal, service.params))


@router.post("/params", response_model=ApiResponse[dict[str, Any]])
async def change_params(
    project_id: UUID,
    workspace_id: UUID,
    body: ParamsChangeAsk,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """Change one threshold of this Workspace, with why. The change goes into the Study Record;
    what the old thresholds made is marked stale and nothing runs again by itself. A value past
    the bound of an integrity rule is refused."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=True)
    await db.commit()
    by = _by(principal)
    made = await _run(
        request,
        workspace,
        principal,
        lambda r: service.change_param(r, body.field, body.value, body.reason, by),
    )
    stale = await service.mark_stale_after_params(
        request.app.state, workspace.id, made["change"], made["computed"]
    )
    return ok({"change": made["change"], "stale": stale})


@router.get("/context", response_model=ApiResponse[dict[str, Any] | None])
async def read_context(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any] | None]:
    """The context of the data the agent settled (or the researcher corrected): domain, evidence,
    the readings set aside, certainty and datasheet."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=False)
    await db.commit()
    return ok(await _run(request, workspace, principal, service.data_context))


@router.post("/context", response_model=ApiResponse[dict[str, Any]])
async def correct_context(
    project_id: UUID,
    workspace_id: UUID,
    body: ContextCorrection,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """The researcher corrects the context, with why: a new version; what rested on the old one
    goes stale."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=True)
    await db.commit()
    by = _by(principal)
    made = await _run(
        request,
        workspace,
        principal,
        lambda r: service.correct_data_context(
            r, by, reason=body.reason, domain=body.domain, datasheet=body.datasheet
        ),
    )
    await service.mark_stale_after_context(
        request.app.state, workspace.id, made["context"], made["replaced"]
    )
    return ok(made["context"])


@router.get("/skills", response_model=ApiResponse[list[dict[str, Any]]])
async def list_skills(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[dict[str, Any]]]:
    """The Skills the agents of this Workspace read, from the Skill Registry: the version each
    reads (pinned once read), its hash, and ``upgrade`` when a newer version is offered. Empty
    when they read none (the ablation ``LOGOS_AGENT_SKILLS=off``)."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=False)
    await db.commit()
    if skills_off(request.app.state):
        return ok([])
    return ok([e.item() for e in await skill_entries(request.app.state, workspace)])


@router.post("/skills/{name}/upgrade", response_model=ApiResponse[dict[str, Any]])
async def upgrade_skill(
    project_id: UUID,
    workspace_id: UUID,
    name: str,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """Accept the newer version of a pinned Skill: the Workspace pins it from now on, and the
    Study Record says so. Results built on reads of the old version do not change."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=True)
    await db.commit()
    state = request.app.state
    await skill_entries(state, workspace)
    async with study_writes(state, workspace.id) as writes:
        found = await skill_registry.entries(
            writes, workspace_id=workspace.id, project_id=project_id, stage=workspace.kind
        )
        entry = next((e for e in found if e.skill.name == name), None)
        if entry is None:
            raise APIError(404, "NOT_FOUND", "Skill was not found in this Workspace")
        before = entry.version.number
        after = await skill_registry.upgrade(writes, workspace.id, entry, principal.user.id)
        await append_record(
            writes,
            workspace.id,
            kind=SKILL_UPGRADED,
            payload={
                "name": name,
                "scope": entry.skill.scope,
                "from": before,
                "version": after.number,
                "sha256": after.sha256,
            },
            actor_kind="user",
            actor_user_id=principal.user.id,
        )
    return ok({"name": name, "from": before, "version": after.number, "sha256": after.sha256})


# ---- the cards of what was found and what is proposed -------------------------------------------


class Technical(BaseModel):
    text: str
    sources: list[dict[str, Any]]


class Levels(BaseModel):
    short: str = Field(description="One sentence.")
    paragraph: str
    technical: Technical


class FindingCard(BaseModel):
    id: str
    kind: str
    columns: list[str]
    observed: str
    numbers: dict[str, Any]
    readings: list[str] | None
    status: Literal["error", "signal", "unknown"]
    status_basis: str
    explanation: Levels
    missing: dict[str, str] = Field(description="For each null field, why it is null.")


class ProposalCard(BaseModel):
    id: str
    source: Literal["working_revision"]
    state: str
    what: dict[str, Any]
    tier: dict[str, Any]
    why: dict[str, Any] = Field(description="`reason`, and the `numbers` of the findings.")
    impact: dict[str, Any] | None
    risk: str | None
    alternatives: list[dict[str, Any]] | None
    question_effect: dict[str, Any] | None
    missing: dict[str, str] = Field(description="For each null field, why it is null.")


class Cards(BaseModel):
    findings: list[FindingCard]
    proposals: list[ProposalCard]
    missing: str | None = Field(description="Why the Study Record gave no card.")


@router.get("/cards", response_model=ApiResponse[Cards])
async def read_cards(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[Cards]:
    """A card for each finding (three levels of explanation) and for each step of the latest
    Working Revision."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=False)
    removed = await dossier.removed_steps(db, workspace)
    await db.commit()
    found = await _run(request, workspace, principal, lambda r: dossier.core_cards(r, removed))
    return ok(Cards(**found))
