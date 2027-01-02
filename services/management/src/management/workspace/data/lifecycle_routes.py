"""The routes of the dataset lifecycle: open a data Workspace from a version, change the steps of
its recipe (each change a new revision), preview and publish a revision, withdraw a version and
read its lineage.

A revision is a version of the Workspace's ``recipe`` object in the Study Record: it is read
through the Workspace's event stream (``/events``), like every other object, so it has no read
route of its own. Only counts, hashes, recipes and labels leave: never a row of data. A person
outside the project gets the same refusal as on the other routes of the project."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from contextlib import AsyncExitStack
from typing import Any, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, Request, Response
from fastapi.concurrency import run_in_threadpool
from logos_data.objects import Finding
from logos_dataset import compare as compare_core
from logos_dataset import notebook, review_pack
from logos_dataset.handoff import BROKEN, DECISION_EXITS, NOT_VERIFIED, UNREVIEWED
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.service import ensure_writable_project, require_project_access
from management.core.errors import APIError
from management.core.responses import ApiResponse, ErrorResponse, ok
from management.core.sessions import Principal, require_active_csrf, require_active_principal
from management.datasets.models import Dataset, DatasetVersion
from management.datasets.schemas import DatasetVersionItem
from management.datasets.service import require_dataset_reader, version_item
from management.db.session import get_db
from management.infra.file_store import discard
from management.workspace import exposure, kinds, objects, runs
from management.workspace import phases as phase_service
from management.workspace import review as reviews
from management.workspace.data import code, critic, dossier, lifecycle, service, store
from management.workspace.data.applied import STEP_APPLIED, record_applied
from management.workspace.data.jobs import KNOWN, at_revision, jobs_of, min_cell_of, refusal
from management.workspace.data.routes import _data_workspace, _run, _user
from management.workspace.data_use import use_of
from management.workspace.models import StudyRecord, Workspace
from management.workspace.opened import refuse_kept
from management.workspace.record import Actor, append_record, study_reads, study_writes

#: Mounted under the Workspace router's ``/projects``.
router = APIRouter(prefix="/{project_id}", tags=["dataset lifecycle"])

REFUSALS = {
    403: {"model": ErrorResponse, "description": "Not allowed in this project"},
    404: {"model": ErrorResponse, "description": "The project, Workspace or version was not found"},
}


class OpenWorkspace(BaseModel):
    version_id: UUID = Field(description="An `intake` or `published` version of the project.")
    purpose: Literal["explore", "predict_or_test", "describe", "prepare_for_others"] = Field(
        description=(
            "`explore`: describe or explore. `predict_or_test`: predict or test a hypothesis; "
            "the answer suggests a seal. `prepare_for_others`: prepare data to publish."
        )
    )
    outcome: str | None = Field(default=None, max_length=200)


class StepItem(BaseModel):
    id: str
    kind: str
    step_class: str
    columns: list[str]
    params: dict[str, Any]
    derived_from: list[str]
    findings: list[str] = Field(default_factory=list, description="The findings it answers.")
    reason: str
    proposed_by: str
    state: Literal["proposed", "approved", "rejected", "in_fold"] = Field(
        description=(
            "`in_fold`: it learns from other rows, so it never enters the table and the design "
            "stage fits it inside each fold."
        )
    )
    reviewer: str | None
    review_reason: str | None
    learns: Literal["data", "outcome"] | None = Field(
        description="Set when the step learns from other rows of the data or outcome."
    )
    learned_from: str | None
    locality: dict[str, Any]
    looks: int = Field(default=0, description="Looks at the outcome seen when it was proposed.")
    label: str | None = Field(
        default=None, description="Set when it was proposed after seeing the outcome."
    )
    evidence: list[str] = Field(
        default_factory=list,
        description="The record's objects that say the treatment is right (a column meaning, a "
        "document or its extract, a run, a finding): never one that read the outcome.",
    )
    basis: Literal["evidence", "assumption"] = Field(
        default="assumption",
        description="`assumption` when it cites no evidence: applied, it carries the assumption "
        "to the handoff as a limitation. An approval never changes it.",
    )
    approved_by: Literal["researcher", "agent"] | None = Field(
        default=None,
        description="Who approved it: the agent decides a change of format or of values on "
        "evidence, and what the Workspace's settings leave to it; the researcher the rest.",
    )


class RevisionItem(BaseModel):
    """One version of the Workspace's `recipe` object; in the event stream its record carries
    the same fields in `payload.data`."""

    object_id: str = Field(description="The Workspace's `recipe` object in the Study Record.")
    number: int = Field(description="The revision: the object's version.")
    opened_from_version_id: str
    purpose: str
    outcome: str | None = Field(description="The outcome declared when it was opened.")
    outcomes: list[str] = Field(
        default_factory=list,
        description="Every column declared an outcome in the Workspace, `outcome` first: no step "
        "sees one. Not in the event stream's `payload.data`.",
    )
    steps: list[StepItem]
    output_sha256: str | None = Field(
        description="Hash of the revision's table; null until it could be computed."
    )
    inputs: list[dict[str, Any]] = Field(
        default_factory=list,
        description="The other files the research line's table is made of, fixed when it "
        "opened: each `{version_id, dataset_id, role, label, output_sha256}`, `key` for a "
        "`lookup`. Empty for a line of one file.",
    )


class OpenedWorkspace(BaseModel):
    revision: RevisionItem
    claim_level: Literal["exploratory", "confirmatory"]
    seal_suggestion: dict[str, Any] | None = Field(
        description="For `predict_or_test`: a seal is suggested, and why."
    )
    warnings: list[dict[str, Any]] = Field(
        description="A `withdrawn` version (with its reason) or a `superseded` one."
    )


class StepAdd(BaseModel):
    kind: str = Field(min_length=1, max_length=60)
    columns: list[str] = Field(default_factory=list)
    params: dict[str, Any] = Field(default_factory=dict)
    findings: list[str] = Field(default_factory=list)
    derived_from: list[str] = Field(default_factory=list)
    evidence: list[str] = Field(
        default_factory=list,
        description="The record's objects that say the treatment is right; none: an assumption.",
    )
    reason: str = Field(min_length=1, max_length=4000)


class StepApproval(BaseModel):
    reason: str | None = Field(default=None, max_length=4000)


class StepRejection(BaseModel):
    reason: str = Field(min_length=1, max_length=4000)


class StepUndo(BaseModel):
    reason: str = Field(min_length=1, max_length=4000)


class Undone(BaseModel):
    revision: RevisionItem
    removed: list[str] = Field(
        description="The steps taken out: the undone one first, then the later steps that "
        "depended on it."
    )
    dependents: list[str] = Field(description="The later steps taken out with it.")


class Publication(BaseModel):
    restatement: str | None = Field(
        default=None,
        max_length=8000,
        description="In the researcher's own words: what this version did and what limits it "
        "still has. Optional.",
    )
    republish: bool = Field(
        default=False,
        description="Publish a revision that is already published again: the new version carries "
        "today's integrity checks and label. The same table replaces the old version and keeps "
        "its seal part; a different table is published beside it, the old one stays active. "
        "`source.republished_from` says which. For a version published under an older rule.",
    )


class PublishPreview(BaseModel):
    revision: int
    publication_review: dict[str, Any]
    output_sha256: str | None
    integrity_errors: list[dict[str, Any]] = Field(
        description="Each refuses the publication: `code` and `message`."
    )
    limitations: list[dict[str, Any]] = Field(
        description="Each goes into the label and refuses nothing: `code` and `text`."
    )
    claim_level: Literal["exploratory", "confirmatory"] = Field(
        description="`exploratory` without a held-out part sealed before any look."
    )
    seal: dict[str, Any] | None
    looks: int = Field(description="Reads of the outcome recorded as a Look.")
    looks_before_seal: int
    label: str


class Withdrawal(BaseModel):
    reason: str = Field(min_length=1, max_length=4000)


class WorkspaceUse(BaseModel):
    workspace_id: str
    name: str
    revision: int


class Lineage(BaseModel):
    version: DatasetVersionItem
    parent: DatasetVersionItem | None
    children: list[DatasetVersionItem]
    workspaces: list[WorkspaceUse]


async def _outcomes(db: AsyncSession, revision: lifecycle.Revision) -> list[str]:
    """Every column declared an outcome in the Workspace, the revision's outcome first."""
    return await lifecycle.outcomes(
        db, revision.workspace_id, revision.opened_from_version_id, revision.outcome
    )


def _revision_item(revision: lifecycle.Revision, outcomes: list[str]) -> RevisionItem:
    return RevisionItem(
        object_id=revision.object_id,
        number=revision.number,
        opened_from_version_id=str(revision.opened_from_version_id),
        purpose=revision.purpose,
        outcome=revision.outcome,
        outcomes=outcomes,
        steps=[StepItem(**step) for step in revision.steps],
        output_sha256=revision.output_sha256,
        inputs=revision.inputs,
    )


async def _project_version(db: AsyncSession, project_id: UUID, version_id: UUID) -> DatasetVersion:
    version = await db.get(DatasetVersion, version_id)
    dataset = None if version is None else await db.get(Dataset, version.dataset_id)
    if version is None or dataset is None or dataset.project_id != project_id:
        raise APIError(404, "NOT_FOUND", "Dataset version was not found")
    return version


async def _revision(db: AsyncSession, workspace: Workspace, number: int) -> lifecycle.Revision:
    found = await lifecycle.revision_at(db, workspace, number)
    if found is None:
        raise APIError(404, "NOT_FOUND", "Revision was not found")
    return found


async def _changed(
    request: Request,
    db: AsyncSession,
    principal: Principal,
    project_id: UUID,
    workspace_id: UUID,
    number: int,
    work,
) -> RevisionItem:
    """Run ``work`` (a change of the steps computed by the data core) from revision ``number``,
    which must be the latest; the answer is the revision it committed."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=True)
    lifecycle.ensure_latest(await lifecycle.latest_revision(db, workspace), number)
    await db.commit()
    try:
        await jobs_of(request.app.state).run(
            request.app.state, workspace.id, work, _user(principal), revision=number
        )
    except KNOWN as error:
        raise refusal(error) from error
    async with study_reads(request.app.state) as reads:
        made = await lifecycle.latest_revision(reads, await reads.get(Workspace, workspace.id))
        return _revision_item(made, await _outcomes(reads, made))


async def open_version(
    app_state,
    db: AsyncSession,
    principal: Principal,
    workspace: Workspace,
    version_id: UUID,
    purpose: str,
    outcome: str | None,
    inputs: list[dict[str, Any]] | None = None,
) -> tuple[lifecycle.Revision, list[str], list[dict]]:
    """Open ``workspace`` on a version of its project: revision 1 of its ``recipe`` object, with
    its outcomes and the warnings the version carries. Refused for a raw file (409
    ``VERSION_NOT_OPENABLE``) and for a Workspace already opened (409
    ``WORKSPACE_ALREADY_OPENED``). ``inputs``: the other files of the research line, kept by
    every revision (``lifecycle.Revision.inputs``). Commits ``db``'s reads before writing."""
    version = await _project_version(db, workspace.project_id, version_id)
    if version.kind not in lifecycle.OPENABLE and version.layout != "package":
        raise APIError(
            409,
            "VERSION_NOT_OPENABLE",
            "A raw file is not opened directly: open its intake, or a published version.",
        )
    if await lifecycle.recipe_id(db, workspace.id) is not None:
        raise APIError(409, "WORKSPACE_ALREADY_OPENED", "This Workspace is already open")
    others = [await db.get(DatasetVersion, UUID(str(x["version_id"]))) for x in inputs or []]
    await refuse_kept(db, workspace.project_id, [version, *others])
    warnings = lifecycle.warnings_for(version, await lifecycle.replacement(db, version))
    outcomes = await lifecycle.outcomes(db, workspace.id, version.id, outcome)
    output = await lifecycle.revision_output(app_state, db, version.id, [], outcomes, inputs)
    await db.commit()
    async with study_writes(app_state, workspace.id) as writes:
        held = await writes.get(Workspace, workspace.id)
        if await lifecycle.recipe_id(writes, held.id) is not None:
            raise APIError(409, "WORKSPACE_ALREADY_OPENED", "This Workspace is already open")
        first = lifecycle.Revision(
            object_id="",
            workspace_id=held.id,
            number=1,
            opened_from_version_id=version.id,
            purpose=purpose,
            outcome=outcome,
            steps=[],
            output_sha256=output,
            inputs=list(inputs or []),
        )
        made = await lifecycle.commit_revision(
            writes,
            held,
            None,
            first,
            _user(principal),
            f"opened from {version.kind} v{version.version_number}, purpose {purpose}",
        )
    return made, outcomes, warnings


@router.post(
    "/workspaces/{workspace_id}/data/open",
    status_code=201,
    response_model=ApiResponse[OpenedWorkspace],
    summary="Open a data Workspace from a dataset version",
    responses=REFUSALS,
)
async def open_workspace(
    project_id: UUID,
    workspace_id: UUID,
    body: OpenWorkspace,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[OpenedWorkspace]:
    """From an `intake` or a `published` version, never from a `raw` file (409
    `VERSION_NOT_OPENABLE`: open its intake). A `withdrawn` or `superseded` version opens with a
    warning. Commits revision 1 of the Workspace's `recipe` object, with no step. A Workspace is
    opened once; another line of work on the same version is another Workspace."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=True)
    made, outcomes, warnings = await open_version(
        request.app.state, db, principal, workspace, body.version_id, body.purpose, body.outcome
    )
    return ok(
        OpenedWorkspace(
            revision=_revision_item(made, outcomes),
            claim_level="exploratory",
            seal_suggestion=lifecycle.seal_suggestion(body.purpose),
            warnings=warnings,
        ),
        "Workspace opened",
    )


@router.post(
    "/workspaces/{workspace_id}/data/revisions/{number}/steps",
    status_code=201,
    response_model=ApiResponse[RevisionItem],
    summary="Add a step: the next revision",
    responses={**REFUSALS, 409: {"model": ErrorResponse, "description": "Not the latest"}},
)
async def add_step(
    project_id: UUID,
    workspace_id: UUID,
    number: int,
    body: StepAdd,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[RevisionItem]:
    """A step of the catalogue, proposed. `number` is the latest revision; the answer is the
    next one. A step chosen by the outcome is refused (422 `STEP_REFUSED`). A kind that learns
    from other rows is handed on to the fold at once (`in_fold`)."""
    by = str(principal.user.id)
    asked = body.model_dump()
    made = await _changed(
        request, db, principal, project_id, workspace_id, number,
        lambda r: service.propose(r, by, **asked),
    )  # fmt: skip
    return ok(made, "Step added")


@router.delete(
    "/workspaces/{workspace_id}/data/revisions/{number}/steps/{step_id}",
    response_model=ApiResponse[RevisionItem],
    summary="Remove a step: the next revision",
    responses=REFUSALS,
)
async def remove_step(
    project_id: UUID,
    workspace_id: UUID,
    number: int,
    step_id: str,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[RevisionItem]:
    made = await _changed(
        request, db, principal, project_id, workspace_id, number,
        lambda r: service.remove(r, step_id),
    )  # fmt: skip
    return ok(made, "Step removed")


@router.post(
    "/workspaces/{workspace_id}/data/revisions/{number}/steps/{step_id}/undo",
    response_model=ApiResponse[Undone],
    summary="Undo a step: the next revision without it and the steps that depend on it",
    responses={**REFUSALS, 409: {"model": ErrorResponse, "description": "Not the latest"}},
)
async def undo_step(
    project_id: UUID,
    workspace_id: UUID,
    number: int,
    step_id: str,
    body: StepUndo,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[Undone]:
    """The Working Revision is where steps live: undoing one commits a new revision without it
    and without the later steps that depend on it (listed in `dependents`); no revision is
    deleted, and what was built on the revision before goes stale. The Study Record says who
    undid it, when and why."""
    removed: list[str] = []
    made = await _changed(
        request, db, principal, project_id, workspace_id, number,
        lambda r: removed.extend(service.undo(r, step_id)),
    )  # fmt: skip
    async with study_writes(request.app.state, workspace_id) as writes:
        await append_record(
            writes,
            workspace_id,
            kind=lifecycle.UNDONE,
            payload={
                "summary": f"Undid step {step_id}"
                + (f" and {len(removed) - 1} steps that depend on it" if len(removed) > 1 else "")
                + f": {body.reason}",
                "step_id": step_id,
                "removed": removed,
                "dependents": removed[1:],
                "reason": body.reason,
                "from_revision": number,
                "revision": made.number,
            },
            actor_kind="user",
            actor_user_id=principal.user.id,
            refs=[
                objects.ref(lifecycle.RECIPE, made.object_id, number),
                objects.ref(lifecycle.RECIPE, made.object_id, made.number),
            ],
        )
    return ok(
        Undone(revision=made, removed=removed, dependents=removed[1:]),
        "Step undone",
    )


@router.post(
    "/workspaces/{workspace_id}/data/revisions/{number}/steps/{step_id}/approve",
    response_model=ApiResponse[RevisionItem],
    summary="Approve a step: the next revision",
    responses=REFUSALS,
)
async def approve_step(
    project_id: UUID,
    workspace_id: UUID,
    number: int,
    step_id: str,
    body: StepApproval,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[RevisionItem]:
    """The row-locality test runs on the exploration rows of the table the step applies to. A
    step that learns from other rows is handed on to the fold (`in_fold`, `learns`) and never
    enters the table; one proposed after seeing the outcome needs the reviewer's reason."""
    by = str(principal.user.id)
    await _data_workspace(db, principal, project_id, workspace_id, write=True)
    approved: dict[str, Any] = {}

    def work(record):
        done = service.approve(record, step_id, by, body.reason)
        approved.update(done)
        return done

    made = await _changed(request, db, principal, project_id, workspace_id, number, work)
    await record_applied(
        request.app.state, workspace_id, approved.get("applied"),
        actor_kind="user", actor_user_id=principal.user.id,
    )  # fmt: skip
    return ok(made, "Step approved")


@router.post(
    "/workspaces/{workspace_id}/data/revisions/{number}/steps/{step_id}/reject",
    response_model=ApiResponse[RevisionItem],
    summary="Reject a step, with why: the next revision",
    responses=REFUSALS,
)
async def reject_step(
    project_id: UUID,
    workspace_id: UUID,
    number: int,
    step_id: str,
    body: StepRejection,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[RevisionItem]:
    """The step stays in the revision as `rejected`, with the reason; it never enters the
    table."""
    by = str(principal.user.id)
    made = await _changed(
        request, db, principal, project_id, workspace_id, number,
        lambda r: service.reject(r, step_id, by, body.reason),
    )  # fmt: skip
    return ok(made, "Step rejected")


def _held_back(readiness: dict[str, Any] | None) -> list[dict[str, Any]]:
    """The limitation that names the conditions which keep the version from the next level."""
    levels = (readiness or {}).get("levels") or []
    short = next((x for x in levels if not x["reached"]), None)
    if short is None:
        return []
    # the phases' own conditions lower no level, and stand on the label one by one
    failing = [c for c in short["conditions"] if not c["holds"] and c["name"] != "phase_exits_met"]
    return [
        {
            "code": "level_held_back",
            "text": f"ready for {readiness['level']}, not for {short['level']}: "
            + "; ".join(c["why"] for c in failing),
            "conditions": [c["name"] for c in failing],
        }
    ]


async def _verified(
    app_state,
    workspace: Workspace,
    principal: Principal,
    assessment: lifecycle.Assessment,
    publishing: bool,
) -> None:
    """A version the next stages build on is a verified one. The Verify phase is read the way the
    phases read it: a recipe no verification ran on, or whose rebuild or steps do not hold, is an
    integrity error of the publication; a critique not done is a limitation its label carries,
    as is what the verification found unclean (the quality card holds it). When ``publishing``, a
    verification older than a decision is made again first."""
    if publishing:
        await jobs_of(app_state).run(
            app_state, workspace.id, service.verify_newer_decisions, _user(principal), size=None
        )
    read = await phase_service.progress(app_state, workspace, Actor("user", principal.user.id))
    # the claim the label states is the level the handoff reaches, which the next stages read
    readiness, handed = await jobs_of(app_state).run(
        app_state, workspace.id, service.readiness_of, _user(principal)
    )
    assessment.claim_level = lifecycle.claim_of(assessment.claim_level, readiness)
    assessment.limitations.extend([*handed, *_held_back(readiness)])
    owed = [
        c for p in read["phases"] for c in p["exit"] if c["key"] in DECISION_EXITS and not c["met"]
    ]
    if owed:
        # carried on the label, never an error: the researcher reads them and decides
        assessment.limitations.append(
            {
                "code": "decision_missing",
                "text": f"{len(owed)} decisions not made: "
                + "; ".join(f"{c['text']} ({c['why']})" for c in owed),
                "conditions": [c["key"] for c in owed],
            }
        )
    verify = next(p for p in read["phases"] if p["key"] == "verify")
    for c in verify["exit"]:
        if c["key"] == "critique" and c["state"] == "na":  # nobody asked for one, or none could be
            assessment.limitations.append({"code": "verify_critique", "text": c["why"]})
        if c["met"] or not c["minimum"]:
            continue
        if c["key"] == "verified" and c["why"] == NOT_VERIFIED:
            assessment.errors.append(
                {"code": "not_verified", "message": f"The version is not verified: {c['text']}"}
            )
        elif c["key"] == "verified" and c["why"].startswith(BROKEN):
            assessment.errors.append(
                {"code": "verification_broken", "message": f"The verification: {c['why']}"}
            )
        else:
            assessment.limitations.append(
                {"code": f"verify_{c['key']}", "text": f"{c['text']}: {c['why']}"}
            )


async def _assessed(
    app_state,
    db: AsyncSession,
    principal: Principal,
    project_id: UUID,
    workspace_id: UUID,
    number: int,
    *,
    rebuild: bool,
) -> tuple[Workspace, lifecycle.Revision, lifecycle.Assessment, str]:
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=rebuild)
    revision = await _revision(db, workspace, number)
    assessment = await lifecycle.assess(db, app_state, workspace, revision, rebuild=rebuild)
    await _verified(app_state, workspace, principal, assessment, publishing=rebuild)
    if unread := (await exposure.personal_now(db, workspace)).unread:
        assessment.limitations.append({
            "code": "personal_columns_unread",
            "text": "nobody has said whether these columns hold personal data, so no assistant "
                    f"reads them: {', '.join(sorted(unread))}",
        })  # fmt: skip
    parent = await db.get(DatasetVersion, revision.opened_from_version_id)
    dataset = await db.get(Dataset, parent.dataset_id)
    newest = await db.scalar(
        select(DatasetVersion.version_number)
        .where(DatasetVersion.dataset_id == dataset.id, DatasetVersion.kind == "published")
        .order_by(DatasetVersion.version_number.desc())
        .limit(1)
    )
    label = assessment.label(
        dataset, int(newest or 0) + 1, parent, len(lifecycle.recipe_of(revision.steps))
    )
    return workspace, revision, assessment, label


@router.get(
    "/workspaces/{workspace_id}/data/steps/applied",
    response_model=ApiResponse[list[dict[str, Any]]],
    summary="Each approved cleaning step with what was predicted and what verification found",
)
async def applied_steps(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[dict[str, Any]]]:
    """The ``step.applied`` records of the Workspace, newest last, each with ``actual``: what the
    latest verification says of the findings the step answered (``fixed``, ``still_present``,
    ``not_rechecked``), or null before a verification or for a step since undone."""
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=False)
    rows = list(
        await db.scalars(
            select(StudyRecord)
            .where(StudyRecord.workspace_id == workspace.id, StudyRecord.kind == STEP_APPLIED)
            .order_by(StudyRecord.seq)
        )
    )
    await db.commit()
    outcomes = await _run(request, workspace, principal, service.step_outcomes)
    by_step = (outcomes or {}).get("steps") or {}
    items = []
    for row in rows:
        payload = dict(row.payload or {})
        items.append(
            {
                **payload,
                "recorded_at": row.created_at.isoformat() if row.created_at else None,
                "actual": by_step.get(payload.get("step_id")),
                "verification": (outcomes or {}).get("verification"),
            }
        )
    return ok(items)


@router.get(
    "/workspaces/{workspace_id}/data/revisions/{number}/publish-preview",
    response_model=ApiResponse[PublishPreview],
    summary="What publishing a revision would meet: integrity errors and quality limitations",
    responses=REFUSALS,
)
async def preview_publication(
    project_id: UUID,
    workspace_id: UUID,
    number: int,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[PublishPreview]:
    """Both lists before the button: the integrity errors that would refuse it, and the
    limitations the label would carry, with the claim level and the seal. The rebuild in a new
    process runs only on publishing."""
    workspace, revision, assessment, label = await _assessed(
        request.app.state, db, principal, project_id, workspace_id, number, rebuild=False
    )
    seal = assessment.seal
    gate = critic.publication_review(await critic.state_of(request.app.state, workspace))
    return ok(
        PublishPreview(
            revision=revision.number,
            publication_review=gate,
            output_sha256=assessment.output_sha256,
            integrity_errors=assessment.errors,
            limitations=assessment.limitations,
            claim_level=assessment.claim_level,
            seal=None
            if seal.seal is None
            else {"id": seal.seal.id, "method": seal.seal.method, "late": seal.late},
            looks=len(seal.looks),
            looks_before_seal=len(seal.looks_before_seal),
            label=label,
        )
    )


class PublishBlocked(APIError):
    """Integrity errors refuse the publication: each ``{"code", "message"}``, answered as 409
    ``PUBLISH_BLOCKED`` with one ``error.details`` item per error."""

    def __init__(self, errors: list[dict[str, str]]):
        self.errors = errors
        super().__init__(
            409,
            "PUBLISH_BLOCKED",
            "Integrity errors refuse this publication: "
            + "; ".join(f"{e['message']} ({e['code']})" for e in errors),
            reason="integrity_errors",
            details=[{"field": e["code"], "message": e["message"]} for e in errors],
        )


async def _of_revision(
    app_state, db, held: Workspace, latest: lifecycle.Revision, work: Callable[[Any], Any]
) -> Any:
    """``work`` on the record of ``held`` at its revision ``latest``, in a thread: it may build the
    clean table, with the steps written as code run in the sandbox."""
    record = await store.load(db, app_state, held)
    await at_revision(app_state, db, record, latest)
    with code.sandboxed(app_state):
        return await run_in_threadpool(work, record)


async def contract_now(
    app_state, db, held: Workspace, latest: lifecycle.Revision, restatement: str | None
) -> dict[str, Any]:
    """What publishing revision ``latest`` would hand on now, by the one rule of its review."""
    reviewed = await reviewed_terms(db, held, restatement)
    contract = await _of_revision(app_state, db, held, latest, service.research_contract)
    if contract:
        reviewed(contract)
    return contract


async def same_contract(
    db, held: Workspace, version: DatasetVersion, contract: dict[str, Any]
) -> bool:
    """Whether ``version`` handed on all the next stage would read in ``contract``."""
    frozen = await lifecycle.frozen_contract(db, held.id, version)
    was, is_ = service.handed(frozen or {}, json.loads(json.dumps(contract, default=str)))
    return was == is_


async def _publishable(
    app_state, db: AsyncSession, principal: Principal, project_id: UUID, workspace_id: UUID, number
) -> tuple[Workspace, lifecycle.Revision, lifecycle.Assessment, UUID]:
    """Revision ``number``, the latest, rebuilt and assessed with no integrity error, and the
    dataset it publishes into. 409 ``PUBLISH_BLOCKED`` on an integrity error."""
    opened = await _data_workspace(db, principal, project_id, workspace_id, write=True)
    # the Verify phase is read on the latest revision: only that one is published
    lifecycle.ensure_latest(await lifecycle.latest_revision(db, opened), number)
    workspace, revision, assessment, _ = await _assessed(
        app_state, db, principal, project_id, workspace_id, number, rebuild=True
    )
    parent = await db.get(DatasetVersion, revision.opened_from_version_id)
    dataset_id = parent.dataset_id
    await db.commit()
    if assessment.errors:
        raise PublishBlocked(assessment.errors)
    # what the steps made of the personal columns is kept from the models as they are
    personal, made = await jobs_of(app_state).run(
        app_state, workspace_id, lambda r: (r.personal, service.concealed(r)),
        Actor("user", principal.user.id, None),
    )  # fmt: skip
    if not personal.unread:
        assessment.personal = made
    return workspace, revision, assessment, dataset_id


async def _hand_on(
    app_state,
    writes: AsyncSession,
    held: Workspace,
    revision: lifecycle.Revision,
    assessment: lifecycle.Assessment,
    principal: Principal,
    request_id: str | None,
    restatement: str,
    cleanup: AsyncExitStack,
    *,
    republish: bool = False,
    first: Callable[[], Awaitable[Any]] | None = None,
) -> tuple[DatasetVersion, bool]:
    """Publish an assessed revision under the Workspace's lock, whoever asks: the button, the
    assistant's approved request, or the end of a Run. A revision published before is published
    again when what the next stage reads of it changed since, or on ``republish``; else the
    version it has is given back, with False. ``first`` runs before anything is published."""
    # checked again under the lock: the contract frozen is the one of the revision verified, and
    # the seal and the outcomes are those it was assessed with (``runs.until_current``)
    latest = lifecycle.ensure_latest(await lifecycle.latest_revision(writes, held), revision.number)
    again = await lifecycle.published_of_revision(writes, held, revision.number)
    contract = await contract_now(app_state, writes, held, latest, restatement)
    if again and not republish and await same_contract(writes, held, again, contract):
        return again, False
    await lifecycle.ensure_current(writes, held, revision, assessment)
    if first is not None:
        await first()
    with code.sandboxed(app_state):  # the sealed rows are followed through the steps again
        version = await lifecycle.publish(
            writes, app_state.file_store, held, revision, assessment, principal.user.id,
            request_id, contract=contract, again=again,
        )  # fmt: skip
    cleanup.push_async_callback(discard, app_state.file_store, version.storage_key)
    if part := version.source_details.get("seal_part"):
        cleanup.push_async_callback(discard, app_state.file_store, part["storage_key"])
    if restatement:
        await append_record(
            writes,
            held.id,
            kind="publish.restatement",
            payload={
                "summary": (
                    "You restated in your own words what this version did and what limits it."
                ),
                "text": restatement,
                "revision": revision.number,
                "version_id": str(version.id),
                "for_instructor": True,
            },
            actor_kind="user",
            actor_user_id=principal.user.id,
            refs=[objects.ref("dataset_version", str(version.id), None)],
        )
    return version, True


async def prepare_completion(
    app_state, db, workspace, principal, revision, restatement, request_id
):
    if revision is None:
        raise APIError(422, "REVISION_REQUIRED", "Select the revision to finish")
    _, assessed, assessment, dataset_id = await _publishable(
        app_state, db, principal, workspace.project_id, workspace.id, revision
    )

    async def publish(writes, held, run, cleanup) -> bool:
        await _hand_on(
            app_state, writes, held, assessed, assessment, principal, request_id,
            (restatement or "").strip(), cleanup,
        )  # fmt: skip
        return True

    return runs.PreparedCompletion(publish, dataset_id)


@runs.until_current
async def publish_revision_as(
    app_state,
    db: AsyncSession,
    principal: Principal,
    project_id: UUID,
    workspace_id: UUID,
    number: int,
    restatement: str,
    request_id: str | None,
    *,
    republish: bool = False,
) -> tuple[DatasetVersion, bool]:
    """Publish revision ``number`` as ``principal`` (``_hand_on``): what the publish route does,
    and an approved request of the agent (the researcher who approved is the publisher)."""
    workspace, revision, assessment, dataset_id = await _publishable(
        app_state, db, principal, project_id, workspace_id, number
    )
    async with AsyncExitStack() as cleanup:
        async with study_writes(app_state, workspace.id) as writes:
            project, _ = await require_project_access(
                writes, principal, project_id, contribute=True
            )
            ensure_writable_project(project)
            held = await writes.get(Workspace, workspace.id)
            await writes.get(Dataset, dataset_id, with_for_update=True)
            version, made = await _hand_on(
                app_state, writes, held, revision, assessment, principal, request_id, restatement,
                cleanup, republish=republish,
            )  # fmt: skip
        cleanup.pop_all()
    if made:
        await kinds.data_published(app_state, project_id, principal.user.id)
    return version, made


async def refused_now(app_state, db, principal, project_id, workspace_id, number) -> str | None:
    """Why publishing revision ``number`` would be refused as it stands, read before anyone is
    asked for it: a refusal after their yes has them asked twice."""
    try:
        # publishing verifies a version older than a decision again: what that finds is read now
        await jobs_of(app_state).run(
            app_state, workspace_id, service.verify_newer_decisions, _user(principal), size=None
        )
        workspace, revision, assessment, _ = await _assessed(
            app_state, db, principal, project_id, workspace_id, number, rebuild=False
        )
        record = await store.load(db, app_state, workspace)
        await at_revision(app_state, db, record, revision)
        if assessment.errors:
            raise PublishBlocked(assessment.errors)
        await reviewed_terms(db, workspace, None)
    except APIError as error:
        return error.message
    return None


async def changed_since_agreed(
    app_state, db, workspace: Workspace, number: int, steps_approved: bool = False
) -> list[str] | None:
    """What publishing revision ``number`` would hand on that the person did not agree to with the
    version published before (``service.changed_to_agree``), in words; None when none was."""
    published = await lifecycle.published_of_revision(db, workspace, number)
    before = published or await lifecycle.published_of_revision(db, workspace, None)
    if before is None:
        return None
    changed = [] if published or steps_approved else ["the table itself"]
    latest = await lifecycle.latest_revision(db, workspace)
    if await _of_revision(app_state, db, workspace, latest, service.decided_since_verified):
        # publishing verifies it again first
        return [*changed, "a decision made after the last check"]
    try:
        contract = await contract_now(app_state, db, workspace, latest, None)
    except APIError:  # its review is not done: the publication says what is missing
        return [*changed, "a review that is not finished"]
    frozen = await lifecycle.frozen_contract(db, workspace.id, before)
    return changed + service.changed_to_agree(
        frozen or {}, json.loads(json.dumps(contract, default=str)), steps_approved
    )


async def reviewed_terms(writes, held, restatement: str | None):
    """The one rule every path that publishes a revision follows: no open blocker of a review
    stands, and where the study ends at Data (``critic.ends_here``) an independent review is
    complete. Elsewhere the plan and the conclusion are reviewed, and a version nobody reviewed
    says so. A review started again and failed again (``unavailable``) holds nothing: the version
    goes on with that as its limitation. Returns what puts the review into the contract: its
    findings, its state, and its limitations, a review by the agent's own model among them."""
    review = await critic.latest(writes, held)
    if await critic.ends_here(writes, held) and (review is None or review["state"] == "failed"):
        raise APIError(
            409, "REVIEW_REQUIRED",
            "This table is made for others to use, so an independent review comes first. If it "
            "runs, end the turn: its answer comes by itself. If not, verify again, which starts it",
        )  # fmt: skip
    if review is None:

        def unreviewed(contract: dict[str, Any]) -> None:
            contract["critic_findings"] = []
            contract["critic_review"] = {"object_id": None, "version": None,
                                         "state": "not_reviewed", "repair_note": None}  # fmt: skip
            contract["limitations"].append(
                {"id": "critique:0", "kind": "critique", "text": UNREVIEWED[None], "columns": []}
            )

        return unreviewed
    # a review of the version before still speaks for what it read
    changed = review["object_id"] is not None and review["state"] not in critic.ENDED
    findings = review["points"]
    reviews.require_clear(critic.open_blockers(review))
    state = review["critique"]["state"]
    limits = list(review["limitations"])
    if state == "not_independent":
        limits.append("The final review ran on the agent's own model, so it is not independent.")

    def into(contract: dict[str, Any]) -> None:
        contract["critic_findings"] = findings
        contract["critic_review"] = {
            "object_id": review["object_id"],
            "version": review["version"],
            "state": "repaired" if changed else state,
            "repair_note": restatement if changed else None,
        }
        contract["limitations"].extend(
            {"id": f"{review['object_id'] or 'critique'}:{index}", "kind": "critique",
             "text": limit, "columns": []}
            for index, limit in enumerate(limits)
        )  # fmt: skip

    return into


@router.post(
    "/workspaces/{workspace_id}/data/revisions/{number}/publish",
    status_code=201,
    response_model=ApiResponse[DatasetVersionItem],
    summary="Publish a revision as a dataset version",
    responses={
        **REFUSALS,
        409: {
            "model": ErrorResponse,
            "description": (
                "`PUBLISH_BLOCKED`: `error.details` lists each integrity error (`field` is its "
                "code, `message` what to fix)"
            ),
        },
    },
)
async def publish_revision(
    project_id: UUID,
    workspace_id: UUID,
    number: int,
    request: Request,
    body: Publication | None = None,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
):
    """The researcher may say in their own words what this version did and what limits it still
    has (`restatement`, optional, never graded); it goes into the Study Record.
    The Platform reads the parent again, applies the recipe in a new process and lists the
    integrity errors: any of them refuses the publication (409). Without one: a `published`
    version with its direct parent, recipe, `output_sha256`, frozen table and quality label; the
    older published versions of the same line become `superseded` and the Workspaces on them are
    told their input is stale. Every publication belongs to a Run: with none open, one is opened
    for it alone and completed with it, so what it published can be linked at once.
    A revision already published is published again when what the next stage reads of it changed
    since (a decision, a verification), or when `republish` is set, as a version published under
    an older rule needs; else the version it has is given back and `message` says so. The same
    table supersedes the old version and keeps its seal part; a table that came out different is
    published beside it (nothing superseded, no Workspace told its input is stale), and `message`
    and `source.republished_from` say how it differs."""
    restatement = ((body.restatement if body else None) or "").strip()
    version, made = await publish_revision_as(
        request.app.state, db, principal, project_id, workspace_id, number, restatement,
        getattr(request.state, "request_id", None), republish=bool(body and body.republish),
    )  # fmt: skip
    if not made:
        return ok(
            version_item(version),
            f"Revision {number} is already published as v{version.version_number}: nothing the "
            "next stage reads changed since",
        )
    again = (version.source_details or {}).get("republished_from")
    if again is None:
        return ok(version_item(version), "Version published")
    if again["same_table"]:
        said = f"Published again: the same table as v{again['version_number']}, which it replaces"
    else:
        rows = again["rows"]
        said = (
            f"Published beside v{again['version_number']}, which stays active: the table "
            f"differs ({rows['before']} rows before, {rows['after']} now; columns added "
            f"{again['columns_added'] or 'none'}, removed {again['columns_removed'] or 'none'}). "
            "Choose the version to use."
        )
    return ok(version_item(version), said)


@router.post(
    "/datasets/{dataset_id}/versions/{version_id}/withdraw",
    response_model=ApiResponse[DatasetVersionItem],
    summary="Withdraw a dataset version",
    responses={**REFUSALS, 409: {"model": ErrorResponse, "description": "Already withdrawn"}},
)
async def withdraw_version(
    project_id: UUID,
    dataset_id: UUID,
    version_id: UUID,
    body: Withdrawal,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[DatasetVersionItem]:
    """Marks the version `withdrawn` with the reason, changing nothing else; audited. Every
    Workspace opened from it gets an `input.withdrawn` record with the reason in its stream."""
    project, _ = await require_project_access(db, principal, project_id, contribute=True)
    ensure_writable_project(project)
    version = await _project_version(db, project_id, version_id)
    if version.dataset_id != dataset_id:
        raise APIError(404, "NOT_FOUND", "Dataset version was not found")
    await db.commit()
    async with study_writes(request.app.state, version_id) as writes:
        version = await writes.get(DatasetVersion, version_id, with_for_update=True)
        if use_of(version) == "withdrawn":
            raise APIError(409, "VERSION_WITHDRAWN", "This version is already withdrawn")
        await lifecycle.withdraw(
            writes,
            version,
            body.reason.strip(),
            principal.user.id,
            getattr(request.state, "request_id", None),
        )
        await writes.flush()
        item = version_item(version)
    return ok(item, "Version withdrawn")


@router.get(
    "/datasets/{dataset_id}/versions/{version_id}/lineage",
    response_model=ApiResponse[Lineage],
    summary="A version's direct parent, its children and the Workspaces working on it",
    responses=REFUSALS,
)
async def read_lineage(
    project_id: UUID,
    dataset_id: UUID,
    version_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[Lineage]:
    """Only the direct parent is kept: walk back through the parents for the ancestors."""
    await require_dataset_reader(db, principal, project_id)
    version = await _project_version(db, project_id, version_id)
    if version.dataset_id != dataset_id:
        raise APIError(404, "NOT_FOUND", "Dataset version was not found")
    parent = (
        None
        if version.parent_version_id is None
        else await db.get(DatasetVersion, version.parent_version_id)
    )
    children = await db.scalars(
        select(DatasetVersion)
        .where(DatasetVersion.parent_version_id == version.id)
        .order_by(DatasetVersion.created_at)
    )
    uses = []
    for workspace_id, recipe in (await lifecycle.opened_from(db, version)).items():
        workspace = await db.get(Workspace, workspace_id)
        latest = await objects.latest_version(db, project_id, recipe)
        uses.append(
            WorkspaceUse(workspace_id=str(workspace.id), name=workspace.name, revision=int(latest))
        )
    return ok(
        Lineage(
            version=version_item(version),
            parent=None if parent is None else version_item(parent),
            children=[version_item(child) for child in children],
            workspaces=uses,
        )
    )


# ---- what a student hands over: comparison, Methods, notebook, instructor's zip -----------------


class RevisionComparison(BaseModel):
    a: int
    b: int
    what: dict[str, Any] = Field(description="Steps added, removed, changed; schema, rows, cells.")
    impact: dict[str, Any] = Field(description="Cells and distributions; never the outcome's.")
    why: list[dict[str, Any]]
    who: list[dict[str, Any]]


class Ref(BaseModel):
    kind: str
    id: str
    version: int | None


class Sentence(BaseModel):
    text: str
    refs: list[Ref]


class DefenceQuestion(BaseModel):
    question: str
    answer: str | None
    refs: list[Ref]
    missing: str | None


class ExplainedHandoff(BaseModel):
    revision: int
    handoff: dict[str, Any] | None = Field(description="The document of `data/handoff`.")
    handoff_missing: str | None
    methods: list[Sentence]
    defence_questions: list[DefenceQuestion]
    limitations: list[dict[str, Any]]


async def _read(
    db: AsyncSession, principal: Principal, project_id: UUID, workspace_id: UUID, number: int
) -> tuple[Workspace, lifecycle.Revision]:
    workspace = await _data_workspace(db, principal, project_id, workspace_id, write=False)
    return workspace, await _revision(db, workspace, number)


async def _handoff(
    request: Request, db: AsyncSession, workspace: Workspace, principal: Principal
) -> tuple[dict[str, Any] | None, str | None]:
    items = await lifecycle.core_items(db, workspace.id)
    await db.commit()
    # a step proposed before any check keeps the table's layer 1, not its findings
    if not any(isinstance(i, Finding) for i in items):
        return None, "no checks have run yet"
    return await _run(request, workspace, principal, service.handoff), None


def _applied(step: dict[str, Any]) -> bool:
    return step["state"] == "approved"


@router.get(
    "/workspaces/{workspace_id}/data/revisions/{a}/compare/{b}",
    response_model=ApiResponse[RevisionComparison],
    summary="Compare two revisions: what differs, how much, why, who approved",
    responses=REFUSALS,
)
async def compare_revisions(
    project_id: UUID,
    workspace_id: UUID,
    a: int,
    b: int,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[RevisionComparison]:
    workspace, first = await _read(db, principal, project_id, workspace_id, a)
    second = await _revision(db, workspace, b)
    frame = await dossier.parent_frame(request.app.state, db, first)
    # the table of a revision is its parent plus its approved steps
    steps_a = [s for s in await dossier.revision_steps(db, workspace, first) if _applied(s)]
    steps_b = [s for s in await dossier.revision_steps(db, workspace, second) if _applied(s)]
    outcomes = await _outcomes(db, second)
    min_cell = await min_cell_of(request.app.state, db, workspace.id)
    with code.sandboxed(request.app.state):
        made = await run_in_threadpool(
            compare_core.compare, frame, outcomes, steps_a, steps_b, min_cell=min_cell
        )
    return ok(RevisionComparison(a=a, b=b, **made))


@router.get(
    "/workspaces/{workspace_id}/data/revisions/{number}/explained-handoff",
    response_model=ApiResponse[ExplainedHandoff],
    summary="The handoff with its Methods paragraph and the questions to be able to answer",
    responses=REFUSALS,
)
async def explained_handoff(
    project_id: UUID,
    workspace_id: UUID,
    number: int,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[ExplainedHandoff]:
    workspace, revision = await _read(db, principal, project_id, workspace_id, number)
    study, records = await dossier.study(request.app.state, db, workspace, revision)
    document, missing = await _handoff(request, db, workspace, principal)
    return ok(
        ExplainedHandoff(
            revision=number,
            handoff=document,
            handoff_missing=missing,
            methods=review_pack.methods(study, records),
            defence_questions=review_pack.defence_questions(study, records),
            limitations=records.limitations,
        )
    )


def _download(content: bytes, media_type: str, name: str) -> Response:
    return Response(
        content,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{name}"'},
    )


@router.get(
    "/workspaces/{workspace_id}/data/revisions/{number}/notebook",
    summary="The revision as a notebook that rebuilds it from the raw file",
    response_class=Response,
    responses={**REFUSALS, 200: {"content": {"application/x-ipynb+json": {}}}},
)
async def export_notebook(
    project_id: UUID,
    workspace_id: UUID,
    number: int,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> Response:
    workspace, revision = await _read(db, principal, project_id, workspace_id, number)
    study, _ = await dossier.study(request.app.state, db, workspace, revision)
    return _download(
        json.dumps(notebook.build(study), ensure_ascii=False, indent=1).encode(),
        "application/x-ipynb+json",
        f"revision-{number}.ipynb",
    )


@router.get(
    "/workspaces/{workspace_id}/data/revisions/{number}/review-pack",
    summary="The instructor's zip of a revision",
    response_class=Response,
    responses={**REFUSALS, 200: {"content": {"application/zip": {}}}},
)
async def export_review_pack(
    project_id: UUID,
    workspace_id: UUID,
    number: int,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> Response:
    workspace, revision = await _read(db, principal, project_id, workspace_id, number)
    study, records = await dossier.study(request.app.state, db, workspace, revision)
    document, missing = await _handoff(request, db, workspace, principal)
    content = await run_in_threadpool(review_pack.pack, study, records, document, missing)
    return _download(content, "application/zip", f"revision-{number}-review.zip")
