"""The routes of a question Workspace: the progress of the nine phases; the questions (proposed,
edited, their threats named, one chosen by a person); the hypotheses; a source card's quote
checked against the full text the researcher read; the decisions a person
makes at a stop (goal, domain, sensitive, ethics, gap, theory, rivals); the independent critique;
the handoff to the design stage (previewed, then made); and the change of phase.

The question stage reads the project's data Workspace directly (its record and the readiness of
its clean version) and writes only to its own Workspace. No route returns a row of data."""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import Callable
from typing import Any, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, Query, Request
from logos_question import (
    canvas,
    cards,
    data_view,
    decisions,
    framing,
    handoff,
    outputs,
    phases,
    proposals,
    review,
    sources,
)
from logos_question import library as qlibrary
from logos_question.families import Family
from logos_question.handoff import HandoffRefused
from logos_question.objects import (
    Applies,
    Chain,
    Decision,
    DecisionOption,
    Handed,
    Prediction,
    QuestionSource,
    RiskOfBias,
    Sesoi,
    Stopped,
)
from pydantic import BaseModel, Field, model_validator
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.service import ensure_writable_project, require_project_access
from management.core.errors import APIError
from management.core.responses import ApiResponse, ok
from management.core.sessions import Principal, require_active_csrf, require_active_principal
from management.db.session import get_db
from management.workspace.data.store import Actor
from management.workspace.models import Workspace
from management.workspace.question import critic, library, store
from management.workspace.record import study_reads, study_writes

#: Mounted under the Workspace router's ``/projects``.
router = APIRouter(
    prefix="/{project_id}/workspaces/{workspace_id}/question", tags=["workspace question"]
)

Item = ApiResponse[dict[str, Any]]


class QuestionProposal(BaseModel):
    text: str = Field(min_length=1, max_length=4000)
    source: QuestionSource = "researcher"
    why_it_matters: str = Field(default="", max_length=4000)
    sources: list[str] = Field(default=[], max_length=20)
    kind: str = Field(min_length=1, max_length=100)
    family: Family
    unit: str = Field(default="", max_length=400)
    population: str = Field(default="", max_length=4000)
    targets: dict[str, list[str]] = Field(default_factory=dict)
    done_when: str = Field(default="", max_length=4000)


class QuestionEdit(BaseModel):
    """The fields a person changes; the others stay. A change of meaning loses the choice."""

    text: str | None = Field(default=None, min_length=1, max_length=4000)
    why_it_matters: str | None = Field(default=None, max_length=4000)
    sources: list[str] | None = Field(default=None, max_length=20)
    kind: str | None = Field(default=None, min_length=1, max_length=100)
    family: Family | None = None
    unit: str | None = Field(default=None, max_length=400)
    population: str | None = Field(default=None, max_length=4000)
    targets: dict[str, list[str]] | None = None
    done_when: str | None = Field(default=None, max_length=4000)
    measurement_validity: dict[str, str] | None = None


class Threats(BaseModel):
    threats: list[str] = Field(default_factory=list, max_length=50)
    rivals: list[str] = Field(default_factory=list, max_length=50)
    #: each threat or rival's words -> the sources it rests on
    sources: dict[str, list[str]] = Field(default_factory=dict)


class HypothesisWritten(BaseModel):
    question_id: str = Field(min_length=1, max_length=100)
    form: str = Field(min_length=1, max_length=100)
    statement: str = Field(min_length=1, max_length=4000)
    refuted_if: str | None = Field(default=None, max_length=4000)
    chain: Chain | None = None
    prediction: Prediction | None = None
    sesoi: Sesoi | None = None
    rival_prediction: str = Field(default="", max_length=4000)
    reasoning: list[str] = Field(default_factory=list, max_length=20)
    columns: dict[str, list[str]] = Field(default_factory=dict)
    grounds: list[str] = Field(default_factory=list, max_length=50)
    rival: bool = False
    limits: list[str] = Field(default_factory=list, max_length=20)


class FullText(BaseModel):
    """The full text of a study the researcher read: the quote is checked against it, and the
    text itself is not kept."""

    text: str = Field(min_length=1, max_length=2_000_000)
    quote: str | None = Field(default=None, max_length=4000)


class StudyRead(BaseModel):
    """A study the researcher read themselves: its full text checks the quote and is not kept."""

    title: str = Field(min_length=1, max_length=1000)
    doi: str | None = Field(default=None, max_length=300)
    text: str = Field(min_length=1, max_length=2_000_000)
    quote: str = Field(min_length=1, max_length=4000)
    included: bool = True
    criterion: str = Field(min_length=1, max_length=1000)
    reason: str = Field(min_length=1, max_length=4000)


class ProtocolWritten(BaseModel):
    include: list[str] = Field(min_length=1, max_length=30)
    exclude: list[str] = Field(default_factory=list, max_length=30)
    queries: list[str] = Field(default_factory=list, max_length=30)
    reason: str = Field(default="", max_length=4000)
    library_sources: dict[str, list[str]] = Field(default_factory=dict)
    library_fallback: str = Field(default="", max_length=4000)


class AppraisalWritten(BaseModel):
    card: str = Field(min_length=1, max_length=100)
    design: str = Field(min_length=1, max_length=1000)
    risk_of_bias: RiskOfBias
    applies: Applies
    why: str = Field(min_length=1, max_length=4000)


class PurposeWritten(BaseModel):
    use: str = Field(min_length=1, max_length=4000)
    users: str = Field(default="", max_length=1000)
    if_a: str = Field(default="", max_length=4000)
    if_b: str = Field(default="", max_length=4000)
    same_action: bool = False


class Arrow(BaseModel):
    cause: str = Field(min_length=1, max_length=200)
    effect: str = Field(min_length=1, max_length=200)
    source: str | None = Field(default=None, max_length=100)


class SketchDrawn(BaseModel):
    edges: list[Arrow] = Field(min_length=1, max_length=60)


class Stop(BaseModel):
    why: str = Field(min_length=1, max_length=4000)
    needs: list[str] = Field(default_factory=list, max_length=20)


class Choice(BaseModel):
    reason: str = Field(min_length=1, max_length=4000)
    own_reason: str = Field(default="", max_length=4000)
    rejection_reasons: dict[str, str] = Field(default_factory=dict, max_length=50)


class DecisionMade(BaseModel):
    stop: str = Field(min_length=1, max_length=60)
    subject: str = Field(min_length=1, max_length=400)
    choice: str = Field(max_length=4000)
    reason: str = Field(default="", max_length=4000)
    known: bool = True
    asked: str = Field(default="", max_length=4000)
    options: list[DecisionOption] = Field(default_factory=list, max_length=50)
    explanation: str = Field(default="", max_length=4000)
    safe_default: str = Field(default="", max_length=4000)
    response: Literal["choose", "answer", "delegate"] | None = None
    own_reason: str = Field(default="", max_length=4000)
    sources: list[str] = Field(default_factory=list, max_length=50)
    kind: str | None = Field(default=None, max_length=100)
    context: dict[str, Any] = Field(default_factory=dict)
    expected_review: dict[str, str | None] | None = Field(default=None, max_length=3)

    @model_validator(mode="after")
    def delegation_matches_default(self) -> DecisionMade:
        if self.response == "delegate" and (self.known or self.choice != self.safe_default):
            raise ValueError("delegation records known=false and the safe default as its choice")
        return self


class PhaseChange(BaseModel):
    to: str = Field(min_length=1, max_length=40)
    summary: str = Field(min_length=1, max_length=4000)
    reason: str | None = Field(default=None, max_length=4000)


async def _question_workspace(
    db: AsyncSession, principal: Principal, project_id: UUID, workspace_id: UUID, *, write: bool
) -> Workspace:
    project, _ = await require_project_access(db, principal, project_id, contribute=write)
    if write:
        ensure_writable_project(project)
    row = await db.get(Workspace, workspace_id)
    if row is None or row.project_id != project_id:
        raise APIError(404, "NOT_FOUND", "Workspace was not found")
    if row.kind != "question":
        raise APIError(409, "NOT_A_QUESTION_WORKSPACE", "This route is for a question Workspace")
    await db.commit()
    return row


def _actor(principal: Principal) -> Actor:
    return Actor("user", principal.user.id, None)


def _by(principal: Principal) -> str:
    return str(principal.user.id)


async def _readiness(request: Request, workspace: Workspace, principal: Principal) -> str | None:
    async with study_reads(request.app.state, workspace.id) as db:
        data = await store.data_workspace(db, workspace)
    return await store.readiness_of(request.app.state, data, _actor(principal))


async def _run(
    request: Request,
    workspace: Workspace,
    principal: Principal,
    work: Callable[[store.QuestionRecord, data_view.DataView], Any],
) -> Any:
    """Load the record with the data stage's readiness, run ``work`` on it and write what it
    appended; a refusal of the core is 422 with its reasons."""
    readiness = await _readiness(request, workspace, principal)
    async with study_writes(request.app.state, workspace.id) as db:
        record = await store.load(db, workspace)
        try:
            result = work(record, data_view.read(record, readiness))
        except (ValueError, HandoffRefused) as error:
            raise APIError(422, "QUESTION_REFUSED", str(error)) from error
        await store.flush(db, workspace, record, _actor(principal))
        return result


def _dump(item) -> dict[str, Any]:
    return item.model_dump(mode="json")


@router.get("/progress", response_model=Item)
async def read_progress(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> Item:
    """The nine phases with their state, the current phase and what the data stage settled."""
    workspace = await _question_workspace(db, principal, project_id, workspace_id, write=False)

    def work(record, data):
        return {
            "phases": phases.progress(record, data),
            "current": phases.current_phase(record),
            "summaries": [_dump(x) for x in phases.summaries(record)],
            "inferred": sources.INFERRED,
            "limitations": phases.carried(record),
            "unassigned_user_did": [
                {
                    "kind": "decision",
                    "id": decision.id,
                    "by": decision.by,
                    "phase": None,
                    "response": decision.response,
                    "final": True,
                    "data": outputs.decision_shown(decision, record, data),
                }
                for decision in record.items(Decision)
                if decision.phase is None
            ],
            "questions": [
                {**_dump(x), "sources_shown": sources.resolve(x.sources, record, data)}
                for x in proposals.questions(record)
            ],
            "hypotheses": [_dump(x) for x in proposals.hypotheses(record)],
            "data": {
                "workspace_id": None
                if record.data_workspace is None
                else str(record.data_workspace.id),
                "version": data.version,
                "domain": data.domain,
                "domain_known": data.domain_known,
                "roles": data.roles,
                "readiness": data.readiness,
            },
        }

    return ok(await _run(request, workspace, principal, work))


@router.get("/canvas", response_model=Item)
async def read_canvas(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> Item:
    """The stage as the run screen draws a run: the discourse graph (``nodes``, ``edges``) and
    the nine pieces of the research canvas (``pieces``), from the Study Record only."""
    workspace = await _question_workspace(db, principal, project_id, workspace_id, write=False)
    return ok(await _run(request, workspace, principal, canvas.canvas))


@router.post("/questions", status_code=201, response_model=Item)
async def propose_question(
    project_id: UUID,
    workspace_id: UUID,
    body: QuestionProposal,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> Item:
    """Propose a question: code sets its ceiling from the data stage and refuses a question the
    data cannot carry (columns not in the data, the domain not yet confirmed)."""
    workspace = await _question_workspace(db, principal, project_id, workspace_id, write=True)

    def work(record, data):
        made = proposals.new_question(record, data, **body.model_dump(), proposed_by=_by(principal))
        return _dump(made)

    return ok(await _run(request, workspace, principal, work))


@router.patch("/questions/{question_id}", status_code=201, response_model=Item)
async def edit_question(
    project_id: UUID,
    workspace_id: UUID,
    question_id: str,
    body: QuestionEdit,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> Item:
    """A person edits a question: a new version, its ceiling set again; an agent's question whose
    words a person changed is ``researcher_edited``."""
    workspace = await _question_workspace(db, principal, project_id, workspace_id, write=True)
    changes = body.model_dump(exclude_none=True)
    if not changes:
        raise APIError(422, "NOTHING_CHANGED", "Change at least one field")

    def work(record, data):
        old = proposals.find(record, question_id)
        if old.source in ("agent", "proposal_kept"):
            changes["source"] = "researcher_edited"
        return _dump(proposals.revise_question(record, data, question_id, **changes))

    return ok(await _run(request, workspace, principal, work))


@router.post("/questions/{question_id}/threats", status_code=201, response_model=Item)
async def name_threats(
    project_id: UUID,
    workspace_id: UUID,
    question_id: str,
    body: Threats,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> Item:
    """Name what else could explain the answer of a comparison, association or effect question,
    and the rival theories (phase 5); a person reviews them at the ``rivals`` stop."""
    workspace = await _question_workspace(db, principal, project_id, workspace_id, write=True)
    return ok(
        await _run(
            request,
            workspace,
            principal,
            lambda r, d: _dump(
                proposals.name_threats(
                    r,
                    d,
                    question_id,
                    body.threats,
                    body.rivals,
                    by=_by(principal),
                    threat_sources=body.sources,
                )
            ),
        )
    )


@router.post("/questions/{question_id}/choose", status_code=201, response_model=Item)
async def choose_question(
    project_id: UUID,
    workspace_id: UUID,
    question_id: str,
    body: Choice,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> Item:
    """A person chooses the main question: a new version of it, and of any question that was main
    before, with the decision and its reason on the record."""
    workspace = await _question_workspace(db, principal, project_id, workspace_id, write=True)
    by = _by(principal)

    def work(record, data):
        chosen = proposals.find(record, question_id)
        candidates = {q.id for q in proposals.questions(record)} - {chosen.id}
        if unknown := sorted(set(body.rejection_reasons) - candidates):
            raise ValueError(f"rejection reasons name candidates not considered: {unknown}")
        if any(
            not reason.strip() or len(reason) > 4000
            for reason in body.rejection_reasons.values()
        ):
            raise ValueError("each rejection reason must be 1–4000 characters")
        for other in proposals.questions(record):
            if other.main and other.id != chosen.id:
                proposals.revise_question(record, data, other.id, main=False, chosen_by=None)
        source = "proposal_kept" if chosen.source == "agent" else chosen.source
        new = proposals.revise_question(
            record, data, chosen.id, main=True, chosen_by=by, source=source
        )
        decisions.record_decision(
            record, stop="choose", subject=new.id, choice="main", reason=body.reason, by=by,
            response="choose",
            own_reason=body.own_reason if "own_reason" in body.model_fields_set else body.reason,
            rejection_reasons={key: value.strip() for key, value in body.rejection_reasons.items()},
        )
        return _dump(new)

    return ok(await _run(request, workspace, principal, work))


@router.post("/hypotheses", status_code=201, response_model=Item)
async def write_hypothesis(
    project_id: UUID,
    workspace_id: UUID,
    body: HypothesisWritten,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> Item:
    """A person writes a hypothesis of a question: code computes whether it is stated before or
    after its columns were looked at, and checks its grounds and its family's limit."""
    workspace = await _question_workspace(db, principal, project_id, workspace_id, write=True)
    fields = body.model_dump(exclude_none=True)
    question_id = fields.pop("question_id")

    def work(record, data):
        made = proposals.new_hypothesis(
            record, data, question_id=question_id, proposed_by=_by(principal), **fields
        )
        return _dump(made)

    return ok(await _run(request, workspace, principal, work))


@router.post("/sources", status_code=201, response_model=Item)
async def add_study_read(
    project_id: UUID,
    workspace_id: UUID,
    body: StudyRead,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> Item:
    """A card for a study the researcher read: citable once its quote is found in the text."""
    workspace = await _question_workspace(db, principal, project_id, workspace_id, write=True)
    fields = body.model_dump()

    def work(record, _data):
        return _dump(review.screen(record, cards.read_by_person(by=_by(principal), **fields)))

    return ok(await _run(request, workspace, principal, work))


class LibraryRead(BaseModel):
    """A study of the project's library the researcher screened: its quote is checked against
    the text the server reads from the stored PDF."""

    title: str = Field(min_length=1, max_length=1000)
    doi: str | None = Field(default=None, max_length=300)
    quote: str = Field(default="", max_length=4000)
    included: bool
    reason: str = Field(min_length=1, max_length=4000)
    criterion: str = Field(default="", max_length=1000)


class LibraryExcluded(BaseModel):
    reason: str = Field(min_length=1, max_length=4000)


@router.get("/sources", response_model=Item)
async def read_sources(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    refs: list[str] = Query(default_factory=list, max_length=50),
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> Item:
    """What each of ``refs`` names on the record (a gap, a study with its quote, a finding, a
    column, the purpose), so the screen can show the sources of a question the agent asks."""
    workspace = await _question_workspace(db, principal, project_id, workspace_id, write=False)
    return ok(await _run(request, workspace, principal, lambda r, d: sources.resolve(refs, r, d)))


@router.get("/library", response_model=Item)
async def read_library(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> Item:
    """The PDFs of the project's library, each with the cards already made from it."""
    workspace = await _question_workspace(db, principal, project_id, workspace_id, write=False)
    rows = await library.pdf_files(db, project_id)
    files = []
    for row in rows:
        try:
            files.append(library.listed(row, await library.text_of(request.app.state, row)))
        except ValueError as error:
            files.append({"id": str(row.id), "name": row.original_filename, "error": str(error)})

    def work(record, _data):
        held = cards.current(record)
        exclusions = list(record.items(review.LibraryExclusion))
        return [
            {**f, "cards": [_dump(c) for c in held if c.file == f["id"]],
             "exclusions": [_dump(x) for x in exclusions if x.file == f["id"]]}
            for f in files
        ]

    return ok({"files": await _run(request, workspace, principal, work)})


@router.post("/library/{file_id}/card", status_code=201, response_model=Item)
async def add_library_card(
    project_id: UUID,
    workspace_id: UUID,
    file_id: UUID,
    body: LibraryRead,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> Item:
    """A card for a study of the library: citable once its quote is found in the PDF's text."""
    workspace = await _question_workspace(db, principal, project_id, workspace_id, write=True)
    try:
        row = await library.pdf_file(db, project_id, str(file_id))
        text = await library.text_of(request.app.state, row)
    except ValueError as error:
        raise APIError(422, "QUESTION_REFUSED", str(error)) from error
    fields = body.model_dump()

    def work(record, _data):
        made = qlibrary.card_from_file(file_id=str(row.id), text=text, by=_by(principal), **fields)
        return _dump(review.screen(record, made))

    return ok(await _run(request, workspace, principal, work))


@router.post("/library/{file_id}/exclude", status_code=201, response_model=Item)
async def exclude_unreadable_library_file(
    project_id: UUID,
    workspace_id: UUID,
    file_id: UUID,
    body: LibraryExcluded,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> Item:
    """Explicitly set aside a project PDF whose text cannot be extracted."""
    workspace = await _question_workspace(db, principal, project_id, workspace_id, write=True)
    try:
        row = await library.pdf_file(db, project_id, str(file_id))
    except ValueError as error:
        raise APIError(422, "QUESTION_REFUSED", str(error)) from error
    try:
        text = await library.text_of(request.app.state, row)
    except ValueError:
        text = ""
    if text.strip():
        raise APIError(422, "QUESTION_REFUSED", "the PDF has extractable text; screen it as a card")
    return ok(await _run(
        request, workspace, principal,
        lambda r, _d: _dump(review.exclude_unreadable(
            r, file=str(row.id), reason=body.reason, by=_by(principal)
        )),
    ))


@router.post("/purpose", status_code=201, response_model=Item)
async def write_purpose(
    project_id: UUID,
    workspace_id: UUID,
    body: PurposeWritten,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> Item:
    """What the answer is for and what answer A and answer B lead to; when both lead to the same
    action, progress names it as a warning."""
    workspace = await _question_workspace(db, principal, project_id, workspace_id, write=True)
    fields = body.model_dump()
    return ok(
        await _run(
            request,
            workspace,
            principal,
            lambda r, _d: _dump(framing.write_purpose(r, by=_by(principal), **fields)),
        )
    )


@router.post("/questions/{question_id}/sketch", status_code=201, response_model=Item)
async def draw_sketch(
    project_id: UUID,
    workspace_id: UUID,
    question_id: str,
    body: SketchDrawn,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> Item:
    """The causal graph of an effect question: each arrow cites a kept card or has no source
    yet; a new drawing is a new version."""
    workspace = await _question_workspace(db, principal, project_id, workspace_id, write=True)
    edges = [e.model_dump() for e in body.edges]
    return ok(
        await _run(
            request,
            workspace,
            principal,
            lambda r, _d: _dump(
                framing.draw(r, proposals.find(r, question_id), edges, by=_by(principal))
            ),
        )
    )


@router.post("/protocol", status_code=201, response_model=Item)
async def write_protocol(
    project_id: UUID,
    workspace_id: UUID,
    body: ProtocolWritten,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> Item:
    """The review's criteria, written before any study is screened; a later change needs a
    reason and keeps the old version."""
    workspace = await _question_workspace(db, principal, project_id, workspace_id, write=True)
    fields = body.model_dump()
    return ok(
        await _run(
            request,
            workspace,
            principal,
            lambda r, _d: _dump(review.write_protocol(r, by=_by(principal), **fields)),
        )
    )


@router.post("/appraisals", status_code=201, response_model=Item)
async def appraise_study(
    project_id: UUID,
    workspace_id: UUID,
    body: AppraisalWritten,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> Item:
    """A person's own appraisal of a kept study: its design, risk of bias and fit to this data."""
    workspace = await _question_workspace(db, principal, project_id, workspace_id, write=True)
    fields = body.model_dump()
    return ok(
        await _run(
            request,
            workspace,
            principal,
            lambda r, _d: _dump(review.appraise(r, by=_by(principal), **fields)),
        )
    )


@router.post("/appraisals/{card_id}/confirm", status_code=201, response_model=Item)
async def confirm_appraisal(
    project_id: UUID,
    workspace_id: UUID,
    card_id: str,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> Item:
    """A person confirms the appraisal the agent proposed for a kept study."""
    workspace = await _question_workspace(db, principal, project_id, workspace_id, write=True)
    return ok(
        await _run(
            request,
            workspace,
            principal,
            lambda r, _d: _dump(review.confirm(r, card_id, _by(principal))),
        )
    )


@router.post("/sources/{card_id}/text", status_code=201, response_model=Item)
async def check_full_text(
    project_id: UUID,
    workspace_id: UUID,
    card_id: str,
    body: FullText,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> Item:
    """Check a card's quote (or a new one) against the full text the researcher read: a new
    version of the card, citable once the quote is found word for word."""
    workspace = await _question_workspace(db, principal, project_id, workspace_id, write=True)
    return ok(
        await _run(
            request,
            workspace,
            principal,
            lambda r, _d: _dump(cards.recheck(r, card_id, body.text, body.quote)),
        )
    )


@router.post("/decisions", status_code=201, response_model=Item)
async def make_decision(
    project_id: UUID,
    workspace_id: UUID,
    body: DecisionMade,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> Item:
    """A person's decision at a stop (goal, domain, sensitive, ethics, gap, theory, rivals);
    ``known=false`` is "Tôi không biết", kept as such."""
    workspace = await _question_workspace(db, principal, project_id, workspace_id, write=True)

    def work(record, data):
        fields = body.model_dump()
        expected = fields.pop("expected_review")
        if "own_reason" not in body.model_fields_set:
            fields["own_reason"] = body.reason
        if body.sources:
            sources.check(body.sources, record, data, _by(principal))
        if body.stop == review.LIBRARY_PROTOCOL:
            current = review.protocol(record)
            if current is None or current.id != body.subject:
                raise ValueError("the library protocol response names the current protocol")
            if body.choice == "approve":
                review.check_protocol_approval(record, body.subject, body.choice)
                if body.response not in ("choose", "answer") or not body.known:
                    raise ValueError("protocol approval must be an explicit answer or choice")
        if body.stop == phases.PURPOSE_FIT or body.stop == phases.RIVALS:
            try:
                current = phases.review_bindings(record, body.stop, body.subject)
            except ValueError:
                # A rivals answer on a question with no named threats stays a plain decision,
                # as before; it never counts as a review of threats.
                if body.stop == phases.RIVALS and expected is None:
                    return _dump(decisions.record_decision(record, **fields, by=_by(principal)))
                raise
            # Without ``expected_review`` the answer binds to the versions shown now.
            if expected is not None and expected != current:
                raise ValueError("review context changed: reload progress before answering")
            fields.update(current)
            if body.stop == phases.PURPOSE_FIT and "purpose" not in body.sources:
                raise ValueError("purpose-fit review cites the current purpose")
            if fields["response"] is None:
                fields["response"] = "answer" if body.known else "delegate"
        return _dump(decisions.record_decision(record, **fields, by=_by(principal)))

    return ok(await _run(request, workspace, principal, work))


@router.post("/critique", status_code=201, response_model=Item)
async def run_critique(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> Item:
    """The independent critique of the questions and hypotheses (phase 7), by the critic's own
    model; without one it is recorded as not independent. It changes nothing."""
    workspace = await _question_workspace(db, principal, project_id, workspace_id, write=True)
    return ok(await critic.critique(request.app.state, workspace, principal.user.id))


@router.get("/handoff", response_model=Item)
async def read_handoff(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> Item:
    """The document the design stage would get now; refused until a person chose one main
    question that holds the hypotheses its family needs."""
    workspace = await _question_workspace(db, principal, project_id, workspace_id, write=False)
    return ok(await _run(request, workspace, principal, lambda r, d: handoff.handoff(r, data=d)))


@router.post("/handoff", status_code=201, response_model=Item)
async def make_handoff(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> Item:
    """Hand the chosen question to the design stage: the document, and its sha256 on the record
    (phase 8 is done until the main question changes)."""
    workspace = await _question_workspace(db, principal, project_id, workspace_id, write=True)

    def work(record, data):
        document = handoff.handoff(record, data=data)
        if document["outcome"] == "handed" and not phases.critique_ready(record):
            raise HandoffRefused("the current question needs an independent critique")
        digest = hashlib.sha256(
            json.dumps(document, sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest()
        existing = phases.handed_of(record)
        if existing is not None and existing.document_sha256 == digest:
            return {"document": document, "sha256": digest}
        subject = (
            document["question"]["id"]
            if document["outcome"] == "handed"
            else phases.stopped_of(record).id  # type: ignore[union-attr]
        )
        record.append(Handed(question=subject, document_sha256=digest, by=_by(principal)))
        return {"document": document, "sha256": digest}

    locks = getattr(request.app.state, "question_handoff_locks", None)
    if locks is None:
        locks = request.app.state.question_handoff_locks = {}
    lock = locks.setdefault(workspace.id, asyncio.Lock())
    async with lock:
        # Validate the researcher's choices before calling a model. The second check inside
        # _run is authoritative if another writer changes the record meanwhile.
        preview = await _run(
            request, workspace, principal, lambda r, d: handoff.handoff(r, data=d)
        )
        if preview["outcome"] == "handed":
            async with study_reads(request.app.state, workspace.id) as reads:
                record = await store.load(reads, workspace)
            if not phases.critique_ready(record):
                await critic.critique(
                    request.app.state, workspace, principal.user.id, require_independent=True
                )
        readiness = await _readiness(request, workspace, principal)
        async with study_writes(request.app.state, workspace.id) as writes:
            # The database row lock precedes the read. Another API worker cannot observe an
            # absent Handed and append its own copy before this transaction completes.
            await writes.get(Workspace, workspace.id, with_for_update=True)
            record = await store.load(writes, workspace)
            try:
                result = work(record, data_view.read(record, readiness))
            except HandoffRefused as error:
                raise APIError(422, "QUESTION_REFUSED", str(error)) from error
            await store.flush(writes, workspace, record, _actor(principal))
            return ok(result)


@router.get("/phase/preview", response_model=Item)
async def preview_phase(
    project_id: UUID,
    workspace_id: UUID,
    to: str,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> Item:
    """What moving to ``to`` would record, written nowhere: the phase left, the direction, its
    counts, the exit conditions not met and those that would be carried to the handoff."""
    workspace = await _question_workspace(db, principal, project_id, workspace_id, write=False)
    return ok(await _run(request, workspace, principal, lambda r, d: phases.phase_change(r, d, to)))


@router.post("/stop", status_code=201, response_model=Item)
async def stop_here(
    project_id: UUID,
    workspace_id: UUID,
    body: Stop,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> Item:
    """End the stage without a question: the data cannot answer what the researcher cares about
    (``why``) and what would let it (``needs``). A valid result, handed on as such; choosing a main
    question later replaces it."""
    workspace = await _question_workspace(db, principal, project_id, workspace_id, write=True)

    def work(record, _data):
        return _dump(record.append(Stopped(why=body.why, needs=body.needs, by=_by(principal))))

    return ok(await _run(request, workspace, principal, work))


@router.post("/phase", status_code=201, response_model=Item)
async def change_phase(
    project_id: UUID,
    workspace_id: UUID,
    body: PhaseChange,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> Item:
    """Move the stage to another phase with a summary of the phase left; going back needs a
    reason. Exit conditions not met going forward are carried to the handoff as limitations."""
    workspace = await _question_workspace(db, principal, project_id, workspace_id, write=True)
    by = _by(principal)

    def work(record, data):
        done, entered = phases.change_phase(
            record, data, body.to, by=by, summary=body.summary, reason=body.reason
        )
        return {"summary": _dump(done), "entered": _dump(entered), "carried": done.carried}

    return ok(await _run(request, workspace, principal, work))
