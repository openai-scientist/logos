"""The routes of a question Workspace: the progress of the phases; the questions (proposed,
edited, their threats named, one chosen by a person); the hypotheses; a source card's quote
checked against the full text the researcher read; the decisions a person
makes at a stop (goal, domain, sensitive, ethics); the independent critique;
the handoff to the design stage (previewed, then made); and the change of phase.

Explicitly scoped Runs read their selected sources and a published data handoff when present.
The question stage writes to its own Workspace. No route returns a row of data."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, Request
from logos_data.review import Answer
from logos_question import (
    canvas,
    cards,
    data_view,
    ethics,
    feasibility,
    framing,
    handoff,
    hypothesis_candidates,
    phases,
    proposals,
    studies,
    synthesis,
)
from logos_question.families import Family
from logos_question.handoff import HandoffRefused
from logos_question.literature import screening
from logos_question.literature import work as review_work
from logos_question.objects import (
    Applies,
    Chain,
    Decision,
    Handed,
    Intake,
    Meaning,
    Prediction,
    QuestionSource,
    RiskOfBias,
    ScreeningRound,
    SearchRun,
    Sesoi,
    Stance,
    StudyAnswer,
)
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.errors import APIError
from management.core.responses import ApiResponse, ok
from management.core.sessions import Principal, require_active_csrf, require_active_principal
from management.db.session import get_db
from management.workspace import continuity, evidence, intake, runs
from management.workspace import review as reviews
from management.workspace.access import open_workspace
from management.workspace.models import Workspace
from management.workspace.question import critic, documents, store, studio_summary, survey
from management.workspace.question import evidence as question_evidence
from management.workspace.question.phase_hooks import CHOSEN, go_on
from management.workspace.record import Actor, RecordMoved, study_reads, study_writes
from management.workspace.turns import ensure_turn_allowed

#: Mounted under the Workspace router's ``/projects``.
router = APIRouter(
    prefix="/{project_id}/workspaces/{workspace_id}/question", tags=["workspace question"]
)

Item = ApiResponse[dict[str, Any]]


class QuestionProposal(BaseModel):
    text: str = Field(min_length=1, max_length=4000)
    source: QuestionSource = "researcher"
    why_it_matters: str = Field(default="", max_length=4000)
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
    #: The current hypothesis of the question this one is a new version of; it leaves the set.
    replaces: str | None = Field(default=None, max_length=100)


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
    doc_type: str = Field(default="", max_length=100)
    stance: Stance = ""


class IntakeGiven(BaseModel):
    """What the researcher brings before any phase: the problem in their words, the project
    documents (by sha256) and the papers (DOI or title) to read first, and the scope."""

    problem: str = Field(default="", max_length=8000)
    documents: list[str] = Field(default_factory=list, max_length=200)
    papers: list[str] = Field(default_factory=list, max_length=200)
    scope: str = Field(default="", max_length=8000)


class ObjectionAnswered(BaseModel):
    """The researcher's answer to one objection of the latest critique."""

    outcome: Answer
    why: str = Field(min_length=1, max_length=4000)


class ProtocolWritten(BaseModel):
    include: list[str] = Field(min_length=1, max_length=30)
    exclude: list[str] = Field(default_factory=list, max_length=30)
    queries: list[str] = Field(default_factory=list, max_length=30)
    reason: str = Field(default="", max_length=4000)
    kind: Literal["scoping", "rapid", "systematic", "exploratory", ""] = Field(
        default="", description="The kind of review the purpose calls for."
    )
    kind_why: str = Field(default="", max_length=2000)
    stopping_rule: str = Field(default="", max_length=2000)


class ScreeningBatch(BaseModel):
    round_name: ScreeningRound
    studies: list[screening.ScreeningInput] = Field(min_length=1, max_length=100)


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
    a_when: list[StudyAnswer] = Field(
        default=[], description="The answers of the study that lead to action A"
    )
    b_when: list[StudyAnswer] = Field(
        default=[], description="The answers of the study that lead to action B"
    )


class Arrow(BaseModel):
    cause: str = Field(min_length=1, max_length=200)
    effect: str = Field(min_length=1, max_length=200)
    source: str | None = Field(default=None, max_length=100)


class SketchDrawn(BaseModel):
    edges: list[Arrow] = Field(min_length=1, max_length=60)


class Choice(BaseModel):
    reason: str = Field(min_length=1, max_length=4000)


class DecisionMade(BaseModel):
    stop: str = Field(min_length=1, max_length=60)
    subject: str = Field(min_length=1, max_length=400)
    choice: str = Field(max_length=4000)
    reason: str = Field(default="", max_length=4000)
    known: bool = True
    #: at sensitive, row_order and attribute, what the answer means (a bare yes or no says it)
    reads_as: Meaning | None = None


async def _question_workspace(
    db: AsyncSession, principal: Principal, project_id: UUID, workspace_id: UUID, *, write: bool
) -> Workspace:
    row = await open_workspace(db, principal, project_id, workspace_id, write=write)
    if row.kind != "question":
        raise APIError(409, "NOT_A_QUESTION_WORKSPACE", "This route is for a question Workspace")
    await db.commit()
    return row


def _actor(principal: Principal) -> Actor:
    return Actor("user", principal.user.id, None)


def _actor_id(principal: Principal) -> str:
    return str(principal.user.id)


async def _readiness(request: Request, workspace: Workspace, principal: Principal) -> str | None:
    async with study_reads(request.app.state, workspace.id) as db:
        data = await store.draft_data_source(db, workspace)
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
    read_only = request.method == "GET"
    session = study_reads if read_only else study_writes
    async with session(request.app.state, workspace.id) as db:
        record = await store.load(db, workspace)
        try:
            result = work(record, data_view.read(record, readiness, record.facts))
        except (ValueError, HandoffRefused) as error:
            raise APIError(422, "QUESTION_REFUSED", str(error)) from error
        if not read_only:
            try:
                await store.flush(db, workspace, record, _actor(principal))
            except RecordMoved as error:
                raise APIError(409, "RECORD_MOVED", str(error)) from error
        return result


def _dump(item) -> dict[str, Any]:
    return item.model_dump(mode="json")


class DocumentsChosen(BaseModel):
    file_ids: list[UUID] = Field(min_length=1, max_length=100)


@router.get("/documents", response_model=ApiResponse[list[dict[str, Any]]])
async def chosen_documents(
    project_id: UUID,
    workspace_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[dict[str, Any]]]:
    """The documents the researcher chose and what became of each (``status``: ``not_read``,
    ``read``, ``quoted``, ``set_aside`` with ``why_not_used``, ``gone``)."""
    workspace = await _question_workspace(db, principal, project_id, workspace_id, write=False)
    record = await store.load(db, workspace)
    return ok(await documents.of_study(db, workspace, record))


@router.post("/documents", status_code=201, response_model=ApiResponse[list[dict[str, Any]]])
async def add_documents(
    project_id: UUID,
    workspace_id: UUID,
    body: DocumentsChosen,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[dict[str, Any]]]:
    """Choose more documents for the open Run; the answer is every chosen document."""
    workspace = await _question_workspace(db, principal, project_id, workspace_id, write=True)
    async with study_writes(request.app.state, workspace.id) as writes:
        held = await writes.get(Workspace, workspace.id, with_for_update=True)
        await documents.add(writes, held, body.file_ids, actor_user_id=principal.user.id)
        return ok(await documents.of_study(writes, held, await store.load(writes, held)))


@router.get("/studio-summary", response_model=Item)
async def read_studio_summary(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    run_id: str,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> Item:
    """Project the selected run for the read-only studio."""
    from management.workspace import context as context_engine
    from management.workspace.opened import rows_opened
    from management.workspace.question import studio_evidence, studio_review

    workspace = await _question_workspace(db, principal, project_id, workspace_id, write=False)
    mapped = await context_engine.view(request.app.state, workspace.id)

    def work(record, data):
        if record.question_intake is not None:
            mapped.update(
                question_intake=record.question_intake,
                pin_status=record.pin_status,
                pin_reason=record.pin_reason,
            )
        record.studio_context = mapped
        return {
            "context": studio_summary.context_summary(record, data),
            "questions": studio_summary.questions_summary(record, data),
            "hypotheses": studio_summary.hypotheses_summary(record, data),
            "evidence": studio_evidence.evidence_summary(record, data),
            "review": studio_review.review_summary(record, data),
        }

    summary = await _run(request, workspace, principal, work)
    # how many review rounds the Run has left: once spent, it is completed with a restatement
    summary["review"]["critique"]["rounds"] = await reviews.rounds_of(
        request.app.state, db, workspace.id
    )
    # the rows kept aside open once: whether an earlier test of the project read them already
    holdout = summary["context"]["data"]["holdout"]
    seal_id = (holdout["seal"] or {}).get("id")
    holdout["opened"] = bool(seal_id and await rows_opened(db, project_id, seal_id))
    return ok(summary)


@router.get("/progress", response_model=Item)
async def read_progress(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> Item:
    """The questions, the hypotheses and what the data stage settled. The phases are the
    platform's: ``GET .../phases``."""
    workspace = await _question_workspace(db, principal, project_id, workspace_id, write=False)

    def work(record, data):
        return {
            "questions": [_dump(x) for x in proposals.questions(record)],
            "open_blockers": phases.open_blockers(record),
            "hypotheses": [_dump(x) for x in proposals.hypotheses(record)],
            "hypothesis_candidates": hypothesis_candidates.view(record),
            "data": {
                "workspace_id": None
                if record.data_workspace is None
                else str(record.data_workspace.id),
                "version": data.version,
                "domain": studio_summary.shown_domain(record, data),
                "domain_known": data.domain_known,
                "roles": data.roles,
                "readiness": data.readiness,
                "pin_status": record.pin_status,
                "pin_reason": record.pin_reason,
                "handoff": _dump(record.data_handoff) if record.data_handoff else None,
                # the rows the data stage held out, and whether they are still unseen: a seal
                # after a look at the outcome leaves none unseen; None where it does not say
                "held_out": {
                    "rows": data.confirmation_rows,
                    "late_seal": data.late_seal,
                    "rows_seen": data.rows_seen,
                    "unseen": feasibility.unseen_rows(data),
                },
            },
        }

    return ok(await _run(request, workspace, principal, work))


@router.get("/evidence", response_model=Item)
async def read_evidence(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    type: Literal["fact", "calculation", "literature", "method", "inference", "value"]
    | None = None,
    verification: Literal[
        "verified", "not_contradicted", "checking", "unchecked", "contradicted", "decided"
    ]
    | None = None,
    stale: bool | None = None,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> Item:
    """The Evidence Registry: the studies kept with their checked quotes, the gaps, the
    hypotheses, the researcher's answers and the methods the agent chose, each with its `type`,
    `source`, `method`, `verification` and `limitation`; and the limitations: those the phases
    carried and those inherited from the inputs the Workspace pins (`from` names where). Built by
    code from the record; filter by `type`, `verification` or `stale`. `counts` are of every
    entry."""
    workspace = await _question_workspace(db, principal, project_id, workspace_id, write=False)
    made = await _run(request, workspace, principal, question_evidence.objects)
    turns, limits = await evidence.from_turns(request.app.state, workspace.id)
    async with study_reads(request.app.state, workspace.id) as reads:
        limits += await evidence.inherited(reads, workspace.id)
    return ok(
        evidence.registry(made, turns, limits, type=type, verification=verification, stale=stale)
    )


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

    def work(record: store.QuestionRecord, data: data_view.DataView) -> dict[str, Any]:
        given = phases.intake_of(record)
        research_intake = (
            None
            if given is None
            else given.model_dump(include={"problem", "documents", "papers", "scope", "by"})
        )
        purpose_obj = framing.purpose(record)
        purpose = (
            None
            if purpose_obj is None
            else purpose_obj.model_dump(
                include={"use", "users", "if_a", "if_b", "same_action", "by"}
            )
        )
        questions = proposals.questions(record)
        chosen = next((q for q in questions if q.chosen_by), None)
        gaps = [
            {
                "id": g.id,
                "kind": g.kind,
                "text": g.text,
                "scope": g.scope,
                "justification": (
                    g.justification.model_dump(mode="json") if g.justification else None
                ),
                "cards": list(g.based_on),
            }
            for g in synthesis.gaps(record)
        ]
        return {
            **canvas.canvas(
                record, replace(data, domain=studio_summary.shown_domain(record, data))
            ),
            "intake": record.question_intake,
            "research_intake": research_intake,
            "purpose": purpose,
            "ethics": ethics.checklist(record, [chosen] if chosen else questions, data),
            "gaps": gaps,
            "critique": handoff._critique(record),
        }

    result = await _run(request, workspace, principal, work)
    return ok(result)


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
        made = proposals.new_question(
            record, data, **body.model_dump(), proposed_by=_actor_id(principal)
        )
        return _dump(made)

    made = await _run(request, workspace, principal, work)
    await survey.question_proposed(request.app.state, workspace, principal.user.id)
    return ok(made)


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
    and the rival theories; a person reviews them at the ``rivals`` stop."""
    workspace = await _question_workspace(db, principal, project_id, workspace_id, write=True)
    return ok(
        await _run(
            request,
            workspace,
            principal,
            lambda r, d: _dump(
                proposals.revise_question(
                    r,
                    d,
                    question_id,
                    threats=body.threats,
                    **({} if body.rivals is None else {"rivals": body.rivals}),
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
    by = _actor_id(principal)

    def work(record, data):
        return _dump(proposals.choose(record, data, question_id, by=by, reason=body.reason))

    chosen = await _run(request, workspace, principal, work)
    if await runs.open_run(db, workspace_id) is not None:  # else the researcher works alone
        go_on(request.app.state, workspace_id, principal.user.id, CHOSEN)
    return ok(chosen)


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
    after its relation was looked at, and checks its grounds and its family's limit."""
    workspace = await _question_workspace(db, principal, project_id, workspace_id, write=True)
    fields = body.model_dump(exclude_none=True)
    question_id = fields.pop("question_id")

    def work(record, data):
        made = proposals.new_hypothesis(
            record, data, question_id=question_id, proposed_by=_actor_id(principal), **fields
        )
        return _dump(made)

    return ok(await _run(request, workspace, principal, work))


class HypothesisWithdrawn(BaseModel):
    reason: str = Field(min_length=1, max_length=1000)


@router.post("/hypotheses/{hypothesis_id}/withdraw", status_code=201, response_model=Item)
async def withdraw_hypothesis(
    project_id: UUID,
    workspace_id: UUID,
    hypothesis_id: str,
    body: HypothesisWithdrawn,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> Item:
    """A person withdraws a current hypothesis (a draft they no longer hold, or one to write again
    whole), with the reason; it stays on the record, out of the current set."""
    workspace = await _question_workspace(db, principal, project_id, workspace_id, write=True)

    def work(record, data):
        by = _actor_id(principal)
        made = proposals.withdraw_hypothesis(record, hypothesis_id, body.reason, by)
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
        card = cards.read_by_person(by=_actor_id(principal), **fields)
        return _dump(studies.screen(record, card))

    return ok(await _run(request, workspace, principal, work))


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
            lambda r, _d: _dump(framing.write_purpose(r, by=_actor_id(principal), **fields)),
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
                framing.draw(r, proposals.find(r, question_id), edges, by=_actor_id(principal))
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
            lambda r, _d: _dump(
                studies.write_protocol(
                    r,
                    by=_actor_id(principal),
                    staged=r.question_intake is not None or bool(body.stopping_rule),
                    **fields,
                )
            ),
        )
    )


@router.get("/literature", response_model=Item)
async def read_literature(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> Item:
    """The review protocol, recorded search history, and reproducible screening counts."""
    workspace = await _question_workspace(db, principal, project_id, workspace_id, write=False)

    def work(record, _data):
        protocol = studies.protocol(record)
        scope = studies.scoped(record)
        return {
            "protocol": _dump(protocol) if protocol else None,
            "searches": [
                item.model_dump(mode="json", exclude={"records"})
                for item in record.items(SearchRun)
            ],
            "source_proposals": studies.source_proposals(record),
            "screening": screening.progress(record),
            "reports": [
                paper.model_dump(mode="json", exclude={"abstract"})
                for paper in studies.found(record).values()
            ],
            "flow": studies.prisma(record),
            "scope": _dump(scope) if scope else None,
        }

    return ok(await _run(request, workspace, principal, work))


@router.get("/literature/work", response_model=Item)
async def read_literature_work(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    limit: int = 20,
    offset: int = 0,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> Item:
    """Show what each report still needs and whether the review has a grounded synthesis."""
    workspace = await _question_workspace(db, principal, project_id, workspace_id, write=False)
    return ok(await _run(
        request, workspace, principal,
        lambda record, _data: review_work.progress(record, limit=limit, offset=offset),
    ))  # fmt: skip


@router.post("/screening", status_code=201, response_model=Item)
async def write_screening(
    project_id: UUID,
    workspace_id: UUID,
    body: ScreeningBatch,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> Item:
    """Record the learner's decision on one or more papers in the current protocol."""
    workspace = await _question_workspace(db, principal, project_id, workspace_id, write=True)
    return ok(
        await _run(
            request,
            workspace,
            principal,
            lambda r, _d: screening.batch(
                r, round_name=body.round_name, items=body.studies, by=_actor_id(principal)
            ),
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
            lambda r, _d: _dump(studies.appraise(r, by=_actor_id(principal), **fields)),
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
            lambda r, _d: _dump(studies.confirm(r, card_id, _actor_id(principal))),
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
    """A person's decision at a stop (goal, domain, sensitive, ethics);
    ``known=false``: they left it to the assistant, and the handoff says so."""
    workspace = await _question_workspace(db, principal, project_id, workspace_id, write=True)

    def work(record, data):
        decision = Decision(**body.model_dump(), by=_actor_id(principal))
        return _dump(record.append(decision))

    return ok(await _run(request, workspace, principal, work))


@router.post("/intake", status_code=201, response_model=Item)
async def give_intake(
    project_id: UUID,
    workspace_id: UUID,
    body: IntakeGiven,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> Item:
    """The Research Intake, or a new version of it: progress checks every document and paper
    named is read, or says why not."""
    workspace = await _question_workspace(db, principal, project_id, workspace_id, write=True)
    fields = body.model_dump()

    def work(record, _data):
        old = phases.intake_of(record)
        made = Intake(
            **fields, by=_actor_id(principal), version=1 if old is None else old.version + 1,
            based_on=[] if old is None else [old.id],
        )  # fmt: skip
        return _dump(record.append(made))

    return ok(await _run(request, workspace, principal, work))


@router.post("/objections/{number}/answer", status_code=201, response_model=Item)
async def answer_objection(
    project_id: UUID,
    workspace_id: UUID,
    number: int,
    body: ObjectionAnswered,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> Item:
    """The researcher's answer to objection ``number`` of the review: ``fixed``, ``limit`` (kept
    as a limitation) or ``disagree``, with a reason. The critic changes nothing."""
    workspace = await _question_workspace(db, principal, project_id, workspace_id, write=True)

    def work(record, _data):
        made = phases.resolve(
            record, objection=number, outcome=body.outcome, why=body.why, by=_actor_id(principal)
        )
        return _dump(made)

    return ok(await _run(request, workspace, principal, work))


@router.post("/critique", status_code=201, response_model=Item)
async def run_critique(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> Item:
    """The independent critique of the questions and hypotheses, by the critic's own
    model; without one it is recorded as not independent. It changes nothing."""
    workspace = await _question_workspace(db, principal, project_id, workspace_id, write=True)
    await ensure_turn_allowed(request.app.state, db, project_id)
    asked = critic.critique(request.app.state, workspace, principal.user.id, "person")
    return ok(await continuity.stoppable(workspace.id, asked))


async def prepare_completion(
    app_state, db, workspace, principal, revision, restatement, request_id
):
    data_workspace = await store.draft_data_source(db, workspace)
    await db.commit()
    readiness = await store.readiness_of(app_state, data_workspace, _actor(principal))

    async def publish(writes, held, run, cleanup):
        record = await store.load(writes, held)
        # handed on before and nothing changed since: it stands, with the review it was published
        # on. A live one was told "not ready" 19 seconds after approving
        found = phases.handed_of(record)
        stands = found is not None and found.data_handoff == record.data_handoff
        if not stands:
            await reviews.require_ended(writes, held, run)
        if record.question_intake:
            await intake.check_documents(writes, held.project_id, record.question_intake)
        try:
            publish_handoff(
                record, readiness, by=_actor_id(principal), restatement=restatement, run_id=run.id
            )
            await store.flush(writes, held, record, _actor(principal))
        except RecordMoved as error:
            raise APIError(409, "RECORD_MOVED", str(error)) from error
        return stands

    return runs.PreparedCompletion(publish)


def publish_handoff(
    record: store.QuestionRecord,
    readiness: str | None,
    *,
    by: str,
    restatement: str | None,
    run_id: str,
) -> Handed:
    """Use the same publication contract for the finish action and the agent's card."""
    try:
        previous = phases.handed_of(record)
        if previous is not None and previous.data_handoff == record.data_handoff:
            return previous  # unchanged, it is the one a link carries, whichever Run made it
        data = data_view.read(record, readiness, record.facts)
        return handoff.publish(
            record,
            data=data,
            by=by,
            data_handoff=record.data_handoff,
            run_id=run_id,
            **_handoff_terms(record, data, restatement),
        )
    except (ValueError, HandoffRefused) as error:
        raise APIError(422, "QUESTION_REFUSED", str(error)) from error


def _handoff_terms(record: store.QuestionRecord, data, restatement: str | None) -> dict[str, Any]:
    """What the handoff document is built with beyond the record, the same for reading it and
    publishing it: the repair note, once the work changed after the review and a repair is
    verified (fixed, with evidence), and the limits. The note is the restatement, or what the
    record says of those repairs when nobody restated them. The limits name what the phases not
    walked leave open too (not the context phase: it is read from a map not at hand here)."""
    repairs = [f"#{n}: {item.why}" for n, item in sorted(phases.repairs(record).items())]
    stale = phases.critique_state(record) in ("stale", "unavailable")
    note = ((restatement or "").strip() or "; ".join(repairs)) if stale and repairs else ""
    return {
        "repair_note": note or None,
        "limits": [
            *([record.pin_reason] if record.pin_reason else []),
            *phases.PLAN.left_open(
                record,
                [p for p in phases.progress(record, data) if p["key"] != "context"],
                last="handoff",
            ),
        ],
    }


def _published_restatement(record: store.QuestionRecord) -> str | None:
    """The repair note the current handoff was published with, if it is still current."""
    handed = phases.handed_of(record)
    critique = ((handed.document or {}).get("critique") or {}) if handed else {}
    return critique.get("repair_note")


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
    return ok(
        await _run(
            request,
            workspace,
            principal,
            lambda r, d: handoff.handoff(
                r, data=d, **_handoff_terms(r, d, _published_restatement(r))
            ),
        )
    )
