"""The routes of a question Workspace: the progress of the nine phases, the handoff to the design
stage, the questions (proposed, then one chosen by a person), the decisions a person makes at a
stop, and the change of phase. The question stage reads the project's data Workspace directly and
writes only to its own Workspace. No route returns a row of data."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from fastapi import APIRouter, Depends, Request
from logos_question import data_view, handoff, phases, rules
from logos_question.families import Family
from logos_question.handoff import HandoffRefused
from logos_question.objects import Decision, Question, QuestionSource
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.service import ensure_writable_project, require_project_access
from management.core.errors import APIError
from management.core.responses import ApiResponse, ok
from management.core.sessions import Principal, require_active_csrf, require_active_principal
from management.db.session import get_db
from management.workspace.data.store import Actor
from management.workspace.models import Workspace
from management.workspace.question import store
from management.workspace.record import study_writes

#: Mounted under the Workspace router's ``/projects``.
router = APIRouter(
    prefix="/{project_id}/workspaces/{workspace_id}/question", tags=["workspace question"]
)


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


class Choice(BaseModel):
    reason: str = Field(min_length=1, max_length=4000)


class DecisionMade(BaseModel):
    stop: str = Field(min_length=1, max_length=60)
    subject: str = Field(min_length=1, max_length=400)
    choice: str = Field(max_length=4000)
    reason: str = Field(default="", max_length=4000)
    known: bool = True


class PhaseChange(BaseModel):
    to: str = Field(min_length=1, max_length=40)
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


async def _run(request: Request, workspace: Workspace, principal: Principal, work) -> Any:
    """Load the record, run ``work`` on it, write what it appended; a refusal of the core is 422."""
    async with study_writes(request.app.state, workspace.id) as db:
        record = await store.load(db, workspace)
        try:
            result = work(record)
        except (ValueError, HandoffRefused) as error:
            raise APIError(422, "QUESTION_REFUSED", str(error)) from error
        await store.flush(db, workspace, record, Actor("user", principal.user.id, None))
        return result


def _find(record, question_id: str) -> Question:
    for item in phases.latest(list(record.items(Question))):
        if item.id == question_id:
            return item
    raise ValueError(f"no question {question_id}")


@router.get("/progress", response_model=ApiResponse[dict[str, Any]])
async def read_progress(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """The nine phases with their state, the current phase and what the data stage settled."""
    workspace = await _question_workspace(db, principal, project_id, workspace_id, write=False)

    def work(record):
        data = data_view.read(record)
        return {
            "phases": phases.progress(record, data),
            "data": {
                "workspace_id": None
                if record.data_workspace is None
                else str(record.data_workspace.id),
                "version": data.version,
                "domain_known": data.domain_known,
                "roles": data.roles,
            },
        }

    return ok(await _run(request, workspace, principal, work))


@router.get("/handoff", response_model=ApiResponse[dict[str, Any]])
async def read_handoff(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """The document handed to the design stage; refused until a person chose one main question."""
    workspace = await _question_workspace(db, principal, project_id, workspace_id, write=False)
    return ok(
        await _run(
            request,
            workspace,
            principal,
            lambda r: handoff.handoff(r, data_view.read(r).version),
        )
    )


@router.post("/questions", status_code=201, response_model=ApiResponse[dict[str, Any]])
async def propose_question(
    project_id: UUID,
    workspace_id: UUID,
    body: QuestionProposal,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """Propose a question: code sets its ceiling from the data stage and refuses a question the
    data cannot carry (columns not in the data, the domain not yet confirmed)."""
    workspace = await _question_workspace(db, principal, project_id, workspace_id, write=True)

    def work(record):
        data = data_view.read(record)
        claim, reasons = rules.ceiling(body.family, data)
        question = Question(
            **body.model_dump(),
            ceiling=claim,
            ceiling_reasons=reasons,
            proposed_by=str(principal.user.id),
        )
        if problems := rules.question_problems(question, data):
            raise ValueError("; ".join(problems))
        record.append(question)
        return question.model_dump(mode="json")

    return ok(await _run(request, workspace, principal, work))


@router.post(
    "/questions/{question_id}/choose", status_code=201, response_model=ApiResponse[dict[str, Any]]
)
async def choose_question(
    project_id: UUID,
    workspace_id: UUID,
    question_id: str,
    body: Choice,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """A person chooses the main question: a new version of it, and of any question that was main
    before, with the decision and its reason on the record."""
    workspace = await _question_workspace(db, principal, project_id, workspace_id, write=True)
    by = str(principal.user.id)

    def work(record):
        chosen = _find(record, question_id)
        for other in phases.latest(list(record.items(Question))):
            if other.main and other.id != chosen.id:
                record.append(
                    other.model_copy(update={"id": "", "main": False, "based_on": [other.id]})
                )
        new = Question(
            **{
                **chosen.model_dump(exclude={"id", "based_on", "version"}),
                "main": True,
                "chosen_by": by,
                # the person keeps the agent's words as they were
                "source": "proposal_kept" if chosen.source == "agent" else chosen.source,
            },
            version=chosen.version + 1,
            based_on=[chosen.id],
        )
        record.append(new)
        record.append(
            Decision(stop="choose", subject=new.id, choice="main", reason=body.reason, by=by)
        )
        return new.model_dump(mode="json")

    return ok(await _run(request, workspace, principal, work))


@router.post("/decisions", status_code=201, response_model=ApiResponse[dict[str, Any]])
async def make_decision(
    project_id: UUID,
    workspace_id: UUID,
    body: DecisionMade,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """A person's decision at a stop (goal, domain, ethics...); ``known=false`` is "Tôi không
    biết", kept as such."""
    workspace = await _question_workspace(db, principal, project_id, workspace_id, write=True)

    def work(record):
        decision = Decision(**body.model_dump(), by=str(principal.user.id))
        record.append(decision)
        return decision.model_dump(mode="json")

    return ok(await _run(request, workspace, principal, work))


@router.post("/phase", status_code=201, response_model=ApiResponse[dict[str, Any]])
async def change_phase(
    project_id: UUID,
    workspace_id: UUID,
    body: PhaseChange,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """Move the stage to another phase; going back needs a reason."""
    workspace = await _question_workspace(db, principal, project_id, workspace_id, write=True)
    by = str(principal.user.id)
    return ok(
        await _run(
            request,
            workspace,
            principal,
            lambda r: phases.enter(r, body.to, by, body.reason).model_dump(mode="json"),
        )
    )
