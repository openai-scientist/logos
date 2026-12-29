"""The routes of a design Workspace: create a design on a question and a
data handoff, record the researcher's decisions, deviations and statement, read the Protocol the
standard fills with its problems, submit it, and let the Project Manager approve (and lock) or
return it; assignments of questions to members; comparison of two designs; the standard.

Every refusal names its rule in ``error.reason`` (``SEALED_ROWS_SPENT``); a refused submission lists
each blocking problem in ``error.details``. No route returns a row of data: the data facts are
names, counts and states."""

from __future__ import annotations

from dataclasses import replace
from datetime import date
from typing import Any, Literal
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, Request, Response
from logos_agent.glossary import terms_in
from logos_design import (
    Decisions,
    DesignError,
    Deviation,
    differences,
    inputs,
    load,
    lock_hash,
    submit_problems,
)
from logos_design import check as dry_check
from logos_design import critique as review
from logos_design.brief import brief
from logos_design.brief import label as field_label
from logos_design.ceiling import check_pinnable
from logos_design.fill import Filled
from logos_design.model import DataLimit, Protocol
from logos_design.standard import standard_of
from logos_design.steps import steps
from pydantic import BaseModel, Field, ValidationError, model_validator
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.service import (
    ensure_writable_project,
    other_managers,
    require_project_access,
)
from management.core.errors import APIError
from management.core.responses import ApiResponse, error_response, ok
from management.core.roles import ProjectRole
from management.core.sessions import Principal, require_active_csrf, require_active_principal
from management.db.session import get_db
from management.notifications.service import notify_project_members
from management.projects.settings_service import effective_section
from management.workspace import assigned, objects, plain, runs, skill_context
from management.workspace.access import workspace_in
from management.workspace.configuration import in_use
from management.workspace.data.store import Actor
from management.workspace.design import (
    aggregates,
    assistant,
    build,
    critic,
    exports,
    facts,
    hand_on,
    handoff,
    intake,
    run,
    service,
    toolkit,
)
from management.workspace.design import review as step_agents
from management.workspace.design.follow import follow
from management.workspace.design.initiative import turn_ended
from management.workspace.design.service import KIND, Design
from management.workspace.models import Workspace
from management.workspace.record import append_record, caused_by, study_reads, study_writes
from management.workspace.turns import ensure_turn_allowed

router = APIRouter(
    prefix="/{project_id}/workspaces/{workspace_id}/design", tags=["workspace design"]
)


class QuestionRef(BaseModel):
    object_id: str = Field(min_length=1, max_length=64)
    version: int = Field(ge=1)


class ExternalQuestion(BaseModel):
    question_type: Literal[
        "describe",
        "compare_groups",
        "predict",
        "compare_methods",
        "ablation",
        "cluster",
        "forecast",
        "explore",
    ]
    text: str = Field(min_length=1, max_length=2000)
    looked: Literal["before", "after", "unknown"] = "unknown"
    max_claim: str | None = Field(default=None, max_length=400)
    why_matters: str | None = Field(default=None, max_length=2000)


class DesignCreate(BaseModel):
    title: str = Field(min_length=1, max_length=120)
    data_workspace_id: UUID
    question: QuestionRef | None = None
    external: ExternalQuestion | None = None


class DesignFromInput(BaseModel):
    title: str = Field(min_length=1, max_length=120)
    hypothesis_id: str = Field(min_length=1, max_length=120)
    #: A document of the Design Input Standard (``logos.design-input/1.0``).
    input: dict[str, Any]


class DesignInputExport(BaseModel):
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    fields: dict[str, Any]


class DesignFromHandoff(DesignInputExport):
    title: str = Field(min_length=1, max_length=120)
    hypothesis_id: str = Field(min_length=1, max_length=120)


class DesignCheck(BaseModel):
    """What designs would be made from: a file of the Design Input Standard (``input``), or the
    reviewed ``fields`` of one snapshot of an accepted link."""

    hypothesis_ids: list[str] = Field(min_length=1, max_length=20)
    input: dict[str, Any] | None = None
    link_id: str | None = Field(default=None, max_length=200)
    sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    fields: dict[str, Any] | None = None

    @model_validator(mode="after")
    def _one_source(self) -> DesignCheck:
        handed = (self.link_id, self.sha256, self.fields)
        if (self.input is None) == any(part is None for part in handed):
            raise ValueError("give either input, or link_id, sha256 and fields")
        return self


class DecisionsPut(BaseModel):
    decisions: dict[str, Any]
    base_seq: int = Field(ge=0)
    #: The fields whose value the researcher took from the assistant's proposal (set_by
    #: ``agent_accepted`` in the record of choices).
    accepted: list[str] = Field(default_factory=list, max_length=20)


class DeviationsPut(BaseModel):
    deviations: list[dict[str, Any]]
    base_seq: int = Field(ge=0)


class StatementPut(BaseModel):
    statement: str = Field(min_length=1, max_length=8000)
    #: ``plan``: the sentence was written from the plan's own rule and signed as it was
    drafted_by: Literal["plan"] | None = None
    base_seq: int = Field(ge=0)


class ReturnBody(BaseModel):
    reason: str = Field(min_length=10, max_length=4000)


class RunFunctionPut(BaseModel):
    """The run function's text, or none to go back to the platform's."""

    source: str | None = Field(default=None, max_length=200_000)
    base_seq: int = Field(ge=0)


class AnswerPut(BaseModel):
    resolution: Literal["fixed", "answered", "limit"]
    reason: str | None = Field(default=None, max_length=4000)
    base_seq: int = Field(ge=0)


class AssignBody(BaseModel):
    question_key: str = Field(min_length=1, max_length=120)
    assignee_user_id: UUID
    due: date | None = None


# --- access --------------------------------------------------------------------------------------


async def _workspace(
    db: AsyncSession,
    principal: Principal,
    project_id: UUID,
    workspace_id: UUID,
    *,
    write: bool = False,
    manage: bool = False,
):
    project, membership = await require_project_access(
        db, principal, project_id, contribute=write and not manage, manage=manage
    )
    if write or manage:
        ensure_writable_project(project)
    row = await workspace_in(db, project_id, workspace_id)
    if row.kind != "design":
        raise APIError(409, "NOT_A_DESIGN_WORKSPACE", "This route is for a design Workspace")
    return row, membership


async def _design(
    db: AsyncSession, workspace: Workspace, design_id: str, *, for_update: bool = False
) -> Design:
    found = await service.design_of(db, workspace.id, design_id, for_update=for_update)
    if found is None:
        raise APIError(404, "NOT_FOUND", "Design was not found")
    return found


async def _ensure_editor(db, workspace: Workspace, design: Design, membership, user_id: UUID):
    """The creator of the design, the member its question is assigned to, or the Project
    Manager."""
    if membership.role_code == ProjectRole.MANAGER or design.created_by == str(user_id):
        return
    key = _question_key(design)
    for item in await service.assignments_of(db, workspace.id):
        if item["question_key"] == key and item["assignee_user_id"] == str(user_id):
            return
    raise APIError(
        403,
        "DESIGN_NOT_YOURS",
        "Only the designer, the member the question is assigned to, or the Project Manager "
        "changes this design",
        reason="NOT_YOUR_DESIGN",
    )


def _question_key(design: Design) -> str:
    return f"{design.question.object_id}:{design.question.version}"


def _hypothesis_label(design: Design) -> str | None:
    """"H1": the hypothesis's own short id, or its place in the input document; None when typed
    in by hand. The same rule the design's page shows."""
    hid = (design.question.hypothesis or {}).get("id")
    if not isinstance(hid, str) or not hid:
        return None
    if len(hid) <= 8:
        return hid
    family = design.question.family
    ids = [] if family is None else [m.id for m in family.members]
    return f"H{ids.index(hid) + 1}" if hid in ids else None


def _ensure_editable(design: Design) -> None:
    if design.status not in service.EDITABLE:
        raise APIError(
            409,
            "DESIGN_SUBMITTED",
            f"This design is {design.status}: it waits for the Project Manager and cannot change",
            reason="SUBMISSION_NOT_READY",
        )


def _ensure_fresh(design: Design, base_seq: int) -> None:
    if base_seq != design.last_seq:
        raise APIError(
            409,
            "DESIGN_CHANGED",
            "Someone changed this design since you loaded it: reload it and apply your change "
            "again",
            reason="CHANGED_SINCE_LOADED",
        )


def _refused(error: DesignError) -> APIError:
    return APIError(409, "DESIGN_REFUSED", error.message, reason=error.code)


# --- views ---------------------------------------------------------------------------------------


def _said(protocol: Protocol, shown: Any) -> Any:
    """``shown`` as a person reads it, the plan's own methods by their titles."""
    return plain.say(
        shown,
        columns=[c.name for c in protocol.data.columns],
        more={m.id: m.label for m in protocol.decisions.own_methods},
    )


def _shown(protocol: Protocol) -> dict[str, Any]:
    """The plan, with the notes of its review in words; its hash is that of the plan itself."""
    body = protocol.model_dump(mode="json")
    return body | {"critique": _said(protocol, body.get("critique"))}


async def _view(
    db: AsyncSession, workspace: Workspace, design: Design, user_id: UUID | None, membership=None
) -> dict[str, Any]:
    data = await facts.with_current_exposure(db, workspace.project_id, design.data)
    design = replace(design, data=data)
    held = await service.sealed_held_by_other(db, workspace.project_id, design)
    try:
        made = service.filled(design, held_by=held)
    except DesignError as error:
        raise _refused(error) from error
    protocol = None if made is None else made.protocol
    problems = [] if made is None else made.problems
    blockers = [] if made is None else submit_problems(made.protocol, made.problems)
    locked = await service.locked_protocol(db, workspace.project_id, design)
    if locked is not None:  # a locked design shows the Protocol it was locked with
        protocol, problems, blockers = locked, [], []
    current = await objects.lookup(db, workspace.project_id, design.question.object_id)
    stale_question = (
        not design.question.external
        and current is not None
        and current.get("version", design.question.version) > design.question.version
    )
    if design.handoff is not None:
        stale_question = not await intake.still_current(db, workspace, design.handoff)
    limits = list(protocol.limits) if protocol else []
    spent = facts.sealed_spent(design.data)
    if design.data.sealed is not None and spent is None:
        limits.append(facts.SPENT_UNKNOWN)
    running = run.running(design)
    stale_data = await facts.data_stale(db, design)
    return {
        "id": design.object_id,
        "title": design.title,
        "status": design.status,
        "versions": design.versions,
        "created_by": design.created_by,
        "question": design.question.model_dump(mode="json"),
        **({"handoff": design.handoff} if design.handoff is not None else {}),
        "data": {
            "workspace_id": design.data_workspace_id,
            "clean_version_id": design.data.clean_version_id,
            "rows": design.data.rows,
            "outcome": design.data.outcome,
            "outcome_kind": design.data.outcome_kind,
            "readiness": design.data.readiness,
            "sealed_rows": None if design.data.sealed is None else design.data.sealed.rows,
            "sealed_spent": spent,
            "sealed_opened_here": bool(spent)
            and await facts.opened_for(db, workspace.project_id, design.data, design.object_id),
            "constraints": [c.model_dump(mode="json") for c in design.data.constraints],
            "columns": [c.model_dump(mode="json") for c in design.data.columns],
        },
        "decisions": None if design.decisions is None else design.decisions.model_dump(mode="json"),
        "deviations": [d.model_dump(mode="json") for d in design.deviations],
        "statement": design.statement,
        "base_seq": design.last_seq,
        "protocol": None if protocol is None else _shown(protocol),
        # the plan on one page, for the person who locks it
        "brief": None
        if protocol is None
        else (
            page := _said(
                protocol,
                brief(protocol, alone=design.alone, accepted=design.accepted, whys=design.whys),
            )
        )
        | {"terms": terms_in(page)},
        "problems": [p.model_dump() for p in problems],
        "submit_blockers": [p.model_dump() for p in blockers],
        "limits": list(dict.fromkeys(limits)),
        "stale": {
            "question": stale_question,
            "data": stale_data,
            "movable": stale_data and await facts.data_movable(db, design),
        },
        "sealed_held_by": held,
        "run_function": {
            "by": design.run_by if design.run_source else "platform",
            "sha256": None if protocol is None else protocol.run_function_sha256,
        },
        "dry_run": {
            "running": running,
            "attempts": 0 if protocol is None else len(run.failures(design, protocol)),
            "budget": 1 + int(load().budgets["dry_run_fixes"]),
        },
        "critique": {
            "runs": 0
            if protocol is None
            else service.critique_attempts(design, dry_check.content_hash(protocol)),
            "stale": any(p.code == "REVIEW_STALE" for p in problems),
            "skills": (design.critic or {}).get("skills", {}),
            "budget": int(load().budgets["critique_runs"]),
        },
        "suggestions": await toolkit.suggestions_of(db, workspace.id, design.object_id),
        "reviews": design.reviews,
        "drafts": design.drafts,
        "family": await _family_light(db, workspace, design),
        # what the agents' reviews and the critic's checks were made on: they hold for this hash
        "plan_hash": None if protocol is None else dry_check.content_hash(protocol),
        "fix_checks": _fix_checks(design, protocol),
        "steps": steps(design.status, protocol, problems, running),
    }


def _fix_checks(design: Design, protocol: Protocol | None) -> dict[str, Any]:
    """The critic's verdict on each item marked fixed, when it read this version of the plan."""
    if protocol is None or not design.verified:
        return {}
    now = dry_check.content_hash(protocol)
    return (
        dict(design.verified.get("checks", {})) if design.verified.get("plan_hash") == now else {}
    )


async def _family_light(db: AsyncSession, workspace: Workspace, design: Design):
    """The designs made from the same input document, to move between them: none when the design
    came alone."""
    key = design.family_key
    if key is None:
        return None
    members = service.family_of(await service.designs_of(db, workspace.id), key)
    made = {(d.question.hypothesis or {}).get("id"): d for d in members}
    return {
        "key": key,
        "members": [
            {
                "hypothesis": m.id,
                "statement": m.statement,
                "primary": m.primary,
                "design_id": made[m.id].object_id if m.id in made else None,
                "status": made[m.id].status if m.id in made else None,
            }
            for m in design.question.family.members  # type: ignore[union-attr]
        ],
    }


# --- routes --------------------------------------------------------------------------------------


@router.get("/standard", response_model=ApiResponse[dict[str, Any]])
async def read_standard(
    project_id: UUID,
    workspace_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """The design standard the designs are filled by: metrics, models, arms, schemes and tests with
    their texts, sensitivity analyses and budgets."""
    await _workspace(db, principal, project_id, workspace_id)
    await db.commit()
    standard = load()
    return ok({"id": standard.id, **standard.data})


@router.post("/designs", status_code=201, response_model=ApiResponse[dict[str, Any]])
async def create_design(
    project_id: UUID,
    workspace_id: UUID,
    body: DesignCreate,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """Create a design: pin the question (approved or committed, or typed in by hand as an
    external source) and the data Workspace's handoff (published). Version 1 is the draft."""
    if (body.question is None) == (body.external is None):
        raise APIError(
            422, "QUESTION_REQUIRED", "Give either a question object or one typed in by hand"
        )
    workspace, _ = await _workspace(db, principal, project_id, workspace_id, write=True)
    data = await facts.data_facts(
        request.app.state, db, project_id, body.data_workspace_id, principal.user.id
    )
    async with study_writes(request.app.state, workspace.id) as writes:
        if body.external is not None:
            pinned = await objects.pin_input(
                writes,
                workspace,
                actor_user_id=principal.user.id,
                external={
                    "title": body.external.text[:80],
                    "source": "typed by hand",
                    **body.external.model_dump(),
                },
            )
            question = await facts.question_facts(
                writes, project_id, pinned.object_id, pinned.version
            )
        else:
            assert body.question is not None
            question = await facts.question_facts(
                writes, project_id, body.question.object_id, body.question.version
            )
        try:
            check_pinnable(question, data)
        except DesignError as error:
            raise _refused(error) from error
        if body.question is not None:
            active = await objects.active_inputs(writes, workspace.id)
            if not any(
                i.object_id == question.object_id and i.version == question.version for i in active
            ):
                await objects.pin_input(
                    writes,
                    workspace,
                    actor_user_id=principal.user.id,
                    object_id=question.object_id,
                    version=question.version,
                )
        made = await objects.create_object(
            writes,
            workspace,
            object_kind=KIND,
            data={
                "title": body.title,
                "created_by": str(principal.user.id),
                "question": question.model_dump(mode="json"),
                "data": data.model_dump(mode="json"),
                "data_workspace_id": str(body.data_workspace_id),
                **await _configured(writes, workspace),
            },
            status="draft",
            actor_kind="user",
            actor_user_id=principal.user.id,
            based_on=[objects.ref("question", question.object_id, question.version)],
            summary=f"New plan: {body.title}.",
        )
        design = await _design(writes, workspace, made.object_id)
        view = await _view(writes, workspace, design, principal.user.id)
    return ok(view)


@router.get("/sessions/waiting", response_model=ApiResponse[list[dict[str, Any]]])
async def waiting_sessions(
    project_id: UUID,
    workspace_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
    design_id: str | None = None,
    others: bool = False,
) -> ApiResponse[list[dict[str, Any]]]:
    """Find the sessions behind approvals the screen can show after a reload. ``others``: instead,
    the conversations of other members that wait for them, with whom each one waits for: they keep
    the Run open, and only their member can answer in them."""
    from sqlalchemy import and_, or_, select

    from management.workspace.models import AgentSession

    workspace, _ = await _workspace(db, principal, project_id, workspace_id)
    whose = (
        AgentSession.created_by.is_distinct_from(principal.user.id)
        if others
        else AgentSession.created_by == principal.user.id
    )
    owned = and_(whose, AgentSession.design_id.is_not(None))
    if design_id is not None:
        scope = and_(owned, AgentSession.design_id == design_id)
    else:
        scope = owned if others else or_(AgentSession.design_id.is_(None), owned)
    from management.workspace.session_scope import current_sessions

    query = select(AgentSession).where(
        AgentSession.workspace_id == workspace.id,
        AgentSession.status == "waiting_approval",
        scope,
    )
    rows = await db.scalars(await current_sessions(db, workspace.id, query))
    found = [
        {
            "id": str(r.id),
            "turn_id": r.turn_id,
            **({"design_id": r.design_id} if r.design_id is not None else {}),
            **({"asked_user_id": str(r.created_by) if r.created_by else None} if others else {}),
        }
        for r in rows
    ]
    await db.commit()
    return ok(found)


@router.post(
    "/designs/{design_id}/sessions/{session_id}/dismiss",
    response_model=ApiResponse[None],
    summary="Take back what the assistant waits on a member for",
)
async def dismiss_waiting(
    project_id: UUID,
    workspace_id: UUID,
    design_id: str,
    session_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[None]:
    """For when the member asked is away: nothing of the proposal is applied, the paused turn ends
    cancelled in the name of who dismissed it, and the Run can be finished again. It answers
    nothing for them: their conversation stays their own. 409 ``NOTHING_WAITING`` when they
    answered meanwhile."""
    from management.workspace.models import AgentSession

    workspace, membership = await _workspace(db, principal, project_id, workspace_id, write=True)
    await db.commit()
    async with study_writes(request.app.state, workspace.id) as writes:
        design = await _design(writes, workspace, design_id)
        await _ensure_editor(writes, workspace, design, membership, principal.user.id)
        session = await writes.get(AgentSession, session_id)
        found = (
            session is not None
            and session.workspace_id == workspace.id
            and session.design_id == design_id
            and session.run_id is not None
        )
        if not found or not await runs.put_down_questions(
            writes, workspace, session.run_id, principal.user.id, session_id=session_id
        ):
            raise APIError(
                409, "NOTHING_WAITING", "Nothing waits here any more: it was answered or taken back"
            )
    return ok(None, "Proposal dismissed")


@router.post(
    "/designs/{design_id}/ask", status_code=202, response_model=ApiResponse[dict[str, Any]]
)
async def ask_assistant(
    project_id: UUID,
    workspace_id: UUID,
    design_id: str,
    body: assistant.Ask,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """A question to the researcher's assistant about this design, with what they have on
    screen: the conversation goes on in their own session (its memory kept), the answer comes on
    the Workspace's stream."""
    workspace, _ = await _workspace(db, principal, project_id, workspace_id, write=True)
    await db.commit()
    async with study_reads(request.app.state, workspace.id) as reads:
        design = await _design(reads, workspace, design_id)
        view = await _view(reads, workspace, design, principal.user.id)
    text = assistant.prefix(design) + body.text.strip() + assistant.screen_block(view, body.screen)
    turn_id, session_id = await assistant.start(
        request.app.state,
        workspace,
        None,
        principal.user.id,
        text,
        step=assistant.focus_step(view, body.screen),
        base_seq=design.revision,
        design_id=design.object_id,
        said=body.text.strip(),
    )
    return ok({"turn_id": turn_id, "session_id": str(session_id)})


@router.get("/input-standard", response_model=ApiResponse[dict[str, Any]])
async def read_input_standard(
    project_id: UUID,
    workspace_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """The Design Input Standard as JSON Schema: what the stages before the design hand it."""
    await _workspace(db, principal, project_id, workspace_id)
    await db.commit()
    return ok({"id": inputs.SCHEMA, "schema": inputs.schema()})


@router.get("/handoff/{link_id}")
async def design_handoff(
    project_id: UUID,
    workspace_id: UUID,
    link_id: str,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[dict[str, Any]]]:
    workspace, _ = await _workspace(db, principal, project_id, workspace_id)
    _, snapshots = await intake.received(db, workspace, link_id)
    return ok([{"document": s.document, "sha256": s.document_sha256} for s in snapshots])


@router.get("/handoff/{link_id}/draft")
async def design_handoff_draft(
    project_id: UUID,
    workspace_id: UUID,
    link_id: str,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[dict[str, Any]]]:
    """A draft of the design fields of each snapshot the link hands on, read from the handoff and
    the Data Card it pins: suggestions to review, checked again when a design is made."""
    from management.workspace.design import draft

    workspace, _ = await _workspace(db, principal, project_id, workspace_id)
    return ok(await draft.drafts(db, workspace, link_id))


@router.post("/handoff/{link_id}/input")
async def export_design_input(
    project_id: UUID,
    workspace_id: UUID,
    link_id: str,
    body: DesignInputExport,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    workspace, _ = await _workspace(db, principal, project_id, workspace_id, write=True)
    approved = await intake.build_input(db, workspace, link_id, body.sha256, body.fields)
    return ok(approved.document)


@router.post("/handoff/{link_id}/designs", status_code=201)
async def create_design_from_handoff(
    project_id: UUID,
    workspace_id: UUID,
    link_id: str,
    body: DesignFromHandoff,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    workspace, _ = await _workspace(db, principal, project_id, workspace_id, write=True)
    approved = await intake.build_input(db, workspace, link_id, body.sha256, body.fields)
    return await _create_standard_design(
        request,
        db,
        workspace,
        principal,
        body.title,
        body.hypothesis_id,
        approved.document,
        approved=approved,
    )


@router.post("/designs/check", response_model=ApiResponse[dict[str, Any]])
async def check_design_input(
    project_id: UUID,
    workspace_id: UUID,
    body: DesignCheck,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """Whether designs can be made from this, asked before a Run is opened for them so a refusal
    leaves no empty Run. Nothing is written. Refused with the error that making them would give
    when none of the hypotheses can be designed; the ones that cannot are named otherwise."""
    workspace, _ = await _workspace(db, principal, project_id, workspace_id, write=True)
    document = body.input
    if document is None:
        approved = await intake.build_input(db, workspace, body.link_id, body.sha256, body.fields)
        document = approved.document
    doc = _standard_input(document)
    gaps = {hid: _gaps(doc, hid) for hid in dict.fromkeys(body.hypothesis_ids)}
    ready = [hid for hid, missing in gaps.items() if not missing]
    if not ready:
        return _incomplete(request, next(iter(gaps.values())))
    if body.input is not None:
        # a handoff's data was checked against its publication; a file only says what it read
        await _input_data(request.app.state, db, project_id, principal.user.id, doc)
    refused = [
        {"hypothesis": hid, "message": "; ".join(g.message for g in missing)}
        for hid, missing in gaps.items()
        if missing
    ]
    return ok({"ready": ready, "refused": refused})


def _standard_input(document: dict[str, Any]):
    try:
        return inputs.DesignInput.model_validate(document)
    except ValidationError as error:
        first = error.errors()[0]
        where = ".".join(str(x) for x in first["loc"])
        raise APIError(
            422, "INPUT_INVALID", f"{where}: {first['msg']}", reason="INPUT_INVALID"
        ) from error


def _gaps(doc, hypothesis_id: str) -> list:
    if doc.hypothesis(hypothesis_id) is None:
        raise APIError(
            422, "INPUT_INVALID", f"No hypothesis {hypothesis_id!r} in the input",
            reason="INPUT_INVALID",
        )  # fmt: skip
    return inputs.required_gaps(doc, hypothesis_id)


def _incomplete(request: Request, missing: list):
    return error_response(
        409,
        "INPUT_INCOMPLETE",
        "The input lacks what the design needs: " + "; ".join(g.message for g in missing),
        getattr(request.state, "request_id", None),
        details=[{"field": g.field, "message": g.message} for g in missing],
        reason="INPUT_INVALID",
    )


@router.post("/designs/from-input", status_code=201, response_model=ApiResponse[dict[str, Any]])
async def create_design_from_input(
    project_id: UUID,
    workspace_id: UUID,
    body: DesignFromInput,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """A new design from a document of the Design Input Standard: the data version it names is
    pinned from its data Workspace (and must be the one the document describes), the hypothesis
    becomes the design's question, the researcher's own words its first decisions, and the
    hypothesis stage's suggestions proposals. A required field missing refuses it, each by name."""
    workspace, _ = await _workspace(db, principal, project_id, workspace_id, write=True)
    return await _create_standard_design(
        request, db, workspace, principal, body.title, body.hypothesis_id, body.input
    )


async def _create_standard_design(
    request, db, workspace, principal, title, hypothesis_id, document, *, approved=None
):
    doc = _standard_input(document)
    missing = _gaps(doc, hypothesis_id)
    if missing:
        return _incomplete(request, missing)
    data = await _input_data(request.app.state, db, workspace.project_id, principal.user.id, doc)
    if approved is not None:
        conditions = [
            DataLimit(id=f"handoff-condition-{i}", kind="handoff_condition", text=condition)
            for i, condition in enumerate(approved.provenance["conditions"], start=1)
        ]
        data = data.model_copy(update={"limitations": [*data.limitations, *conditions]})
    object_id = await _create_from_input(
        request.app.state,
        workspace,
        principal.user.id,
        doc,
        hypothesis_id,
        title,
        data,
        approved=approved,
    )
    async with study_writes(request.app.state, workspace.id) as writes:
        design = await _design(writes, workspace, object_id)
        return ok(await _view(writes, workspace, design, principal.user.id))


class FamilyFromInput(BaseModel):
    #: The title of each design: the hypothesis's id is put before it.
    title: str = Field(min_length=1, max_length=100)
    #: The hypotheses to design; every one of the document when empty.
    hypothesis_ids: list[str] = Field(default_factory=list, max_length=20)
    input: dict[str, Any]


@router.post(
    "/designs/from-input/family", status_code=201, response_model=ApiResponse[dict[str, Any]]
)
async def create_family_from_input(
    project_id: UUID,
    workspace_id: UUID,
    body: FamilyFromInput,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """A design for each hypothesis of a document of the Design Input Standard, read together as
    one family. A hypothesis the input cannot design yet is refused by name; the others are
    made. Refused as a whole only when none can be made."""
    doc = _standard_input(body.input)
    wanted = body.hypothesis_ids or [h.id for h in doc.hypotheses]
    unknown = [h for h in wanted if doc.hypothesis(h) is None]
    if unknown:
        raise APIError(
            422,
            "INPUT_INVALID",
            f"No hypothesis {unknown[0]!r} in the input",
            reason="INPUT_INVALID",
        )
    workspace, _ = await _workspace(db, principal, project_id, workspace_id, write=True)
    async with study_reads(request.app.state, workspace.id) as reads:
        known = {
            (d.question.hypothesis or {}).get("id")
            for d in await service.designs_of(reads, workspace.id)
            if d.family_key == inputs.family_key(doc)
        }
    refused: list[dict[str, Any]] = []
    ready: list[str] = []
    for hid in wanted:
        if hid in known:
            refused.append({"hypothesis": hid, "message": "A design of this hypothesis exists."})
            continue
        missing = inputs.required_gaps(doc, hid)
        if missing:
            refused.append({"hypothesis": hid, "message": "; ".join(g.message for g in missing)})
            continue
        ready.append(hid)
    if not ready:
        return error_response(
            409,
            "INPUT_INCOMPLETE",
            "No hypothesis of the input can be designed: "
            + "; ".join(f"{r['hypothesis']}: {r['message']}" for r in refused),
            getattr(request.state, "request_id", None),
            details=[{"field": r["hypothesis"], "message": r["message"]} for r in refused],
            reason="INPUT_INVALID",
        )
    data = await _input_data(request.app.state, db, project_id, principal.user.id, doc)
    made = []
    for hid in ready:
        object_id = await _create_from_input(
            request.app.state,
            workspace,
            principal.user.id,
            doc,
            hid,
            f"{hid}: {body.title}"[:120],
            data,
        )
        made.append({"hypothesis": hid, "id": object_id})
    return ok({"family": inputs.family_key(doc), "created": made, "refused": refused})


async def _input_data(app_state, db: AsyncSession, project_id: UUID, user_id: UUID, doc):
    """The data facts of the version a document describes, tightened by its dictionary: refused
    when the data Workspace publishes another version."""
    try:
        data_workspace = UUID(doc.data.workspace_id)
    except ValueError as error:
        raise APIError(
            422, "INPUT_INVALID", "The input does not name a data Workspace of this project"
        ) from error
    if not doc.data.clean_version_id.startswith("cleanversion-"):
        data = await facts.published_input(db, app_state, project_id, data_workspace, doc.data)
        await db.commit()
        return inputs.tightened(data, doc)
    data = await facts.data_facts(app_state, db, project_id, data_workspace, user_id)
    if (data.clean_version_id, data.clean_sha256) != (
        doc.data.clean_version_id,
        doc.data.sha256,
    ):
        raise APIError(
            409,
            "INPUT_DATA_MISMATCH",
            "The input describes another version of the data than the one the data Workspace "
            "publishes: write the input again on the published one",
            reason="INPUT_INVALID",
        )
    await db.commit()
    return inputs.tightened(data, doc)


async def _create_from_input(
    app_state,
    workspace,
    user_id: UUID,
    doc,
    hid: str,
    title: str,
    data,
    *,
    approved: intake.ApprovedInput | None = None,
    agent: bool = False,
) -> str:
    """One design from one hypothesis of a document: the hypothesis pinned as its question, the
    researcher's own words its first decisions, the hypothesis stage's suggestions proposals."""
    hypothesis = doc.hypothesis(hid)
    outcome = hypothesis.outcome
    declared = doc.data.column(outcome.column) if outcome is not None else None
    data = facts.with_outcome(
        data, outcome, declared_binary=bool(declared and declared.kind == "binary")
    )
    standard = load()
    offered = list(
        standard.metrics(data.outcome_kind).get("offered", [])
        + standard.metrics("compare_groups").get(data.outcome_kind, [])
        + standard.metrics("describe").get(data.outcome_kind, [])
    )
    async with study_writes(app_state, workspace.id) as writes:
        if agent and approved is not None:
            await writes.get(Workspace, workspace.id, with_for_update=True)
            for existing in await service.designs_of(writes, workspace.id):
                if (
                    existing.handoff == approved.provenance
                    and (existing.question.hypothesis or {}).get("id") == hid
                ):
                    return existing.object_id
        await facts.lock_publication(writes, workspace.project_id, data)
        data = await facts.with_current_exposure(writes, workspace.project_id, data)
        if approved is None:
            pinned = await objects.pin_input(
                writes,
                workspace,
                actor_user_id=user_id,
                external={
                    "title": hypothesis.statement[:80],
                    "source": f"design input ({doc.produced_by})",
                    "question_type": hypothesis.question_type,
                    "text": hypothesis.statement,
                    "looked": "after" if hypothesis.origin.kind == "exploration" else "before",
                },
            )
            question = inputs.question_of(doc, hid, pinned.object_id, pinned.version)
            refs = [objects.ref("question", question.object_id, question.version)]
        else:
            if not await intake.still_current(
                writes, workspace, approved.provenance, lock_source=True
            ):
                raise APIError(
                    409, "HANDOFF_STALE", "Publish and approve the current inputs again."
                )
            refs = approved.refs
            source = approved.provenance["question"]
            question = inputs.question_of(doc, hid, source["id"], source["version"])
            question = question.model_copy(update={"external": False})
        try:
            check_pinnable(question, data)
        except DesignError as error:
            raise _refused(error) from error
        made = await objects.create_object(
            writes,
            workspace,
            object_kind=KIND,
            data={
                "title": title,
                "created_by": str(user_id),
                "question": question.model_dump(mode="json"),
                "data": data.model_dump(mode="json"),
                "data_workspace_id": str(UUID(doc.data.workspace_id)),
                "input": doc.model_dump(mode="json", by_alias=True),
                **await _configured(writes, workspace),
                **({"handoff": approved.provenance} if approved is not None else {}),
            },
            status="draft",
            actor_kind="agent" if agent else "user",
            actor_user_id=user_id,
            based_on=refs,
            summary=f"New plan from the input document: {title}.",
        )
        decisions, proposals = inputs.prefilled(doc, hid, offered)
        if agent:
            decisions = decisions.model_copy(
                update={
                    "sesoi": None,
                    "sesoi_basis": None,
                    "sesoi_source": None,
                    "sesoi_unknown": False,
                }
            )
        # the level starts where the data allow it: confirmation only under the ceiling. The level
        # asked for is kept, and the lowered one is the platform's, not a decision of the person
        level_asked = decisions.level
        if decisions.level == "confirmation":
            from logos_design import fill as fill_design

            try:
                ceiling = fill_design(question, data, decisions).protocol.ceiling
            except DesignError:
                ceiling = None
            if ceiling is not None and ceiling.level == "exploration":
                decisions = decisions.model_copy(update={"level": "exploration"})
        await append_record(
            writes,
            workspace.id,
            kind="design.decided",
            payload={
                "summary": "The first choices were taken from the input document.",
                "decisions": decisions.model_dump(mode="json"),
                "accepted": [],
                "prefilled": True,
                "level_asked": level_asked,
            },
            actor_kind="platform" if agent else "user",
            actor_user_id=user_id,
            object_id=made.object_id,
            object_kind=KIND,
        )
        for p in proposals:
            await append_record(
                writes,
                workspace.id,
                kind=toolkit.SUGGESTED,
                payload={
                    "summary": f"Suggested by the input document: {field_label(p['field'])}.",
                    **p,
                },
                actor_kind="platform",
                actor_user_id=user_id,
                actor_label=f"input:{doc.produced_by}"[:80],
                object_id=made.object_id,
                object_kind=KIND,
            )
    async with study_writes(app_state, workspace.id) as writes:
        design = await _design(writes, workspace, made.object_id)
        await aggregates.ensure(app_state, writes, workspace, design, Actor("user", user_id, None))
    async with study_writes(app_state, workspace.id) as writes:
        design = await _design(writes, workspace, made.object_id)
        await build.record(writes, workspace, design, user_id, "made")
    # the question may stand on a version Data corrected since: the plan reads the corrected one
    await follow(app_state, workspace.id, user_id)
    # the agents read the first plan at once: the researcher meets them at work
    if not agent and getattr(app_state, "design_auto_review", True):
        try:
            await start_review(app_state, workspace, design, "plan", user_id)
        except APIError:
            pass
    return made.object_id


@router.get("/designs", response_model=ApiResponse[list[dict[str, Any]]])
async def list_designs(
    project_id: UUID,
    workspace_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[dict[str, Any]]]:
    """The Design History: every design of the Workspace, grouped by question by the client, with
    its status, versions and level; rejected ones stay."""
    workspace, _ = await _workspace(db, principal, project_id, workspace_id)
    out = []
    for design in await service.designs_of(db, workspace.id):
        made = None
        if design.decisions is not None:
            try:
                made = service.filled(design)
            except DesignError:
                made = None
        locked = await service.locked_protocol(db, project_id, design)
        if locked is not None:  # the Protocol it was locked with, not the draft filled anew
            made = Filled(protocol=locked, problems=[])
        out.append(
            {
                "id": design.object_id,
                "title": design.title,
                "status": design.status,
                "version": design.latest["version"],
                "created_by": design.created_by,
                "question": {"key": _question_key(design), "text": design.question.text},
                "hypothesis": _hypothesis_label(design),
                "level": None if made is None else made.protocol.level,
                "runs": None if made is None else len(made.protocol.matrix),
                "locked_hash": None if design.committed is None else design.committed.get("hash"),
                "metric": None if made is None else made.protocol.analysis.primary_metric,
                "question_type": design.question.question_type,
                "dry_run": None
                if made is None or made.protocol.dry_run is None
                else made.protocol.dry_run.status,
                "steps": [
                    s["state"]
                    for s in steps(
                        design.status,
                        None if made is None else made.protocol,
                        [] if made is None else made.problems,
                        run.running(design),
                    )
                ],
            }
        )
    await db.commit()
    return ok(out)


@router.get("/designs/{design_id}", response_model=ApiResponse[dict[str, Any]])
async def read_design(
    project_id: UUID,
    workspace_id: UUID,
    design_id: str,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """One design: its inputs, decisions, the Protocol the standard fills now with every problem,
    what blocks its submission, its versions and whether its question went stale."""
    workspace, membership = await _workspace(db, principal, project_id, workspace_id)
    design = await _design(db, workspace, design_id)
    view = await _view(db, workspace, design, principal.user.id, membership)
    await db.commit()
    return ok(view)


async def _record_event(
    request: Request,
    project_id: UUID,
    workspace_id: UUID,
    design_id: str,
    principal: Principal,
    db: AsyncSession,
    *,
    kind: str,
    payload: dict[str, Any],
    base_seq: int,
) -> dict[str, Any]:
    workspace, membership = await _workspace(db, principal, project_id, workspace_id, write=True)
    await db.commit()
    async with study_writes(request.app.state, workspace.id) as writes:
        design = await _design(writes, workspace, design_id, for_update=True)
        await _ensure_editor(writes, workspace, design, membership, principal.user.id)
        _ensure_editable(design)
        _ensure_fresh(design, base_seq)
        await append_record(
            writes,
            workspace.id,
            kind=kind,
            payload=payload,
            actor_kind="user",
            actor_user_id=principal.user.id,
            object_id=design_id,
            object_kind=KIND,
        )
        design = await _design(writes, workspace, design_id)
        if kind not in ("design.decided", "design.deviation"):
            return await _view(writes, workspace, design, principal.user.id, membership)
    # the counts the power step reads, on the data host, after the decisions are kept; then the plan
    # is built again part by part, for the screen to show
    async with study_writes(request.app.state, workspace.id) as writes:
        design = await _design(writes, workspace, design_id)
        await aggregates.ensure(
            request.app.state, writes, workspace, design, Actor("user", principal.user.id, None)
        )
    async with study_writes(request.app.state, workspace.id) as writes:
        design = await _design(writes, workspace, design_id)
        await build.record(writes, workspace, design, principal.user.id, kind)
        design = await _design(writes, workspace, design_id)
        view = await _view(writes, workspace, design, principal.user.id, membership)
    # the agents read the plan again when it changed since their last review
    last = design.reviews.get("plan")
    auto = getattr(request.app.state, "design_auto_review", True)
    if auto and design.object_id in review_jobs(request.app.state):
        # they are reading an older plan: they read it again as soon as they finish
        review_again(request.app.state).add(design.object_id)
    elif auto and last is not None and last.get("plan_hash") != view.get("plan_hash"):
        try:
            await start_review(request.app.state, workspace, design, "plan", principal.user.id)
            async with study_reads(request.app.state, workspace.id) as reads:
                design = await _design(reads, workspace, design_id)
                view = await _view(reads, workspace, design, principal.user.id, membership)
        except APIError as error:
            if error.code == "REVIEW_RUNNING":
                review_again(request.app.state).add(design.object_id)
    return view


@router.put("/designs/{design_id}/decisions", response_model=ApiResponse[dict[str, Any]])
async def put_decisions(
    project_id: UUID,
    workspace_id: UUID,
    design_id: str,
    body: DecisionsPut,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """The researcher's decisions. They are checked as a whole: a malformed one is refused;
    what the standard finds wrong with them comes back as problems."""
    try:
        decisions = Decisions.model_validate(body.decisions)
    except ValidationError as error:
        raise APIError(
            422, "DECISIONS_INVALID", str(error.errors()[0]["msg"]), reason="DECISION_INVALID"
        ) from error
    return ok(
        await _record_event(
            request,
            project_id,
            workspace_id,
            design_id,
            principal,
            db,
            kind="design.decided",
            payload={
                "summary": "The researcher's choices.",
                "decisions": decisions.model_dump(mode="json"),
                "accepted": [f for f in body.accepted if f in toolkit.SUGGESTIBLE],
            },
            base_seq=body.base_seq,
        )
    )


@router.put("/designs/{design_id}/deviations", response_model=ApiResponse[dict[str, Any]])
async def put_deviations(
    project_id: UUID,
    workspace_id: UUID,
    design_id: str,
    body: DeviationsPut,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """The deviations from the standard, each with its reason; one the standard does
    not allow comes back as a problem."""
    try:
        deviations = [Deviation.model_validate(d) for d in body.deviations]
    except ValidationError as error:
        raise APIError(
            422, "DEVIATION_INVALID", str(error.errors()[0]["msg"]), reason="DEVIATION_INVALID"
        ) from error
    return ok(
        await _record_event(
            request,
            project_id,
            workspace_id,
            design_id,
            principal,
            db,
            kind="design.deviation",
            payload={
                "summary": "Departed from the usual way, with the reason.",
                "deviations": [d.model_dump(mode="json") for d in deviations],
            },
            base_seq=body.base_seq,
        )
    )


@router.put("/designs/{design_id}/statement", response_model=ApiResponse[dict[str, Any]])
async def put_statement(
    project_id: UUID,
    workspace_id: UUID,
    design_id: str,
    body: StatementPut,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """The researcher's statement: their own words, or the sentence written from the plan that they
    signed as it was, marked as such; the assistant goes on with it."""
    made = await _record_event(
        request,
        project_id,
        workspace_id,
        design_id,
        principal,
        db,
        kind="design.statement",
        payload={
            "summary": "Signed the sentence written from the plan's rule."
            if body.drafted_by
            else "Explained in the researcher's own words.",
            "statement": body.statement,
            **({"drafted_by": body.drafted_by} if body.drafted_by else {}),
        },
        base_seq=body.base_seq,
    )
    turn_ended(request.app.state, workspace_id, principal.user.id)
    return ok(made)


@router.post("/designs/{design_id}/refresh", response_model=ApiResponse[dict[str, Any]])
async def refresh_data(
    project_id: UUID,
    workspace_id: UUID,
    design_id: str,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """Read the data Workspace's handoff again. A new clean version is recorded and
    the design is filled on it; the same one changes nothing."""
    workspace, membership = await _workspace(db, principal, project_id, workspace_id, write=True)
    design = await _design(db, workspace, design_id)
    if design.data.publication_id is not None:
        await _ensure_editor(db, workspace, design, membership, principal.user.id)
        _ensure_editable(design)
        if not await facts.data_stale(db, design):
            return ok(await _view(db, workspace, design, principal.user.id, membership))
        data = await facts.newer_publication(request.app.state, db, project_id, design)
        await db.commit()
    else:
        data = await facts.data_facts(
            request.app.state, db, project_id, UUID(design.data_workspace_id), principal.user.id
        )
    async with study_writes(request.app.state, workspace.id) as writes:
        design = await _design(writes, workspace, design_id, for_update=True)
        await _ensure_editor(writes, workspace, design, membership, principal.user.id)
        _ensure_editable(design)
        if data.model_dump(mode="json") != design.data.model_dump(mode="json"):
            await service.refreshed(writes, workspace, design, data, principal.user.id, "user")
    # the counts are read once the move is saved, as when a design is made
    async with study_writes(request.app.state, workspace.id) as writes:
        design = await _design(writes, workspace, design_id)
        await aggregates.ensure(
            request.app.state, writes, workspace, design, Actor("user", principal.user.id, None)
        )
    async with study_writes(request.app.state, workspace.id) as writes:
        design = await _design(writes, workspace, design_id)
        return ok(await _view(writes, workspace, design, principal.user.id, membership))


async def _configured(db: AsyncSession, workspace: Workspace) -> dict[str, Any]:
    """What the configuration gives a design when it is made: its level, when one is set. The
    design keeps it, so a later change of the configuration reaches only new designs."""
    level = (await in_use(db, workspace))["design.alpha"]
    return {} if level is None else {"alpha": level}


async def _ensure_current_handoff(db: AsyncSession, workspace: Workspace, design: Design) -> None:
    await facts.lock_publication(db, workspace.project_id, design.data)
    if design.handoff is not None and not await intake.still_current(
        db, workspace, design.handoff, lock_source=True
    ):
        raise APIError(409, "HANDOFF_STALE", "Publish and approve the current inputs again.")
    design.data = await facts.with_current_exposure(db, workspace.project_id, design.data)


@router.post("/designs/{design_id}/submit", response_model=ApiResponse[dict[str, Any]])
async def submit_design(
    project_id: UUID,
    workspace_id: UUID,
    design_id: str,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
):
    """Submit the draft to the Project Manager: a new ``proposed`` version holding the
    whole Protocol. Refused with every blocking problem listed when anything blocks it."""
    workspace, membership = await _workspace(db, principal, project_id, workspace_id, write=True)
    await db.commit()
    async with study_writes(request.app.state, workspace.id) as writes:
        design = await _design(writes, workspace, design_id, for_update=True)
        await _ensure_editor(writes, workspace, design, membership, principal.user.id)
        _ensure_editable(design)
        await _ensure_current_handoff(writes, workspace, design)
        held = await service.sealed_held_by_other(writes, project_id, design)
        try:
            made = service.filled(design, held_by=held)
        except DesignError as error:
            raise _refused(error) from error
        if made is None:
            return error_response(
                409,
                "DESIGN_BLOCKED",
                "Make the decisions of the design first",
                getattr(request.state, "request_id", None),
                details=[{"field": "DECISION_INVALID", "message": "No decision is recorded yet."}],
                reason="SUBMISSION_NOT_READY",
            )
        stops = submit_problems(made.protocol, made.problems)
        if stops:
            return error_response(
                409,
                "DESIGN_BLOCKED",
                "This design cannot be submitted yet: "
                + ", ".join(dict.fromkeys(p.code for p in stops)),
                getattr(request.state, "request_id", None),
                details=[{"field": p.code, "message": p.message} for p in stops],
                reason="SUBMISSION_NOT_READY",
            )
        after_lock = design.committed is not None
        await objects.create_object(
            writes,
            workspace,
            object_kind=KIND,
            object_id=design_id,
            data={
                "protocol": made.protocol.model_dump(mode="json"),
                "warnings": [p.model_dump() for p in made.problems if not p.blocking],
                "after_lock": after_lock,
            },
            status="proposed",
            actor_kind="user",
            actor_user_id=principal.user.id,
            based_on=[objects.ref("question", design.question.object_id, design.question.version)],
            labels=["design_deviation"] if after_lock else [],
            summary=f"Sent for approval: {design.title}.",
        )
        await runs.refresh_status(writes, workspace)
        await notify_project_members(
            writes,
            project_id,
            "design_submitted",
            actor_user_id=principal.user.id,
            roles=[ProjectRole.MANAGER],
            exclude_user_id=principal.user.id,
            note=design.title,
            workspace_id=workspace.id,
            subject_id=design_id,
        )
        design = await _design(writes, workspace, design_id)
        return ok(await _view(writes, workspace, design, principal.user.id, membership))


async def _tell_submitter(
    db: AsyncSession, project_id: UUID, workspace: Workspace, design: Design, by: UUID, note: str
) -> None:
    """Tell who submitted ``design`` (as read before the decision) what was decided."""
    submitter = design.latest.get("by")
    if submitter is None:
        return
    await notify_project_members(
        db,
        project_id,
        "design_decided",
        actor_user_id=by,
        only_user_id=UUID(submitter),
        exclude_user_id=by,
        note=note,
        workspace_id=workspace.id,
        subject_id=design.object_id,
    )


@router.get("/reviews", response_model=ApiResponse[list[dict[str, Any]]])
async def list_reviews(
    project_id: UUID,
    workspace_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[dict[str, Any]]]:
    """The designs submitted for approval, across Runs: where each stands, and whether the
    caller is one who can approve it now (``can_approve``)."""
    workspace, membership = await _workspace(db, principal, project_id, workspace_id)
    found = await service.reviews_of(db, workspace.id)
    manager = membership is not None and membership.role_code == ProjectRole.MANAGER
    alone = manager and not await other_managers(db, project_id, principal.user.id)
    await db.commit()
    me = str(principal.user.id)
    return ok(
        [
            {
                **item,
                "can_approve": manager
                and item["open"]
                and item["status"] == "proposed"
                and (alone or me not in (item["created_by"], item["submitted_by"])),
            }
            for item in found
        ]
    )


@router.post("/designs/{design_id}/approve", response_model=ApiResponse[dict[str, Any]])
async def approve_design(
    project_id: UUID,
    workspace_id: UUID,
    design_id: str,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """The Project Manager approves the submitted version; it is locked at once as a new
    ``committed`` version with the hash of its Protocol. A confirmation on sealed
    rows another locked design holds is refused."""
    workspace, membership = await _workspace(db, principal, project_id, workspace_id, manage=True)
    await db.commit()
    async with study_writes(request.app.state, workspace.id) as writes:
        design = await _design(writes, workspace, design_id)
        if design.status != "proposed":
            raise APIError(
                409,
                "NOT_SUBMITTED",
                f"This design is {design.status}, not submitted",
                reason="SUBMISSION_NOT_READY",
            )
        await _ensure_current_handoff(writes, workspace, design)
        version = design.latest["version"]
        # the designer does not approve their own plan when another Project Manager can (four
        # eyes); in a project with no other, the lock says it was approved by its designer
        me = str(principal.user.id)
        own = me in (design.created_by, design.latest.get("by"))
        self_approved = False
        if own:
            if await other_managers(db, project_id, principal.user.id):
                raise APIError(
                    403,
                    "SELF_APPROVAL",
                    "You designed or submitted this plan: another Project Manager approves it.",
                    reason="LOCK_REFUSED",
                )
            self_approved = True
        row = await objects.creation(writes, project_id, design_id, version)
        assert row is not None
        protocol = Protocol.model_validate(row.payload["data"]["protocol"])
        if (
            protocol.level == "confirmation"
            and protocol.data.sealed is not None
            and design.data.sealed is not None
            and design.data.sealed.spent
            and not protocol.data.sealed.spent
        ):
            raise APIError(409, "SEALED_OPENED", "The sealed rows were opened. Revise the design.")
        if (await effective_section(writes, project_id, "review"))["before_lock"] and not (
            protocol.critique and protocol.critique.independent
        ):
            raise APIError(
                409,
                "REVIEW_REQUIRED",
                "This project locks a plan only after an independent review: run the critique "
                "on a reviewer model other than the assistant's, then submit again.",
                reason="review.before_lock",
            )
        held = await service.sealed_held_by_other(writes, project_id, design)
        if held is not None and protocol.level == "confirmation" and protocol.validation.sealed:
            raise APIError(
                409,
                "SEALED_HELD",
                "Another locked design already holds these sealed rows for its confirmation: "
                "return this one, or lock it as an exploration",
                reason="SEALED_ROWS_HELD",
            )
        await objects.transition(
            writes,
            project_id,
            design_id,
            version,
            "approved",
            actor_kind="user",
            actor_user_id=principal.user.id,
        )
        await objects.create_object(
            writes,
            workspace,
            object_kind=KIND,
            object_id=design_id,
            data={
                "protocol": protocol.model_dump(mode="json"),
                "lock_hash": lock_hash(protocol),
                "approved_version": version,
                **({"self_approved": True} if self_approved else {}),
            },
            status="committed",
            actor_kind="user",
            actor_user_id=principal.user.id,
            based_on=[objects.ref(KIND, design_id, version)],
            labels=list(row.labels or []),
            summary=f"Locked: {design.title} (version {version}, approved).",
        )
        await runs.refresh_status(writes, workspace)
        await _tell_submitter(writes, project_id, workspace, design, principal.user.id, "approved")
        design = await _design(writes, workspace, design_id)
        return ok(await _view(writes, workspace, design, principal.user.id, membership))


@router.post("/designs/{design_id}/return", response_model=ApiResponse[dict[str, Any]])
async def return_design(
    project_id: UUID,
    workspace_id: UUID,
    design_id: str,
    body: ReturnBody,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """The Project Manager returns the submitted version with a reason; the designer
    goes on from the draft and submits again."""
    workspace, membership = await _workspace(db, principal, project_id, workspace_id, manage=True)
    await db.commit()
    async with study_writes(request.app.state, workspace.id) as writes:
        design = await _design(writes, workspace, design_id)
        if design.status != "proposed":
            raise APIError(
                409,
                "NOT_SUBMITTED",
                f"This design is {design.status}, not submitted",
                reason="NOT_SUBMITTED",
            )
        await objects.transition(
            writes,
            project_id,
            design_id,
            design.latest["version"],
            "rejected",
            actor_kind="user",
            actor_user_id=principal.user.id,
            payload={"reason": body.reason},
        )
        await runs.refresh_status(writes, workspace)
        await _tell_submitter(
            writes, project_id, workspace, design, principal.user.id, f"returned: {body.reason}"
        )
        design = await _design(writes, workspace, design_id)
        return ok(await _view(writes, workspace, design, principal.user.id, membership))


@router.get("/designs/{a}/compare/{b}", response_model=ApiResponse[dict[str, Any]])
async def compare_designs(
    project_id: UUID,
    workspace_id: UUID,
    a: str,
    b: str,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """The fields two designs differ in, the researcher's decisions first."""
    workspace, _ = await _workspace(db, principal, project_id, workspace_id)
    protocols = []
    for design_id in (a, b):
        design = await _design(db, workspace, design_id)
        try:
            made = service.filled(design)
        except DesignError as error:
            raise _refused(error) from error
        if made is None:
            raise APIError(409, "NO_DECISIONS", f"Design {design.title} has no decision yet")
        protocols.append(made.protocol)
    await db.commit()
    return ok({"a": a, "b": b, "differences": differences(protocols[0], protocols[1])})


@router.post("/assignments", status_code=201, response_model=ApiResponse[dict[str, Any]])
async def assign_question(
    project_id: UUID,
    workspace_id: UUID,
    body: AssignBody,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """The Project Manager assigns a question to a member to design (a new
    assignment replaces the last one). The member is told of it."""
    workspace, _ = await _workspace(db, principal, project_id, workspace_id, manage=True)
    await db.commit()
    async with study_writes(request.app.state, workspace.id) as writes:
        row = await append_record(
            writes,
            workspace.id,
            kind=assigned.ASSIGNED,
            payload={
                "summary": "A question was given to design.",
                "question_key": body.question_key,
                "assignee_user_id": str(body.assignee_user_id),
                "due": None if body.due is None else body.due.isoformat(),
                "by": str(principal.user.id),
            },
            actor_kind="user",
            actor_user_id=principal.user.id,
        )
        work = (await assigned.designs_by_question(writes, [workspace.id])).get(
            (workspace.id, body.question_key), assigned.Work()
        )
        await notify_project_members(
            writes,
            project_id,
            "design_assigned",
            actor_user_id=principal.user.id,
            only_user_id=body.assignee_user_id,
            exclude_user_id=principal.user.id,
            note=work.question,
            workspace_id=workspace.id,
            subject_id=work.design_id,
        )
        return ok({**row.payload, "seq": row.seq})


@router.get("/assignments", response_model=ApiResponse[list[dict[str, Any]]])
async def list_assignments(
    project_id: UUID,
    workspace_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[dict[str, Any]]]:
    workspace, _ = await _workspace(db, principal, project_id, workspace_id)
    found = await service.assignments_of(db, workspace.id)
    works = await assigned.designs_by_question(db, [workspace.id])
    await db.commit()
    return ok(
        [
            {
                **item,
                **works.get((workspace.id, item["question_key"]), assigned.Work()).view(
                    item["seq"]
                ),
            }
            for item in found
        ]
    )


# --- the run function and the dry run -----------------------------------------------------


async def _filled_or_refused(writes, project_id: UUID, design: Design):
    data = await facts.with_current_exposure(writes, project_id, design.data)
    design = replace(design, data=data)
    held = await service.sealed_held_by_other(writes, project_id, design)
    try:
        made = service.filled(design, held_by=held)
    except DesignError as error:
        raise _refused(error) from error
    if made is None:
        raise APIError(
            409, "NO_DECISIONS", "Make the decisions of the design first", reason="DECISION_INVALID"
        )
    return made


@router.get("/designs/{design_id}/run-function", response_model=ApiResponse[dict[str, Any]])
async def read_run_function(
    project_id: UUID,
    workspace_id: UUID,
    design_id: str,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """The run function of the draft: the platform's, written from the Protocol, or the one the
    researcher's agent wrote; with what its text may not do."""
    workspace, _ = await _workspace(db, principal, project_id, workspace_id)
    design = await _design(db, workspace, design_id)
    made = await _filled_or_refused(db, project_id, design)
    text = service.run_source(design, made)
    await db.commit()
    return ok(
        {
            "source": text,
            "by": design.run_by if design.run_source else "platform",
            "sha256": dry_check.sha256(text),
            "returns": made.protocol.execution.run_returns if made.protocol.execution else None,
            "problems": [p.model_dump() for p in dry_check.static(text)],
        }
    )


@router.put("/designs/{design_id}/run-function", response_model=ApiResponse[dict[str, Any]])
async def put_run_function(
    project_id: UUID,
    workspace_id: UUID,
    design_id: str,
    body: RunFunctionPut,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """Replace the run function (or go back to the platform's with no source). A text that reads
    files or the process, scores by itself or has no ``build`` is refused."""
    if body.source is not None:
        found = dry_check.static(body.source)
        if found:
            return error_response(
                422,
                "RUN_FUNCTION_REFUSED",
                "The run function may only build the models: " + found[0].message,
                getattr(request.state, "request_id", None),
                details=[{"field": p.field, "message": p.message} for p in found],
                reason="RUN_FUNCTION_MISMATCH",
            )
    return ok(
        await _record_event(
            request,
            project_id,
            workspace_id,
            design_id,
            principal,
            db,
            kind="design.run_function",
            payload={
                "summary": "New code for the run."
                if body.source
                else "The run uses the platform's own code again.",
                "source": body.source or "",
                "by": "user" if body.source else "platform",
            },
            base_seq=body.base_seq,
        )
    )


@router.post(
    "/designs/{design_id}/dry-run", status_code=202, response_model=ApiResponse[dict[str, Any]]
)
async def start_dry_run(
    project_id: UUID,
    workspace_id: UUID,
    design_id: str,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
):
    """The dry run as a job: the run function on one split of the development rows with the outcome
    shuffled, in the sandbox; the result is written as ``design.dry_run``. Refused while the
    decisions block, while one runs, after a pass on the same plan, and past the budget of fixes."""
    workspace, membership = await _workspace(db, principal, project_id, workspace_id, write=True)
    await db.commit()
    async with study_writes(request.app.state, workspace.id) as writes:
        design = await _design(writes, workspace, design_id, for_update=True)
        await _ensure_editor(writes, workspace, design, membership, principal.user.id)
        _ensure_editable(design)
        made = await _filled_or_refused(writes, project_id, design)
        try:
            started = await run.begin(
                request.app.state,
                writes,
                workspace,
                design,
                made,
                Actor("user", principal.user.id, None),
            )
        except run.Blocked as blocked:
            first = blocked.problems[0]
            return error_response(
                409,
                "DESIGN_BLOCKED",
                "Fix the design before the dry run: " + first.message,
                getattr(request.state, "request_id", None),
                details=[{"field": p.code, "message": p.message} for p in blocked.problems],
                reason=first.code,
            )
        return ok(started)


@router.get("/designs/{design_id}/dry-runs", response_model=ApiResponse[list[dict[str, Any]]])
async def list_dry_runs(
    project_id: UUID,
    workspace_id: UUID,
    design_id: str,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[dict[str, Any]]]:
    """Every dry run of the design, the latest last; each names the plan it ran on."""
    workspace, _ = await _workspace(db, principal, project_id, workspace_id)
    design = await _design(db, workspace, design_id)
    await db.commit()
    return ok(design.dry_runs)


# --- the critique ----------------------------------------------------------------------------


@router.post("/designs/{design_id}/critique", response_model=ApiResponse[dict[str, Any]])
async def run_critique(
    project_id: UUID,
    workspace_id: UUID,
    design_id: str,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """The independent critique: a model of another family reads the Protocol alone (not the
    assistant's reasoning) and notes what it finds; once per version to submit. With
    no independent model it records "not reviewed independently"."""
    workspace, membership = await _workspace(db, principal, project_id, workspace_id, write=True)
    await db.commit()
    async with study_reads(request.app.state, workspace.id) as reads:
        design = await _design(reads, workspace, design_id)
        await _ensure_editor(reads, workspace, design, membership, principal.user.id)
        _ensure_editable(design)
        await ensure_turn_allowed(request.app.state, reads, project_id)
        made = await _filled_or_refused(reads, project_id, design)
    await critique_design(request.app.state, workspace, design, made, principal.user.id)
    async with study_reads(request.app.state, workspace.id) as reads:
        design = await _design(reads, workspace, design_id)
        return ok(await _view(reads, workspace, design, principal.user.id, membership))


async def critique_design(app_state, workspace, design, made, user_id):
    """Review the exact draft read by the caller and save it only if still current; the review
    saved, or why none was made (``independent`` false)."""
    design_id = design.object_id
    plan_hash = dry_check.content_hash(made.protocol)
    budget = int(standard_of(made.protocol).budgets["critique_runs"])
    if service.critique_attempts(design, plan_hash) >= budget:
        raise APIError(
            409,
            "CRITIQUE_BUDGET",
            "The critique already ran on this version: answer its items",
            reason="RETRY_LIMIT_REACHED",
        )
    told = service.told_before(design)
    found = await critic.run_critic(app_state, workspace, design_id, made.protocol, user_id, told)
    async with study_writes(app_state, workspace.id) as writes:
        await writes.get(Workspace, workspace.id, with_for_update=True)
        current = await _design(writes, workspace, design_id)
        _ensure_editable(current)
        latest = await _filled_or_refused(writes, workspace.project_id, current)
        if dry_check.content_hash(latest.protocol) != plan_hash:
            raise APIError(409, "REVIEW_STALE", "The plan changed while the critique was running.")
        if service.critique_attempts(current, plan_hash) >= budget:
            raise APIError(409, "CRITIQUE_BUDGET", "This version was already reviewed.")
        if current.critic is not None:
            review_id = uuid4().hex[:12]
            retained = service.kept_notes(current, plan_hash, found.get("gone", ()))
            found["told"] = told
            found["carried_from"] = {
                item["id"]: service.finding_basis(current, item["id"]) for item in retained
            }
            found["items"] = [
                *retained,
                *[
                    {**item, "id": f"critic:{review_id}:{index}"}
                    for index, item in enumerate(
                        service.fresh_notes(found["items"], retained), start=1
                    )
                ],
            ]
        await append_record(
            writes,
            workspace.id,
            kind=service.CRITIQUE,
            payload={"summary": "Independent review of the plan.", "plan_hash": plan_hash, **found},
            actor_kind="agent" if found["independent"] else "user",
            actor_user_id=user_id,
            actor_label=f"critic:{found['model']}" if found.get("model") else None,
            object_id=design_id,
            object_kind=KIND,
        )
    return found


@router.post("/designs/{design_id}/steps/{step}/review", response_model=ApiResponse[dict[str, Any]])
async def review_step(
    project_id: UUID,
    workspace_id: UUID,
    design_id: str,
    step: str,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """The step's agents (ed-flow.html): the methodologist proposes, the skeptic challenges, code
    checks each proposal; each proposal waits for the researcher. Changes no decision. They work
    in the background: ``design.review_started`` now, their calls as they make them, and
    ``design.step_review`` when they are done, on the Workspace's stream."""
    workspace, membership = await _workspace(db, principal, project_id, workspace_id, write=True)
    design = await _design(db, workspace, design_id)
    await _ensure_editor(db, workspace, design, membership, principal.user.id)
    _ensure_editable(design)
    await db.commit()
    await start_review(request.app.state, workspace, design, step, principal.user.id)
    async with study_reads(request.app.state, workspace.id) as reads:
        design = await _design(reads, workspace, design_id)
        return ok(await _view(reads, workspace, design, principal.user.id, membership))


def review_jobs(app_state) -> dict[str, Any]:
    found = getattr(app_state, "design_reviews", None)
    if found is None:
        found = app_state.design_reviews = {}
    return found


def review_again(app_state) -> set[str]:
    found = getattr(app_state, "design_reviews_again", None)
    if found is None:
        found = app_state.design_reviews_again = set()
    return found


async def _review_again(app_state, workspace, design_id: str, step: str, user_id: UUID) -> None:
    """The plan changed while the agents read it: they read the plan as it is now."""
    async with study_reads(app_state, workspace.id) as reads:
        design = await _design(reads, workspace, design_id)
    last = design.reviews.get(step)
    made = service.filled(design)
    if made is None:
        return
    if last is not None and last.get("plan_hash") == dry_check.content_hash(made.protocol):
        return
    try:
        await start_review(app_state, workspace, design, step, user_id)
    except APIError:
        pass


async def settle_reviews(app_state) -> None:
    """Wait for every review of the agents running in this process (tests)."""
    import asyncio

    while review_jobs(app_state):
        await asyncio.gather(*list(review_jobs(app_state).values()), return_exceptions=True)


async def start_review(app_state, workspace, design, step: str, user_id: UUID) -> None:
    """Start the step's agents in the background; refused while they work on this design."""
    import asyncio

    try:
        made = service.filled(design)
    except DesignError as error:
        raise _refused(error) from error
    if made is None:
        raise APIError(409, "NO_DECISIONS", "Save the decisions of the estimand step first")
    step_agents.check_step(step)
    jobs = review_jobs(app_state)
    # Seed before scheduling work alongside the request's read of the updated design.
    await skill_context.ensure_seeded(app_state)
    async with study_writes(app_state, workspace.id) as writes:
        if design.object_id in jobs:
            raise APIError(409, "REVIEW_RUNNING", "The agents are already reading this design")
        await ensure_turn_allowed(app_state, writes, workspace.project_id)
        started = await append_record(
            writes,
            workspace.id,
            kind="design.review_started",
            payload={
                "summary": "The assistants started to read this part of the plan.",
                "step": step,
            },
            actor_kind="platform",
            actor_user_id=user_id,
            actor_label="platform:step-review",
            object_id=design.object_id,
            object_kind=KIND,
        )
    with caused_by(started.id):  # the agents' turns were asked for by this record
        task = asyncio.create_task(
            _review(app_state, workspace, design, made.protocol, step, user_id)
        )
    jobs[design.object_id] = task

    def finished(_task) -> None:
        jobs.pop(design.object_id, None)
        if design.object_id in review_again(app_state):
            review_again(app_state).discard(design.object_id)
            key = f"{design.object_id}:again"
            again = asyncio.create_task(
                _review_again(app_state, workspace, design.object_id, step, user_id)
            )
            jobs[key] = again
            again.add_done_callback(lambda _: jobs.pop(key, None))

    task.add_done_callback(finished)


async def _review(app_state, workspace, design, protocol, step: str, user_id: UUID) -> None:
    design_id = design.object_id
    try:
        found = await step_agents.review_step(app_state, workspace, design, protocol, step, user_id)
    except Exception as error:  # noqa: BLE001 - recorded, the screen offers it again
        message = error.message if isinstance(error, APIError) else type(error).__name__
        async with study_writes(app_state, workspace.id) as writes:
            await append_record(
                writes,
                workspace.id,
                kind="design.review_failed",
                payload={
                    "summary": "The assistants stopped before they finished.",
                    "step": step,
                    "message": message,
                },
                actor_kind="platform",
                actor_user_id=user_id,
                actor_label="platform:step-review",
                object_id=design_id,
                object_kind=KIND,
            )
        return
    async with study_writes(app_state, workspace.id) as writes:
        actor = f"methodologist:{found['models']['methodologist']}"
        causes = found.pop("causes", [])
        for i, p in enumerate(found["proposals"]):
            # each proposal was made by one call of the methodologist: it is its cause
            with caused_by(causes[i] if i < len(causes) else None):
                await append_record(
                    writes,
                    workspace.id,
                    kind=toolkit.SUGGESTED,
                    payload={
                        "summary": f"Suggested, for you to decide: {field_label(p['field'])}.",
                        "field": p["field"],
                        "value": p["value"],
                        "why": p["why"],
                    },
                    actor_kind="agent",
                    actor_user_id=user_id,
                    actor_label=actor,
                    object_id=design_id,
                    object_kind=KIND,
                )
        with caused_by(found.pop("finished", None)):
            await append_record(
                writes,
                workspace.id,
                kind=service.STEP_REVIEW,
                payload={
                    "summary": "Read this part of the plan: "
                    f"{len(found['proposals'])} suggestion(s), "
                    f"{len(found['challenges'])} objection(s).",
                    **found,
                },
                actor_kind="platform",
                actor_user_id=user_id,
                actor_label="platform:step-review",
                object_id=design_id,
                object_kind=KIND,
            )


@router.put("/designs/{design_id}/critique/{item_id}", response_model=ApiResponse[dict[str, Any]])
async def answer_critique(
    project_id: UUID,
    workspace_id: UUID,
    design_id: str,
    item_id: str,
    body: AnswerPut,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
):
    """The researcher's answer to one critique item: fixed (for an item of the critic: say what
    changed), or accepted as a limit with a reason. A blocking item is never a limit."""
    workspace, _ = await _workspace(db, principal, project_id, workspace_id)
    design = await _design(db, workspace, design_id)
    made = await _filled_or_refused(db, project_id, design)
    await db.commit()
    items = {i.id: i for i in (made.protocol.critique.items if made.protocol.critique else [])}
    item = items.get(item_id)
    if item is None:
        raise APIError(404, "NOT_FOUND", "No such critique item on this version")
    found = review.answer_problems(item, body.resolution, body.reason)
    if not found and item.source == "critic" and body.resolution == "fixed":
        now = dry_check.content_hash(made.protocol)
        if service.finding_basis(design, item_id) == now:
            raise APIError(
                409,
                "NOTHING_CHANGED",
                "Nothing in the plan changed since the critique: change the part this item "
                "points at, then mark it fixed.",
                reason="SUBMISSION_NOT_READY",
            )
    if found:
        return error_response(
            422,
            "ANSWER_REFUSED",
            found[0].message,
            getattr(request.state, "request_id", None),
            details=[{"field": p.field, "message": p.message} for p in found],
            reason=found[0].code,
        )
    recorded = await _record_event(
        request,
        project_id,
        workspace_id,
        design_id,
        principal,
        db,
        kind="design.critique_answered",
        payload={
            "summary": "Answered a point of the review.",
            "item_id": item_id,
            "resolution": body.resolution,
            "reason": body.reason,
            # what the item said when it was answered: an answer to a change of the question
            # holds for those changes only
            "text_sha256": review.text_hash(item.text),
        },
        base_seq=body.base_seq,
    )
    if body.resolution == "limit" and not (body.reason or "").strip():
        # never refused: the limit says it, and the screen may ask for the reason
        recorded = {
            **recorded,
            "note": f"Recorded as {review.NO_REASON}: give the reason the committee will read, "
            "so the conclusion carries it.",
        }
    return ok(recorded)


@router.post("/designs/{design_id}/critique/verify", response_model=ApiResponse[dict[str, Any]])
async def verify_critique_fixes(
    project_id: UUID,
    workspace_id: UUID,
    design_id: str,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """The critic reads the plan as it is now and says, for each of its items the researcher
    marked fixed, whether the plan addresses it; the answer holds for this plan hash only."""
    workspace, membership = await _workspace(db, principal, project_id, workspace_id, write=True)
    await db.commit()
    async with study_reads(request.app.state, workspace.id) as reads:
        design = await _design(reads, workspace, design_id)
        await _ensure_editor(reads, workspace, design, membership, principal.user.id)
        _ensure_editable(design)
        await ensure_turn_allowed(request.app.state, reads, project_id)
    await check_fixes(request.app.state, workspace, design_id, principal.user.id)
    async with study_reads(request.app.state, workspace.id) as reads:
        design = await _design(reads, workspace, design_id)
        return ok(await _view(reads, workspace, design, principal.user.id, membership))


async def check_fixes(app_state, workspace: Workspace, design_id: str, user_id: UUID) -> dict:
    """Ask the critic whether the plan as it is now settles each of its items answered as fixed,
    and record what it says: an answer alone settles none, whoever gave it."""
    async with study_reads(app_state, workspace.id) as reads:
        design = await _design(reads, workspace, design_id)
        made = await _filled_or_refused(reads, workspace.project_id, design)
    # a verdict that found a fix resolved is shown again, so a re-check overturns it only when
    # the plan changed where it pointed (live run v5: the same fix flipped between two checks)
    earlier = (design.verified or {}).get("checks", {})
    items = [
        {
            "id": i.id,
            "text": i.text,
            "answer": design.answers[i.id]["resolution"],
            "reason": i.reason or "",
            "earlier": earlier.get(i.id) if (earlier.get(i.id) or {}).get("resolved") else None,
        }
        for i in (made.protocol.critique.items if made.protocol.critique else [])
        if i.source == "critic"
        and design.answers.get(i.id, {}).get("resolution") in ("fixed", "answered")
    ]
    if not items:
        raise APIError(409, "NOTHING_TO_CHECK", "Mark an item of the critic fixed first")
    plan_hash = dry_check.content_hash(made.protocol)
    found = await critic.verify_fixes(
        app_state, workspace, design_id, made.protocol, items, user_id
    )
    async with study_writes(app_state, workspace.id) as writes:
        await append_record(
            writes,
            workspace.id,
            kind=service.VERIFIED,
            payload={
                "summary": "The reviewer checked what was repaired.",
                "plan_hash": plan_hash,
                **found,
            },
            actor_kind="agent" if found["independent"] else "platform",
            actor_user_id=user_id,
            actor_label=f"critic:{found['model']}" if found.get("model") else None,
            object_id=design_id,
            object_kind=KIND,
        )
    return found


# --- exports ----------------------------------------------------------------


@router.get("/designs/{design_id}/export/{fmt}")
async def export_design(
    project_id: UUID,
    workspace_id: UUID,
    design_id: str,
    fmt: Literal["tex", "pdf", "ipynb", "json"],
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
):
    """The analysis plan (LaTeX, or PDF compiled by tectonic), the notebook, or the machine-
    readable Protocol with its hash and the manifest of runs. The locked version when there is
    one; else the draft, marked as not locked."""
    workspace, _ = await _workspace(db, principal, project_id, workspace_id)
    design = await _design(db, workspace, design_id)
    made = await _filled_or_refused(db, project_id, design)
    found = await exports.build(db, project_id, design, made, fmt)
    await db.commit()
    return Response(
        content=found.body,
        media_type=found.media_type,
        headers={"Content-Disposition": f'attachment; filename="{found.filename}"'},
    )


@router.get("/designs/{design_id}/handoff", response_model=ApiResponse[dict[str, Any]])
async def read_handoff(
    project_id: UUID,
    workspace_id: UUID,
    design_id: str,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """What a locked design hands on, in the shared contract: the experiment index and the
    ``protocol`` and ``design`` sections of the result package. Only a locked design has one."""
    workspace, _ = await _workspace(db, principal, project_id, workspace_id)
    design = await _design(db, workspace, design_id)
    locked = await service.locked_protocol(db, workspace.project_id, design)
    await db.commit()
    committed = design.committed
    if locked is None or committed is None:
        raise APIError(
            409, "NOT_LOCKED", "Only a locked design hands on a plan", reason="LOCK_REFUSED"
        )
    index, built = handoff.sections(
        locked,
        design.object_id,
        {
            "hash": committed["hash"],
            "locked_by": committed["by"],
            "locked_at": committed["created_at"],
            "self_approved": bool(committed.get("self_approved")),
        },
    )
    return ok(
        {
            "experiment_index": index,
            "sections": [x.model_dump(mode="json") for x in built],
        }
    )


# --- the hypotheses of one input document, read together ----------------------------------------

_FAMILY_FIXED = ("proposed", "approved", "committed")


class FamilyPut(BaseModel):
    combine: Literal["holm", "all", "separate"]
    reason: str | None = Field(default=None, max_length=1200)


async def _family_members(db: AsyncSession, workspace: Workspace, key: str) -> list[Design]:
    members = service.family_of(await service.designs_of(db, workspace.id), key)
    if not members:
        raise APIError(404, "NOT_FOUND", "No design of this family was found")
    return members


def _member_row(design: Design) -> dict[str, Any]:
    """What the family's table shows of one hypothesis: its plan as it stands."""
    try:
        made = service.filled(design)
    except DesignError:
        made = None
    p = None if made is None else made.protocol
    fits = [r.when for r in (p.readings if p else []) if r.hypothesis == "fits"]
    against = [r.when for r in (p.readings if p else []) if r.hypothesis == "against"]
    return {
        "design_id": design.object_id,
        "title": design.title,
        "status": design.status,
        "level": None if p is None else p.level,
        "metric": None if p is None else p.analysis.primary_metric,
        "rule": None if p is None else p.analysis.rule.said(),
        "sesoi": None if p is None else p.analysis.rule.sesoi,
        "alpha": None if p is None or p.family is None else p.family.alpha,
        "power": None if p is None or p.diagnosis is None else p.diagnosis.power_at_sesoi,
        "fits_when": fits,
        "against_when": against,
        "prediction": (design.question.hypothesis or {}).get("prediction"),
    }


@router.get("/families/{key}", response_model=ApiResponse[dict[str, Any]])
async def read_family(
    project_id: UUID,
    workspace_id: UUID,
    key: str,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """The hypotheses one input document handed on, each with its design as it stands, and how
    they are read together: the table of the study's conclusions, fixed before any result."""
    workspace, _ = await _workspace(db, principal, project_id, workspace_id)
    members = await _family_members(db, workspace, key)
    await db.commit()
    fam = members[0].question.family
    by = {(d.question.hypothesis or {}).get("id"): d for d in members}
    choice = members[0].family_choice or {}
    rules_of = load().data.get("family", {})
    combine = choice.get("combine") or rules_of.get("default", "holm")
    return ok(
        {
            "key": key,
            "combine": combine,
            "combine_set_by": "researcher" if choice.get("combine") else "standard",
            "reason": choice.get("reason"),
            "options": [
                {"value": k, "text": v} for k, v in (rules_of.get("combine") or {}).items()
            ],
            "can_change": not any(d.status in _FAMILY_FIXED for d in members),
            "hypotheses": [
                {
                    "hypothesis": m.id,
                    "statement": m.statement,
                    "primary": m.primary,
                    "claim": m.claim,
                    **(_member_row(by[m.id]) if m.id in by else {"design_id": None}),
                }
                for m in fam.members  # type: ignore[union-attr]
            ],
        }
    )


@router.put("/families/{key}", response_model=ApiResponse[dict[str, Any]])
async def put_family(
    project_id: UUID,
    workspace_id: UUID,
    key: str,
    body: FamilyPut,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """How the family's hypotheses are read together, set by the researcher: refused once one of
    them was submitted, approved or locked (its plan was read with the rule it had)."""
    workspace, membership = await _workspace(db, principal, project_id, workspace_id, write=True)
    await db.commit()
    async with study_writes(request.app.state, workspace.id) as writes:
        await writes.get(Workspace, workspace.id, with_for_update=True)
        members = await _family_members(writes, workspace, key)
        for d in members:
            await _ensure_editor(writes, workspace, d, membership, principal.user.id)
        fixed = [d.title for d in members if d.status in _FAMILY_FIXED]
        if fixed:
            raise APIError(
                409,
                "FAMILY_FIXED",
                "A hypothesis of this family was already submitted or locked: "
                + ", ".join(fixed)
                + ". Return it to draft before changing how the family is read.",
                reason="FAMILY_READING_FIXED",
            )
        if body.combine == "separate" and not (body.reason or "").strip():
            raise APIError(
                422,
                "REASON_REQUIRED",
                "Say why the hypotheses are separate questions with no correction across them.",
                reason="FAMILY_READING_FIXED",
            )
        await append_record(
            writes,
            workspace.id,
            kind=service.FAMILY,
            payload={
                "summary": "Settled how the hypotheses are read together.",
                "combine": body.combine,
                "reason": (body.reason or "").strip() or None,
            },
            actor_kind="user",
            actor_user_id=principal.user.id,
            object_id=key,
            object_kind=service.FAMILY_KIND,
        )
    async with study_writes(request.app.state, workspace.id) as writes:
        for d in await _family_members(writes, workspace, key):
            await build.record(writes, workspace, d, principal.user.id, "family")
    return ok({"key": key, "combine": body.combine})


@router.get("/families/{key}/handoff", response_model=ApiResponse[dict[str, Any]])
async def read_family_handoff(
    project_id: UUID,
    workspace_id: UUID,
    key: str,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """What the family hands on once every one of its designs is locked: one experiment index
    with an experiment per hypothesis, and the hypotheses in one ``protocol`` section."""
    workspace, _ = await _workspace(db, principal, project_id, workspace_id)
    members = await _family_members(db, workspace, key)
    locked = []
    waiting = []
    for d in members:
        p = await service.locked_protocol(db, workspace.project_id, d)
        committed = d.committed
        if p is None or committed is None:
            waiting.append(d.title)
            continue
        locked.append(
            (
                p,
                d.object_id,
                {
                    "hash": committed["hash"],
                    "locked_by": committed["by"],
                    "locked_at": committed["created_at"],
                    "self_approved": bool(committed.get("self_approved")),
                },
            )
        )
    await db.commit()
    if waiting:
        raise APIError(
            409,
            "NOT_LOCKED",
            "The plans are handed off together, once each is locked. Not locked yet: "
            + ", ".join(waiting),
            reason="LOCK_REFUSED",
        )
    index, built = handoff.family_sections(locked)
    return ok({"experiment_index": index, "sections": [x.model_dump(mode="json") for x in built]})


@router.get("/designs/{design_id}/document", response_model=ApiResponse[dict[str, Any]])
async def plan_document(
    project_id: UUID,
    workspace_id: UUID,
    design_id: str,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """The analysis plan as sections the page prints: the same content the PDF is compiled from.
    The locked version when there is one; else the draft, marked as not locked."""
    workspace, _ = await _workspace(db, principal, project_id, workspace_id)
    design = await _design(db, workspace, design_id)
    made = await _filled_or_refused(db, project_id, design)
    body = await exports.document(db, project_id, design, made)
    await db.commit()
    return ok(body)


@router.get("/designs/{design_id}/why", response_model=ApiResponse[dict[str, Any]])
async def explain_field(
    project_id: UUID,
    workspace_id: UUID,
    design_id: str,
    field: str,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """ "Ask why" without a model: the choice for ``field``, who set it and why, what
    was not allowed and why, and what its step teaches. The assistant answers from the same."""
    from logos_design.explain import why

    workspace, _ = await _workspace(db, principal, project_id, workspace_id)
    design = await _design(db, workspace, design_id)
    try:
        made = service.filled(design)
    except DesignError as error:
        raise _refused(error) from error
    await db.commit()
    return ok(why(None if made is None else made.protocol, field[:80]))


@router.post(
    "/families/{family_key}/hand-on", status_code=201, response_model=ApiResponse[dict[str, Any]]
)
async def hand_on_family(
    project_id: UUID,
    workspace_id: UUID,
    family_key: str,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """Hand a family of locked designs on to Execution (``hand_on``): one object, every member's
    locked Protocol and run function, the one data version they read. ``family_key``: the
    family's key, or the id of a design made alone. The link to Execution then goes through the
    Project Manager like every link, from the Run that made it."""
    workspace, _ = await _workspace(db, principal, project_id, workspace_id, write=True)
    await db.commit()
    async with study_writes(request.app.state, workspace.id) as writes:
        held = await writes.get(Workspace, workspace.id, with_for_update=True)
        row = await hand_on.hand_on(
            writes, request.app.state, held, family_key, actor_user_id=principal.user.id
        )
        return ok(
            {
                "id": row.object_id,
                "version": row.version,
                "kind": row.object_kind,
                **hand_on.preview(row.payload["data"]),
            }
        )
