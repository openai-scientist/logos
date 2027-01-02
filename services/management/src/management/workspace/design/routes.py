"""The routes of a design Workspace: create a design on a question and a
data handoff, record the researcher's decisions, deviations and statement, read the Protocol the
standard fills with its problems, submit it, and let the Project Manager approve (and lock) or
return it; assignments of questions to members; comparison of two designs; the standard.

Every refusal names its rule in ``error.reason`` (``SEALED_ROWS_SPENT``); a refused submission lists
each blocking problem in ``error.details``. No route returns a row of data: the data facts are
names, counts and states."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, date, datetime
from typing import Any, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, Request, Response
from logos_data.review import answerable
from logos_design import (
    Decisions,
    DesignError,
    Deviation,
    differences,
    inputs,
    load,
    lock_hash,
    reviewed,
)
from logos_design import check as dry_check
from logos_design import critique as review
from logos_design.brief import brief, final_check
from logos_design.brief import label as field_label
from logos_design.ceiling import check_pinnable
from logos_design.critique import NEWER, OPEN_AGAIN, STAYS, WAITING
from logos_design.fill import Filled
from logos_design.model import Protocol
from logos_design.problems import Problem, blocking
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
from management.workspace import assigned, objects, runs
from management.workspace import review as reviews
from management.workspace.access import workspace_in
from management.workspace.configuration import in_use
from management.workspace.data.store import Actor
from management.workspace.design import (
    aggregates,
    build,
    critic,
    exports,
    facts,
    hand_on,
    initiative,
    intake,
    researcher,
    run,
    service,
    toolkit,
)
from management.workspace.design.follow import follow, move
from management.workspace.design.service import KIND, Design
from management.workspace.models import Workspace
from management.workspace.record import append_record, study_reads, study_writes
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
    #: The choices opened again by a newer question that the researcher takes as they now stand.
    confirmed: list[str] = Field(default_factory=list, max_length=40)


class DeviationsPut(BaseModel):
    deviations: list[dict[str, Any]]
    base_seq: int = Field(ge=0)


class StatementPut(BaseModel):
    statement: str = Field(min_length=1, max_length=8000)
    #: ``plan``: the sentence was written from the plan's own rule and signed as it was
    drafted_by: Literal["plan"] | None = None
    base_seq: int = Field(ge=0)


class ApproveBody(BaseModel):
    """``final_check``: the sentence of the same name of the plan, sent back as the person saw it
    beside the button. Without it the plan is locked and its final check asks them again.
    ``version``: the submitted version they read, so an approval never lands on another one."""

    version: int = Field(ge=1)
    final_check: str | None = None


class ReturnBody(BaseModel):
    reason: str = Field(min_length=1, max_length=4000)
    version: int = Field(ge=1)


class RunFunctionPut(BaseModel):
    """The run function's text, or none to go back to the platform's."""

    source: str | None = Field(default=None, max_length=200_000)
    base_seq: int = Field(ge=0)


class AnswerPut(BaseModel):
    resolution: Literal["fixed", "disagree", "limit", "answered"]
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


async def _to_change(
    db, workspace: Workspace, design_id: str, membership, principal, *, lock: bool = False
) -> Design:
    """The design, for a change this member may make to it now."""
    design = await _design(db, workspace, design_id, for_update=lock)
    await _ensure_editor(db, workspace, design, membership, principal.user.id)
    _ensure_editable(design)
    return design


async def _view_now(db, workspace: Workspace, design_id: str, principal, membership=None):
    design = await _design(db, workspace, design_id)
    return await _view(db, workspace, design)


async def _submitted(db, workspace: Workspace, design_id: str, version: int) -> Design:
    design = await _design(db, workspace, design_id)
    if design.status != "proposed":
        said = f"This design is {design.status}, not submitted"
        raise APIError(409, "NOT_SUBMITTED", said, reason="NOT_SUBMITTED")
    if version != design.latest["version"]:
        raise APIError(409, "STALE", "Another version was submitted since: read it, then decide")
    return design


def _blocked(message: str, problems, reason: str) -> APIError:
    return APIError(
        409, "DESIGN_BLOCKED", message, reason=reason,
        details=[{"field": p.code, "message": p.message} for p in problems],
    )  # fmt: skip


async def _ensure_editor(db, workspace: Workspace, design: Design, membership, user_id: UUID):
    if await service.may_edit(db, workspace, design, membership.role_code, user_id):
        return
    raise APIError(
        403,
        "DESIGN_NOT_YOURS",
        "Only the designer, the member the question is assigned to, or the Project Manager "
        "changes this design",
        reason="NOT_YOUR_DESIGN",
    )


def _hypothesis_label(design: Design) -> str | None:
    """ "H1": the hypothesis's own short id, or its place in the input document; None when typed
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


async def _plan(db: AsyncSession, project_id: UUID, design: Design) -> tuple[bool, Filled | None]:
    """Whether the design stands locked, and its plan: word for word the Protocol it was locked
    with or submitted with, or the draft filled now, with the limits it would be submitted with."""
    locked = await service.locked_protocol(db, project_id, design)
    if locked is not None:
        return True, Filled(protocol=locked, problems=[])
    try:
        made = service.filled(design)
    except DesignError as error:
        raise _refused(error) from error
    if made is None:
        return False, None
    if design.status == "proposed":
        row = await objects.creation(db, project_id, design.object_id, design.latest["version"])
        sent = Protocol.model_validate(row.payload["data"]["protocol"])
        noted = [p for p in made.problems if not p.blocking]
        sent = await _with_newer(db, design, sent)
        return False, Filled(protocol=sent, problems=noted + service.lock_stops(design, sent))
    return False, await _with_waiting(db, design, made)


async def _with_newer(db: AsyncSession, design: Design, sent: Protocol) -> Protocol:
    """A submitted plan with a limit when its question or its data moved on since: who approves it
    reads that."""
    limits = [x for x in sent.limits if not x.startswith(NEWER)]
    limits += filter(None, [await intake.newer_note(db, design.question)])
    if not any(x.startswith(STAYS) for x in limits) and await facts.data_stale(db, design):
        limits.append(
            f"{STAYS} Data published another one, or withdrew this one, after the plan was "
            "submitted: a plan reads the new version only once it is returned."
        )
    return sent.model_copy(update={"limits": limits})


async def _with_waiting(db: AsyncSession, design: Design, made: Filled) -> Filled:
    """What another Workspace did not answer, or published and the plan cannot take, is a limit."""
    asked = await researcher.pending_requests(db, UUID(design.workspace_id))
    newer = await intake.newer_note(db, design.question)
    opened = design.opened_again
    limits = [*made.protocol.limits,
              *filter(None, [newer and f"{newer} {design.kept.get('question', '')}".strip(),
                             design.kept.get("data")]),
              *([f"{OPEN_AGAIN} {', '.join(map(field_label, opened))}."] if opened else []),
              *(f"{WAITING} {what}" for what in asked.values())]  # fmt: skip
    return replace(made, protocol=made.protocol.model_copy(update={"limits": limits}))


async def _view(db: AsyncSession, workspace: Workspace, design: Design) -> dict[str, Any]:
    locked, made = await _plan(db, workspace.project_id, design)
    protocol = None if made is None else made.protocol
    problems = [] if made is None else made.problems
    blockers = [] if made is None or locked else blocking(made.problems)
    current = await objects.lookup(db, workspace.project_id, design.question.object_id)
    stale_question = (
        not design.question.external
        and current is not None
        and current.get("version", design.question.version) > design.question.version
    )
    newer = "" if design.handoff is None else await intake.newer_note(db, design.question)
    limits = list(protocol.limits) if protocol else []
    limits += [newer] if newer and not any(x.startswith(NEWER) for x in limits) else []
    spent = facts.sealed_spent(design.data)
    if design.data.sealed is not None and spent is None:
        limits.append(facts.SPENT_UNKNOWN)
    if locked and design.committed.get("self_approved"):
        limits.append(objects.OWN_APPROVAL)
    running = run.running(design)
    stale_data = await facts.data_stale(db, design)
    stale = any(p.code == "REVIEW_STALE" for p in problems)
    return {
        "id": design.object_id,
        "title": design.title,
        "status": design.status,
        "locked": locked,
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
        "protocol": None if protocol is None else protocol.model_dump(mode="json"),
        "final_check": None if protocol is None else final_check(protocol),
        # the plan on one page, for the person who locks it
        "brief": None
        if protocol is None
        else brief(
            protocol,
            alone=design.unasked,
            accepted=design.accepted,
            whys=design.whys,
            size_from=service.size_from(design),
            locked=design.status not in service.EDITABLE,
        ),
        "problems": [p.model_dump() for p in problems],
        "submit_blockers": [p.model_dump() for p in blockers],
        "limits": list(dict.fromkeys(limits)),
        "stale": {
            "question": stale_question or bool(newer),
            "data": stale_data,
            "movable": stale_data and await facts.data_movable(db, design),
        },
        # the choices newer data or a newer question opened, until somebody makes them again
        "opened_again": [
            {"field": f, "label": field_label(f), **x} for f, x in design.opened_again.items()
        ],
        "sealed_held_by": design.sealed_held_by,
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
            "runs": 0 if stale else design.critic_runs,
            "stale": stale,
            #: what changed since beside the main number: the review holds, and these are listed
            "changed_after": []
            if protocol is None or stale
            else service.changed_after(design, reviewed.reading(protocol)),
            "skills": (design.critic or {}).get("skills", {}),
            "budget": int(load().budgets["critique_runs"]),
        },
        "suggestions": await toolkit.suggestions_of(db, workspace.id, design),
        "family": await _family_light(db, workspace, design),
        "content_hash": None if protocol is None else dry_check.content_hash(protocol),
        "steps": steps(design.status, protocol, problems, running),
    }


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
        return ok(await _view_now(writes, workspace, made.object_id, principal))


@router.get("/sessions/waiting", response_model=ApiResponse[list[dict[str, Any]]])
async def waiting_sessions(
    project_id: UUID,
    workspace_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[dict[str, Any]]]:
    """Find the sessions behind approvals the screen can show after a reload."""
    from sqlalchemy import select

    from management.workspace.models import AgentSession
    from management.workspace.session_scope import current_sessions

    workspace, _ = await _workspace(db, principal, project_id, workspace_id)
    query = select(AgentSession).where(
        AgentSession.workspace_id == workspace.id,
        AgentSession.status == "waiting_approval",
        AgentSession.design_id.is_(None),
    )
    rows = await db.scalars(await current_sessions(db, workspace.id, query))
    found = [{"id": str(r.id), "turn_id": r.turn_id} for r in rows]
    await db.commit()
    return ok(found)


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


def _input_of(document: Any) -> inputs.DesignInput:
    try:
        return inputs.DesignInput.model_validate(document)
    except ValidationError as error:
        first = error.errors()[0]
        where = ".".join(str(x) for x in first["loc"])
        raise APIError(
            422, "INPUT_INVALID", f"{where}: {first['msg']}", reason="INPUT_INVALID"
        ) from error


async def _count(app_state, workspace: Workspace, design_id: str, principal: Principal) -> None:
    async with study_writes(app_state, workspace.id) as writes:
        design = await _design(writes, workspace, design_id)
        mine = Actor("user", principal.user.id, None)
        await aggregates.ensure(app_state, writes, workspace, design, mine)


async def _create_standard_design(
    request, db, workspace, principal, title, hypothesis_id, document, *, approved=None
):
    doc = _input_of(document)
    hypothesis = doc.hypothesis(hypothesis_id)
    if hypothesis is None:
        raise APIError(
            422, "INPUT_INVALID", f"No hypothesis {hypothesis_id!r} in the input",
            reason="INPUT_INVALID",
        )  # fmt: skip
    missing = inputs.required_gaps(doc, hypothesis_id)
    if missing:
        return _incomplete(request, missing)
    data = await _input_data(request.app.state, db, workspace.project_id, principal.user.id, doc)
    if approved is not None:
        data = intake.with_conditions(data, approved)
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
        return ok(await _view_now(writes, workspace, object_id, principal))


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
        raise APIError(
            409,
            "INPUT_INCOMPLETE",
            "No hypothesis of the input can be designed: "
            + "; ".join(f"{r['hypothesis']}: {r['message']}" for r in refused),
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
    async with study_writes(app_state, workspace.id) as writes:
        if agent and approved is not None:
            await writes.get(Workspace, workspace.id, with_for_update=True)
            for existing in await service.designs_of(writes, workspace.id):
                asked = existing.question
                same = existing.handoff == approved.provenance or (
                    not existing.kept  # handed on again as it was: the plan takes its data
                    and (existing.handoff or {}).get("document_sha256")
                    == approved.provenance["document_sha256"]
                )
                if same and (asked.hypothesis or {}).get("id") == hid:
                    return existing.object_id
                # it moves to this question by itself, unless it said why it cannot
                moves = not existing.kept.get("question") and await intake.followed(
                    writes, workspace, asked
                )
                if moves and (moves[0].target or {}).get("id") == hid:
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
            refs = approved.refs
            question = intake.question_of(approved, doc, hid)
            await intake.ensure_stands(writes, question, approved.provenance)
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
        decisions, proposals, level_asked = intake.first_choices(
            question, data, doc, hid, agent=agent
        )
        await service.change(
            writes,
            workspace,
            await _design(writes, workspace, made.object_id),
            "design.decided",
            {
                "summary": "The first choices were taken from the input document.",
                "decisions": decisions.model_dump(mode="json"),
                "accepted": [],
                "prefilled": True,
                "level_asked": level_asked,
            },
            Actor("platform" if agent else "user", user_id),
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
    if not agent:  # a plan a person made from an input: the assistant takes it up
        initiative.said(app_state, workspace.id, user_id)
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
    designs = await service.designs_of(db, workspace.id)
    gone = service.replaced(designs)
    for design in designs:
        try:
            _, made = await _plan(db, project_id, design)
        except APIError:
            made = None
        out.append(
            {
                "id": design.object_id,
                "title": design.title,
                "status": design.status,
                # an open draft a later package of its question took the place of: not the plan
                "replaced_by": gone.get(design.object_id),
                "closed": design.closed,
                "version": design.latest["version"],
                "created_by": design.created_by,
                "question": {"key": service.key_of(design.question), "text": design.question.text},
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
    view = await _view(db, workspace, design)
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
        design = await _to_change(writes, workspace, design_id, membership, principal, lock=True)
        _ensure_fresh(design, base_seq)
        mine = Actor("user", principal.user.id)
        await service.change(writes, workspace, design, kind, payload, mine)
        if kind not in ("design.decided", "design.deviation"):
            return await _view_now(writes, workspace, design_id, principal, membership)
    # the counts the power step reads, on the data host, after the decisions are kept; then the plan
    # is built again part by part, for the screen to show
    await _count(request.app.state, workspace, design_id, principal)
    async with study_writes(request.app.state, workspace.id) as writes:
        design = await _design(writes, workspace, design_id)
        await build.record(writes, workspace, design, principal.user.id, kind)
        return await _view_now(writes, workspace, design_id, principal, membership)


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
                **({"confirmed": body.confirmed} if body.confirmed else {}),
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
    initiative.said(request.app.state, workspace_id, principal.user.id)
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
    await _ensure_editor(db, workspace, design, membership, principal.user.id)
    _ensure_editable(design)
    await db.commit()
    await move(
        request.app.state, workspace.id, [design_id], Actor("user", principal.user.id), "data"
    )
    async with study_writes(request.app.state, workspace.id) as writes:
        return ok(await _view_now(writes, workspace, design_id, principal, membership))


async def _configured(db: AsyncSession, workspace: Workspace) -> dict[str, Any]:
    """What the configuration gives a design when it is made: its level, when one is set. The
    design keeps it, so a later change of the configuration reaches only new designs."""
    level = (await in_use(db, workspace))["design.alpha"]
    return {} if level is None else {"alpha": level}


async def _ensure_current_handoff(db: AsyncSession, workspace: Workspace, design: Design) -> None:
    await facts.lock_publication(db, workspace.project_id, design.data)
    if design.handoff is not None:
        await intake.ensure_stands(db, design.question, design.handoff)
    await service.with_exposure(db, workspace.id, [design])  # as it stands under the lock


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
        design = await _to_change(writes, workspace, design_id, membership, principal, lock=True)
        await _ensure_current_handoff(writes, workspace, design)
        made = _filled_or_refused(design)
        if stops := blocking(made.problems):
            codes = ", ".join(dict.fromkeys(p.code for p in stops))
            raise _blocked(
                f"This design cannot be submitted yet: {codes}", stops, "SUBMISSION_NOT_READY"
            )
        after_lock = design.committed is not None
        protocol = (await _with_waiting(writes, design, made)).protocol
        await objects.create_object(
            writes,
            workspace,
            object_kind=KIND,
            object_id=design_id,
            data={
                "protocol": protocol.model_dump(mode="json"),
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
        return ok(await _view_now(writes, workspace, design_id, principal, membership))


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
    body: ApproveBody,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """The Project Manager approves the submitted version; it is locked at once as a new
    ``committed`` version with the hash of its Protocol. What stops it (``lock_stops``) is shown
    with the plan before it is submitted. A manager may approve their own plan: the lock says so."""
    workspace, membership = await _workspace(db, principal, project_id, workspace_id, manage=True)
    await db.commit()
    async with study_writes(request.app.state, workspace.id) as writes:
        design = await _submitted(writes, workspace, design_id, body.version)
        await _ensure_current_handoff(writes, workspace, design)
        version = design.latest["version"]
        # the designer does not approve their own plan when another Project Manager can (four
        # eyes); in a project with no other, the lock says it was approved by its designer
        me = str(principal.user.id)
        own = me in (design.created_by, design.latest.get("by"))
        if own and await other_managers(db, project_id, principal.user.id):
            raise APIError(
                403,
                "SELF_APPROVAL",
                "You designed or submitted this plan: another Project Manager approves it.",
                reason="LOCK_REFUSED",
            )
        row = await objects.creation(writes, project_id, design_id, version)
        assert row is not None
        protocol = Protocol.model_validate(row.payload["data"]["protocol"])
        protocol = await _with_newer(writes, design, protocol)
        if stops := service.lock_stops(design, protocol):  # of the plan as it was submitted
            raise APIError(409, stops[0].code, stops[0].message, reason=stops[0].field)
        protocol = service.as_it_locks(design, protocol)
        shown = body.final_check
        who = principal.user
        agreed = {"said": shown, "by": str(who.id), "name": who.display_name,
                  "at": datetime.now(UTC).isoformat()}  # fmt: skip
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
                # what they saw is what this plan says: Execution runs it without asking again
                **({"final_check": agreed} if shown and shown == final_check(protocol) else {}),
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
    await follow(request.app.state, workspace.id, principal.user.id)
    async with study_writes(request.app.state, workspace.id) as writes:
        return ok(await _view_now(writes, workspace, design_id, principal, membership))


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
    """The Project Manager returns the submitted version with a reason, or who works on the plan
    takes it back; the designer goes on from the draft and submits again."""
    workspace, membership = await _workspace(db, principal, project_id, workspace_id, write=True)
    await db.commit()
    async with study_writes(request.app.state, workspace.id) as writes:
        design = await _design(writes, workspace, design_id)
        await _ensure_editor(writes, workspace, design, membership, principal.user.id)
        design = await _submitted(writes, workspace, design_id, body.version)
        back = membership.role_code != ProjectRole.MANAGER
        await objects.transition(
            writes,
            project_id,
            design_id,
            design.latest["version"],
            "rejected",
            actor_kind="user",
            actor_user_id=principal.user.id,
            payload={
                "reason": body.reason,
                **({"summary": f"Taken back: {design.title}.", "taken_back": True} if back else {}),
            },
        )
        await runs.refresh_status(writes, workspace)
        if not back:
            await _tell_submitter(
                writes, project_id, workspace, design, principal.user.id, f"returned: {body.reason}"
            )
    await follow(request.app.state, workspace.id, principal.user.id)
    async with study_writes(request.app.state, workspace.id) as writes:
        return ok(await _view_now(writes, workspace, design_id, principal, membership))


@router.post("/designs/{design_id}/withdraw", response_model=ApiResponse[dict[str, Any]])
async def withdraw_lock(
    project_id: UUID,
    workspace_id: UUID,
    design_id: str,
    body: ReturnBody,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """The Project Manager withdraws the lock of a design never handed on to Execution, with a
    reason: its locked version is superseded and holds the sealed rows no longer (BR-ED-13), as
    nothing ran on them. A design handed on keeps its lock (409 ``HANDED_ON``). I16: a design
    locked alone at confirmation kept the family of its own hypotheses off the seal, and could
    be neither returned nor locked again."""
    workspace, membership = await _workspace(db, principal, project_id, workspace_id, manage=True)
    await db.commit()
    async with study_writes(request.app.state, workspace.id) as writes:
        design = await _design(writes, workspace, design_id)
        committed = design.committed
        if committed is None or design.status != "committed":
            raise APIError(409, "NOT_LOCKED", f"This design is {design.status}, not locked")
        if await service.handed_on(writes, project_id, design_id):
            raise APIError(
                409, "HANDED_ON", "This design was handed on to Execution: its lock stays"
            )
        await objects.transition(
            writes,
            project_id,
            design_id,
            committed["version"],
            "superseded",
            actor_kind="user",
            actor_user_id=principal.user.id,
            payload={"reason": body.reason, "withdrawn": True},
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
        _, made = await _plan(db, project_id, design)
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


def _filled_or_refused(design: Design) -> Filled:
    try:
        made = service.filled(design)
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
    made = _filled_or_refused(design)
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
            raise APIError(
                422,
                "RUN_FUNCTION_REFUSED",
                "The run function may only build the models: " + found[0].message,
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
    shuffled, in the sandbox; the result is written as ``design.dry_run``. One already running on
    this plan is joined. Refused while the decisions make a run impossible."""
    workspace, membership = await _workspace(db, principal, project_id, workspace_id, write=True)
    await db.commit()
    async with study_writes(request.app.state, workspace.id) as writes:
        design = await _to_change(writes, workspace, design_id, membership, principal, lock=True)
        made = _filled_or_refused(design)
        try:
            mine = Actor("user", principal.user.id, None)
            return ok(await run.begin(request.app.state, writes, workspace, design, made, mine))
        except run.Blocked as blocked:
            first = blocked.problems[0]
            raise _blocked(
                f"Fix the design before the dry run: {first.message}", blocked.problems, first.code
            ) from blocked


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
    assistant's reasoning) and notes what it finds, once for each version of the plan. When what
    makes the main number or a check beside it changed since, it reads that change and the points
    still open; else, answered or not, the plan comes back as it is. With no independent model it
    records "not reviewed independently"."""
    workspace, membership = await _workspace(db, principal, project_id, workspace_id, write=True)
    await db.commit()
    async with study_reads(request.app.state, workspace.id) as reads:
        design = await _to_change(reads, workspace, design_id, membership, principal)
        await ensure_turn_allowed(request.app.state, reads, project_id)
        made = _filled_or_refused(design)
    await critique_design(request.app.state, workspace, design, made, principal.user.id, "person")
    async with study_reads(request.app.state, workspace.id) as reads:
        return ok(await _view_now(reads, workspace, design_id, principal, membership))


async def critique_design(app_state, workspace, design, made, user_id, by: runs.Starter):
    """Have the reviewer read the plan: whole the first time, then what changed in the main part
    and in the checks beside it, with the points still standing. An answer alone starts no reading:
    it goes with the plan, and the last reading is what comes back. Returns the reading, or why
    none was made (``independent`` false)."""
    now, change = reviewed.reading(made.protocol), None
    standing = []
    if design.read is not None:
        change = service.checks_change(design, now)
        if service.read_independently(design, made.protocol, now) and not change:
            return {"items": [], "independent": True, "seq": design.critic["seq"]}
        standing = [p for p in review.points(made.protocol.critique)
                    if str(p.id).startswith("critic:") and not p.closed]  # fmt: skip
        change = service.main_change(design, now) + change
    try:
        found = await reviews.run(
            app_state, workspace.id, user_id,
            lambda: critic.read(app_state, workspace, design.object_id, made.protocol, user_id,
                                standing, change),
            subject=design.object_id, work=now["main_sha256"], retry=True, by=by,
        )  # fmt: skip
    except APIError as error:
        if error.code != "REVIEW_LIMIT":
            raise
        found = {"items": [], "independent": False, "model": None, "reason": error.message}
    async with study_writes(app_state, workspace.id) as writes:
        await writes.get(Workspace, workspace.id, with_for_update=True)
        current = await _design(writes, workspace, design.object_id)
        _ensure_editable(current)
        await append_record(
            writes,
            workspace.id,
            # another request may have had it read meanwhile
            kind=service.CRITIQUE if current.read is None else service.VERIFIED,
            payload={"summary": "Independent review of the plan.", **found, **now},
            actor_kind="agent" if found["independent"] else "user",
            actor_user_id=user_id,
            actor_label=f"critic:{found['model']}" if found.get("model") else None,
            object_id=design.object_id,
            object_kind=KIND,
        )
    return found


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
    made = _filled_or_refused(design)
    await db.commit()
    items = {i.id: i for i in (made.protocol.critique.items if made.protocol.critique else [])}
    item = items.get(item_id)
    if item is None:
        raise APIError(404, "NOT_FOUND", "No such critique item on this version")
    found = review.answer_problems(item, body.resolution)
    try:
        answerable(review.points(made.protocol.critique), item_id, body.resolution, by_agent=False)
    except ValueError as error:
        found.append(Problem(code="POINT_NOT_OPEN", field=item_id, message=str(error)))
    if found:
        raise APIError(
            422,
            "ANSWER_REFUSED",
            found[0].message,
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
    made = _filled_or_refused(design)
    found = await exports.build(db, project_id, design, made, fmt)
    await db.commit()
    return Response(
        content=found.body,
        media_type=found.media_type,
        headers={"Content-Disposition": f'attachment; filename="{found.filename}"'},
    )


# --- the hypotheses of one input document, read together ----------------------------------------

_FAMILY_FIXED = ("proposed", "approved", "committed")


def _fixed(design: Design) -> bool:
    return design.status in _FAMILY_FIXED or design.committed is not None


class FamilyPut(BaseModel):
    combine: Literal["holm", "all", "separate"]
    reason: str | None = Field(default=None, max_length=1200)


async def _family_members(db: AsyncSession, workspace: Workspace, key: str) -> list[Design]:
    members = service.family_of(await service.designs_of(db, workspace.id), key)
    if not members:
        raise APIError(404, "NOT_FOUND", "No design of this family was found")
    return members


async def _member_row(db: AsyncSession, project_id: UUID, design: Design) -> dict[str, Any]:
    """What the family's table shows of one hypothesis: its plan as it stands."""
    try:
        _, made = await _plan(db, project_id, design)
    except APIError:
        made = None
    p = None if made is None else made.protocol
    fits = [r.when for r in (p.readings if p else []) if r.hypothesis in ("fits", "fits_side")]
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
    fam = members[0].question.family
    rows = {
        (d.question.hypothesis or {}).get("id"): await _member_row(db, project_id, d)
        for d in members
    }
    await db.commit()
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
            "can_change": not any(_fixed(d) for d in members),
            "hypotheses": [
                {
                    "hypothesis": m.id,
                    "statement": m.statement,
                    "primary": m.primary,
                    "claim": m.claim,
                    **rows.get(m.id, {"design_id": None}),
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
        fixed = [d.title for d in members if _fixed(d)]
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
    made = _filled_or_refused(design)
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
    _, made = await _plan(db, project_id, design)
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
