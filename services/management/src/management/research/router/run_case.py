from typing import Any
from uuid import UUID

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.service import (
    ensure_writable_project,
    lock_project_scope,
    require_project_access,
)
from management.audit.service import record_audit
from management.core.errors import APIError
from management.core.responses import ok
from management.core.sessions import Principal, require_active_csrf
from management.db.session import get_db
from management.research.case import CHARTER_FIELDS, amend
from management.research.pi.service import add_note, pi_active, run_active
from management.research.schemas.runs import RUN_ERRORS
from management.research.service import get_run
from management.research.stage_runs import append_run_event

router = APIRouter(prefix="/projects/{project_id}/runs/{run_id}/case", tags=["run case"])


class AmendmentIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    changes: dict[str, Any] = Field(
        description=(
            "The fields to change, by name: problem (the text), intent ({kind, text}), context, "
            "constraints, references, domains, and the charter fields ("
            + ", ".join(CHARTER_FIELDS)
            + "). Each value replaces the old one."
        ),
    )
    reason: str = Field(
        max_length=2000, description="Why the case changes (at least 12 characters)."
    )


@router.post(
    "/amendments",
    summary="Change a settled research case, with a reason",
    description=(
        "The only way to change a settled case. The case version goes up by one and the "
        "amendment is listed in `case.amendments`. A stage run that has started keeps the case "
        "it started on; the next stage run to start gets the new one. Answers 409 "
        "CASE_NOT_SETTLED while the case is a draft, 409 RUN_FINISHED when the run has ended, "
        "and 422 CASE_AMENDMENT_INVALID when the changed case is not valid."
    ),
    responses=RUN_ERRORS,
)
async def amend_case(
    project_id: UUID,
    run_id: UUID,
    body: AmendmentIn,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
):
    await lock_project_scope(db, project_id)
    project, _ = await require_project_access(db, principal, project_id, contribute=True, lock=True)
    ensure_writable_project(project)
    run = await get_run(db, project_id, run_id, lock=True)
    if not run_active(run):
        raise APIError(409, "RUN_FINISHED", "This run has already finished")
    amendment = amend(run, body.changes, body.reason)
    fields = ", ".join(amendment.fields)
    append_run_event(
        db,
        run,
        None,
        "case.amended",
        {
            "version": amendment.version,
            "fields": amendment.fields,
            "reason": amendment.reason,
        },
        actor="user",
    )
    record_audit(
        db,
        actor_user_id=principal.user.id,
        action="run.case_amended",
        resource_type="run",
        resource_id=run.id,
        project_id=project_id,
        request_id=getattr(request.state, "request_id", None),
        details={
            "version": amendment.version,
            "fields": amendment.fields,
            "reason": amendment.reason,
        },
    )
    if pi_active(request.app.state, run):
        # The PI reads the notebook at its next consultation.
        add_note(
            db,
            run,
            "decision",
            f"The researcher amended the research case (v{amendment.version}): {fields}. "
            f"Reason: {amendment.reason}",
            "user",
            stage_key=run.current_stage_key,
        )
    return ok(
        {"case": run.research_case, "amendment": amendment.model_dump(mode="json")},
        "Case amended",
    )
