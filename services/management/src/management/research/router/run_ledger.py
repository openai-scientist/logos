"""The research ledger of a run: what its stages learned, decided and left open, read in one place.

Two records feed it and neither changes: the ledger the latest stage hand-off carries, and the
assumptions a stage made instead of asking, which the engines publish as ``<engine>.assumption``
events. Nothing is stored for it. An entry that rests on a confirmatory result stays out until the
run has a valid Unseal.
"""

import json
from typing import Any, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, Request
from logos_contract.handoff import HANDOFF_SCHEMAS
from logos_contract.handoff_decisions import (
    ANSWER_SELECTED,
    CLAIM,
    NEXT_STEP,
    DecisionBy,
    LedgerEntry,
    LedgerKind,
    LedgerSource,
    LedgerState,
)
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.service import require_project_access
from management.core.responses import ApiResponse, ErrorResponse, ok
from management.core.sessions import Principal, require_active_principal
from management.db.session import get_db
from management.research.jobs.envelope_models import EnvelopeUnseal
from management.research.models import RunArtifact, RunEvent
from management.research.service import get_run

router = APIRouter(prefix="/projects/{project_id}/runs/{run_id}/ledger", tags=["runs"])

NOT_FOUND = {404: {"model": ErrorResponse, "description": "The run was not found"}}

#: The kinds of record that rest on a confirmatory result.
_SEALED_KINDS = frozenset({CLAIM, NEXT_STEP, ANSWER_SELECTED})


class LedgerItem(BaseModel):
    id: str
    kind: LedgerKind
    subject: str
    value: Any = None
    source: LedgerSource
    state: LedgerState
    by: DecisionBy
    at: str = ""
    supersedes: str | None = None
    quote: str | None = None
    stage: str = ""
    #: ``handoff``: a line of the latest hand-off's ledger; ``event``: an assumption a stage made
    #: instead of asking.
    origin: Literal["handoff", "event"]
    #: Why the agent assumed it; set on an ``event`` line.
    reason: str | None = None


class RunLedger(BaseModel):
    items: list[LedgerItem]
    #: The stage run of the hand-off the ledger lines come from; None when no stage has published.
    handoff_stage_run_id: str | None = None


async def _handoff_lines(
    db: AsyncSession, request: Request, run_id: UUID
) -> tuple[list[LedgerEntry], str | None]:
    artifact = await db.scalar(
        select(RunArtifact)
        .where(RunArtifact.run_id == run_id, RunArtifact.schema_id.in_(HANDOFF_SCHEMAS.values()))
        .order_by(RunArtifact.created_at.desc(), RunArtifact.version.desc())
        .limit(1)
    )
    if artifact is None:
        return [], None
    body = b"".join([c async for c in request.app.state.file_store.open(artifact.storage_key)])
    try:
        raw = json.loads(body).get("ledger") or []
        lines = [LedgerEntry.model_validate(e) for e in raw]
    except (ValueError, AttributeError):
        return [], str(artifact.stage_run_id) if artifact.stage_run_id else None
    stage = str(artifact.stage_run_id) if artifact.stage_run_id else None
    return lines, stage


@router.get(
    "",
    response_model=ApiResponse[RunLedger],
    summary="List the research ledger of a run",
    description=(
        "The lines of the latest stage hand-off's ledger, then the assumptions the agent made "
        "instead of asking (`origin: event`). Filter with `kind` and `by`. A line that rests on "
        "a confirmatory result (a claim, a next step, a selected answer) is left out until the "
        "run has been unsealed."
    ),
    responses=NOT_FOUND,
)
async def list_run_ledger(
    project_id: UUID,
    run_id: UUID,
    request: Request,
    kind: LedgerKind | None = None,
    by: DecisionBy | None = None,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[RunLedger]:
    await require_project_access(db, principal, project_id)
    run = await get_run(db, project_id, run_id)
    unsealed = (
        await db.scalar(
            select(EnvelopeUnseal.id).where(EnvelopeUnseal.research_run_id == run.id).limit(1)
        )
        is not None
    )
    lines, stage_run_id = await _handoff_lines(db, request, run.id)
    items = [
        LedgerItem(**line.model_dump(mode="json"), origin="handoff")
        for line in lines
        if unsealed or line.subject.partition(":")[0] not in _SEALED_KINDS
    ]
    events = await db.scalars(
        select(RunEvent)
        .where(RunEvent.run_id == run.id, RunEvent.type.like("%.assumption"))
        .order_by(RunEvent.seq)
    )
    for event in events:
        payload = event.payload or {}
        items.append(
            LedgerItem(
                id=f"assumption:{event.seq}",
                kind="decision",
                subject=str(payload.get("question") or ""),
                value=payload.get("default"),
                source="agent",
                state="suggested",
                by="agent",
                at=event.created_at.isoformat(),
                stage=event.stage_key or "",
                origin="event",
                reason=payload.get("reason"),
            )
        )
    if kind is not None:
        items = [i for i in items if i.kind == kind]
    if by is not None:
        items = [i for i in items if i.by == by]
    return ok(RunLedger(items=items, handoff_stage_run_id=stage_run_id))
