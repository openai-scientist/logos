"""The domain outbox as an operator sees it: events in order and each reader's lag."""

from datetime import datetime
from typing import Any

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.service import require_platform_admin
from management.core.responses import ApiResponse, ok
from management.core.sessions import Principal
from management.db.outbox import DomainEventCursor, newest_seq, read_after
from management.db.session import get_db

router = APIRouter(prefix="/admin/outbox", tags=["monitoring"])


class EventItem(BaseModel):
    seq: int
    event_id: str
    type: str
    aggregate_type: str
    aggregate_id: str
    project_id: str | None
    payload: dict[str, Any]
    occurred_at: datetime


class ReaderLag(BaseModel):
    consumer: str
    last_seq: int
    lag: int


class OutboxStatus(BaseModel):
    newest_seq: int
    readers: list[ReaderLag]


@router.get("", response_model=ApiResponse[OutboxStatus])
async def outbox_status(
    principal: Principal = Depends(require_platform_admin),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[OutboxStatus]:
    newest = await newest_seq(db)
    readers = await db.scalars(select(DomainEventCursor).order_by(DomainEventCursor.consumer))
    return ok(
        OutboxStatus(
            newest_seq=newest,
            readers=[
                ReaderLag(consumer=r.consumer, last_seq=r.last_seq, lag=newest - r.last_seq)
                for r in readers
            ],
        )
    )


@router.get("/events", response_model=ApiResponse[list[EventItem]])
async def outbox_events(
    after: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=500),
    principal: Principal = Depends(require_platform_admin),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[EventItem]]:
    """Events after `after`, oldest first; ids and states only."""
    return ok(
        [
            EventItem(
                seq=e.seq,
                event_id=str(e.event_id),
                type=e.type,
                aggregate_type=e.aggregate_type,
                aggregate_id=e.aggregate_id,
                project_id=str(e.project_id) if e.project_id else None,
                payload=e.payload,
                occurred_at=e.occurred_at,
            )
            for e in await read_after(db, after, limit)
        ]
    )
