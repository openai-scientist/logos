"""Errors people meet on the screens of the web app, for the Platform Admin's monitoring."""

import time
from collections import OrderedDict, deque
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends
from pydantic import BaseModel, ConfigDict, StringConstraints

from management.core.responses import ApiResponse, ok
from management.core.sessions import Principal, require_active_csrf
from management.core.telemetry import emit

router = APIRouter(prefix="/client-errors", tags=["monitoring"])

#: What one person may report in a minute, for each API process; the rest is dropped.
LIMIT = 10
WINDOW_SECONDS = 60
PEOPLE = 2000
_recent: OrderedDict[UUID, deque[float]] = OrderedDict()

Text = Annotated[str, StringConstraints(strip_whitespace=True, max_length=80)]


class ClientError(BaseModel):
    """No message and no address: either can hold what the person was working on."""

    model_config = ConfigDict(extra="forbid")

    error_class: Text
    page: Text
    frame: Text | None = None
    version: Text | None = None


def _within_limit(user_id: UUID, now: float) -> bool:
    times = _recent.setdefault(user_id, deque())
    _recent.move_to_end(user_id)
    while len(_recent) > PEOPLE:
        _recent.popitem(last=False)
    while times and now - times[0] > WINDOW_SECONDS:
        times.popleft()
    if len(times) >= LIMIT:
        return False
    times.append(now)
    return True


@router.post("", response_model=ApiResponse[None], status_code=202)
async def report_client_error(
    body: ClientError, principal: Principal = Depends(require_active_csrf)
) -> ApiResponse[None]:
    """Always 202: a report that is dropped must not become another error on the screen."""
    if _within_limit(principal.user.id, time.monotonic()):
        emit("web.error", actor_id=str(principal.user.id), attributes=body.model_dump())
    return ok(None, "Reported")
