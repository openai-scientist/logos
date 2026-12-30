from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.responses import ApiResponse, paginated
from management.core.sessions import Principal, require_active_principal
from management.db.session import get_db
from management.inbox.service import InboxItem, collect_inbox

router = APIRouter(prefix="/inbox/platform", tags=["inbox"])


@router.get(
    "",
    response_model=ApiResponse[list[InboxItem]],
    summary="What is waiting for me",
    description=(
        "My open items: project invitations (`project_invitation`), Runs I started that wait for "
        "me (`stage_run`), and handoffs and designs I can approve, or have to accept or change "
        "(`handoff`, `design`). `data.step` says what to do: continue, decide, accept, revise "
        "or hand_on (a locked design to hand off). "
        "Newest first; `meta.pagination.total` is the count for a badge."
    ),
)
async def read_inbox(
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db),
) -> ApiResponse[list[InboxItem]]:
    items = await collect_inbox(db, principal.user.id)
    return paginated(items, total=len(items), limit=max(len(items), 1), offset=0)
