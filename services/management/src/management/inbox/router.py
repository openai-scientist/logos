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
        "My open items that are not research-run decisions: project invitations to accept or "
        "decline, and data-use requests I may answer. Newest first; `meta.pagination.total` is "
        "the count for a badge. Other services add their own kinds."
    ),
)
async def read_inbox(
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db),
) -> ApiResponse[list[InboxItem]]:
    items = await collect_inbox(db, principal.user.id)
    return paginated(items, total=len(items), limit=max(len(items), 1), offset=0)
