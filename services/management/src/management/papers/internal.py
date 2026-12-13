"""What the Papers service reads back from management, behind its own service token."""

from fastapi import APIRouter, Depends, Request

from management.core.errors import APIError
from management.db.session import get_db
from management.papers import client


def require_papers_service(request: Request):
    if not client.papers_token_matches(
        request.app.state.settings, request.headers.get("X-Papers-Token")
    ):
        raise APIError(401, "SERVICE_KEY_INVALID", "A valid service key is required")


router = APIRouter(
    prefix="/internal/papers",
    tags=["papers service"],
    dependencies=[Depends(require_papers_service)],
)


@router.get("/gemini-key")
async def gemini_key(request: Request, db=Depends(get_db, scope="function")):
    """The admin's Gemini key for document embeddings; null when none is saved."""
    return {"api_key": await client.gemini_key(db, request.app.state.secret_box)}
