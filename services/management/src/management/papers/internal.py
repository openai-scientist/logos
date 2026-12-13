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


@router.get("/embedding")
async def embedding(request: Request, db=Depends(get_db, scope="function")):
    """The Hugging Face key and the embedding model the admin chose (null: none saved)."""
    model, _ = await client.embedding_preference(db)
    return {
        "api_key": await client.hf_token(db, request.app.state.secret_box),
        "model": model or client.DEFAULT_MODEL,
    }
