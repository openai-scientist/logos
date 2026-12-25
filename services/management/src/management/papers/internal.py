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
    """The embedding provider, model and base URL the admin chose, and every provider's saved
    key (a document indexed earlier may use another provider)."""
    chosen, _ = await client.embedding_preference(db)
    box = request.app.state.secret_box
    keys = {name: await client.provider_key(db, box, name) for name in client.PROVIDERS}
    return {
        "provider": chosen["provider"],
        "model": chosen["model"] or client.DEFAULT_MODEL,
        "base_url": chosen["base_url"],
        "keys": {name: key for name, key in keys.items() if key},
        "unreadable": await client.unreadable_keys(db, box),
    }
