from datetime import UTC, datetime
from uuid import UUID

from httpx import AsyncClient

from management.core.security import token_digest
from management.runners.models import Runner
from tests.helpers.identity import mutation_headers
from tests.helpers.projects import PROJECTS

ENGINE_KEY = {"X-Service-Key": "test-service-key"}
RUNNER_KEY = {"X-Service-Key": "runner-service-key-for-tests"}
INTERNAL_RUNNER = "/api/v1/internal/runner"
DATASETS = f"{INTERNAL_RUNNER}/datasets"
CLAIM = f"{INTERNAL_RUNNER}/jobs/claim"


def bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def registration(**more: object) -> dict:
    return {
        "name": "Local survey",
        "original_filename": "survey.csv",
        "sha256": "b" * 64,
        "size_bytes": 120,
        "row_count": 12,
        "column_names": ["a", "b"],
        "disclosure": "standard",
    } | more


async def create_runner(client: AsyncClient, session: dict, project_id: str, name: str = "laptop"):
    return await client.post(
        f"{PROJECTS}/{project_id}/runners",
        json={"name": name},
        headers=mutation_headers(session["csrf_token"]),
    )


async def add_runner(
    db, project_id: UUID, user_id: UUID, token: str, *, name: str = "laptop", seen: bool = True
) -> Runner:
    """A runner row whose token is `token`, as the Platform would store it."""
    runner = Runner(
        project_id=project_id,
        name=name,
        token_digest=token_digest(token),
        created_by_user_id=user_id,
        last_seen_at=datetime.now(UTC) if seen else None,
    )
    db.add(runner)
    await db.commit()
    return runner
