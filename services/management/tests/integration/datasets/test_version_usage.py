from uuid import UUID, uuid4

import pytest
from sqlalchemy import select

from management.identity.models import User
from management.research.models import ResearchRun
from tests.helpers.datasets import upload_dataset
from tests.helpers.harness import Harness
from tests.helpers.identity import login
from tests.helpers.projects import PROJECTS, create_project
from tests.helpers.research import case_dict


@pytest.mark.asyncio
async def test_version_usage_lists_the_runs_that_used_each_version(harness: Harness) -> None:
    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="owner@example.com")
        project = await create_project(client, session)
        created = (await upload_dataset(client, session, project["id"])).json()["data"]
        version_id = created["latest_version"]["id"]
        url = f"{PROJECTS}/{project['id']}/datasets/{created['id']}/versions/usage"

        before = (await client.get(url)).json()["data"]
        assert before == [{"version_id": version_id, "run_count": 0, "runs": []}]

        async with harness.factory() as db:
            owner = await db.scalar(select(User).where(User.email == "owner@example.com"))
            for status in ("completed", "failed"):
                db.add(
                    ResearchRun(
                        id=uuid4(),
                        project_id=UUID(project["id"]),
                        created_by_user_id=owner.id,
                        dataset_version_id=UUID(version_id),
                        research_case=case_dict(),
                        token_budget=1_000_000,
                        status=status,
                    )
                )
            await db.commit()

        after = (await client.get(url)).json()["data"]
        assert len(after) == 1
        assert after[0]["version_id"] == version_id
        assert after[0]["run_count"] == 2
        assert {run["status"] for run in after[0]["runs"]} == {"completed", "failed"}
        assert all(run["role"] == "analysis" for run in after[0]["runs"])
