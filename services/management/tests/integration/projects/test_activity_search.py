import csv
import io

import pytest

from tests.helpers.datasets import upload_dataset
from tests.helpers.harness import Harness
from tests.helpers.identity import login
from tests.helpers.projects import PROJECTS, add_member, code, create_project


@pytest.mark.asyncio
async def test_activity_is_filtered_by_person_and_action_and_exported_as_csv(
    harness: Harness,
) -> None:
    async with (
        harness.client() as manager_client,
        harness.client() as researcher_client,
        harness.client() as reviewer_client,
    ):
        manager = await login(harness, manager_client, uid="manager", email="manager@example.com")
        researcher = await login(
            harness, researcher_client, uid="researcher", email="researcher@example.com"
        )
        await login(harness, reviewer_client, uid="reviewer", email="reviewer@example.com")
        project = await create_project(manager_client, manager)
        pid = project["id"]
        await add_member(manager_client, manager, pid, "researcher@example.com", "researcher")
        await add_member(manager_client, manager, pid, "reviewer@example.com", "reviewer")
        await upload_dataset(manager_client, manager, pid, name="Manager data")
        await upload_dataset(researcher_client, researcher, pid, name="=HYPERLINK(1)")
        url = f"{PROJECTS}/{pid}/activity"

        members = (await manager_client.get(f"{PROJECTS}/{pid}/members")).json()["data"]
        researcher_id = next(
            m["user_id"] for m in members if m["email"] == "researcher@example.com"
        )

        by_person = (await manager_client.get(url, params={"actor": researcher_id})).json()["data"]
        assert by_person
        assert {item["actor"]["user_id"] for item in by_person} == {researcher_id}

        by_action = (await manager_client.get(url, params={"action": "dataset.created"})).json()
        assert [item["action"] for item in by_action["data"]] == ["dataset.created"] * 2
        both = (
            await manager_client.get(
                url, params={"action": "dataset.created", "actor": researcher_id}
            )
        ).json()["data"]
        assert [item["resource"]["display_name"] for item in both] == ["=HYPERLINK(1)"]

        catalog = (await manager_client.get(f"{url}/actions")).json()["data"]
        assert {
            "action": "dataset.created",
            "summary": "added a dataset",
            "category": "data",
        } in catalog

        exported = await manager_client.get(f"{url}/export", params={"action": "dataset.created"})
        assert exported.status_code == 200, exported.text
        assert exported.headers["content-type"].startswith("text/csv")
        assert "attachment" in exported.headers["content-disposition"]
        assert exported.headers["cache-control"] == "private, no-store"
        rows = list(csv.reader(io.StringIO(exported.text)))
        assert rows[0] == [
            "Time (UTC)",
            "Person",
            "Action",
            "Summary",
            "Category",
            "Resource type",
            "Resource",
        ]
        assert len(rows) == 3
        # A name that looks like a formula is kept as text.
        assert "'=HYPERLINK(1)" in {row[6] for row in rows[1:]}

        # Reading and exporting share one rule: the Reviewer has neither.
        assert code(await reviewer_client.get(url)) == (403, "ROLE_REQUIRED")
        assert code(await reviewer_client.get(f"{url}/export")) == (403, "ROLE_REQUIRED")
        assert code(await reviewer_client.get(f"{url}/actions")) == (403, "ROLE_REQUIRED")
        bad = await manager_client.get(f"{url}/export", params={"from": "2026-01-01T00:00:00"})
        assert code(bad) == (422, "TIMEZONE_REQUIRED")
