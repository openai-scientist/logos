import pytest

from tests.helpers.datasets import upload_dataset
from tests.helpers.harness import Harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS, add_member, create_project

PEOPLE = (
    b"full_name,contact,city,student_id,score\n"
    b"Ann Lee,ann@example.com,Hanoi,S001,7\n"
    b"Bao Tran,bao@example.com,Hue,S002,8\n"
)


@pytest.mark.asyncio
async def test_stored_decisions_drive_the_preview_masking(harness: Harness) -> None:
    async with harness.client() as manager_client, harness.client() as researcher_client:
        manager = await login(harness, manager_client, uid="pm", email="pm@example.com")
        researcher = await login(harness, researcher_client, uid="res", email="res@example.com")
        project = await create_project(manager_client, manager)
        pid = project["id"]
        await add_member(manager_client, manager, pid, "res@example.com", "researcher")
        dataset = (
            await upload_dataset(manager_client, manager, pid, content=PEOPLE, filename="p.csv")
        ).json()["data"]
        base = f"{PROJECTS}/{pid}/datasets/{dataset['id']}"
        url = f"{base}/personal-columns"
        preview = f"{base}/versions/{dataset['latest_version']['id']}/preview"

        # Nobody decided yet: the header is the guess.
        before = (await manager_client.get(url)).json()["data"]
        assert before["can_edit"] is True
        guess = {c["column"]: (c["personal"], c["source"]) for c in before["columns"]}
        assert guess["full_name"] == (True, "detected")
        assert guess["student_id"] == (True, "detected")
        assert guess["city"] == (False, "detected")
        first = (await manager_client.get(preview)).json()["data"]
        assert first["classification_stored"] is False
        assert first["rows"][0][2] == "Hanoi"

        # A Researcher who did not upload the file cannot decide.
        refused = await researcher_client.put(
            url,
            json={"columns": [{"column": "city", "personal": True}]},
            headers=mutation_headers(researcher["csrf_token"]),
        )
        assert (refused.status_code, refused.json()["error"]["code"]) == (
            403,
            "DATASET_STEWARD_ONLY",
        )
        assert (await researcher_client.get(url)).json()["data"]["can_edit"] is False

        unknown = await manager_client.put(
            url,
            json={"columns": [{"column": "nope", "personal": True}]},
            headers=mutation_headers(manager["csrf_token"]),
        )
        assert (unknown.status_code, unknown.json()["error"]["code"]) == (422, "UNKNOWN_COLUMN")

        saved = await manager_client.put(
            url,
            json={
                "columns": [
                    {"column": "city", "personal": True},
                    {"column": "student_id", "personal": False},
                ]
            },
            headers=mutation_headers(manager["csrf_token"]),
        )
        assert saved.status_code == 200, saved.text
        after = {c["column"]: (c["personal"], c["source"]) for c in saved.json()["data"]["columns"]}
        assert after["city"] == (True, "confirmed")
        assert after["student_id"] == (False, "confirmed")
        assert after["full_name"] == (True, "detected")

        # The preview follows the decisions: city is hidden, student_id is shown, and a column
        # nobody decided (contact) is still guessed from its cells.
        data = (await manager_client.get(preview)).json()["data"]
        assert data["classification_stored"] is True
        assert data["rows"][0] == ["[REDACTED]", "[REDACTED]", "[REDACTED]", "S001", "7"]
        assert data["masked_cells"] == 6
