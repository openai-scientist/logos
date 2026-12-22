"""A package is profiled as the one table its files combine into, the table a Data run reads."""

import json

import pytest

from management.datasets import profiling
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS, create_project

MAIN = b"id,day,contact\n" + b"".join(
    f"{i},2024-01-{i % 28 + 1:02d},person{i}@example.com\n".encode() for i in range(40)
)
LOOKUP = b"id,city\n" + b"".join(f"{i},{'Hue' if i % 2 else 'Hanoi'}\n".encode() for i in range(40))


@pytest.mark.asyncio
async def test_the_combined_table_of_a_package_is_profiled_and_previewed(harness):
    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="owner@example.com")
        project = await create_project(client, session)
        headers = mutation_headers(session["csrf_token"])
        base = f"{PROJECTS}/{project['id']}/datasets"
        created = await client.post(
            base + "/package",
            headers=headers,
            data={"name": "Two files"},
            files=[("files", ("main.csv", MAIN)), ("files", ("lookup.csv", LOOKUP))],
        )
        assert created.status_code == 201, created.text
        dataset = created.json()["data"]
        url = f"{base}/{dataset['id']}/versions/{dataset['latest_version']['id']}"

        async def profile():
            response = await client.get(url + "/profile")
            assert response.status_code == 200, response.text
            return response.json()["data"], response.text

        # nobody has said how the files combine: there is no table to profile, or to preview
        await profiling.run_once(harness.app.state)
        assert (await profile())[0]["status"] == "unavailable"
        refused = await client.get(url + "/preview?combined=true")
        assert refused.status_code == 409, refused.text

        def configure(role: str):
            joined = {"name": "lookup", "role": role, **({"key": "id"} if role == "lookup" else {})}
            return client.patch(
                url + "/package",
                headers=headers,
                json={"resources": [{"name": "main", "role": "primary"}, joined]},
            )

        assert (await configure("lookup")).status_code == 200
        waiting = (await profile())[0]
        assert (waiting["status"], waiting["tables"][0]["status"]) == ("profiling", "queued")

        await profiling.run_once(harness.app.state)
        data, text = await profile()
        table = data["tables"][0]
        assert (data["status"], table["rows"], table["column_count"]) == ("ready", 40, 4)
        kinds = {c["name"]: c["type"] for c in table["stats"]["columns"]}
        assert list(kinds) == ["id", "day", "contact", "city"]
        assert (kinds["id"], kinds["day"]) == ("integer", "datetime")
        assert "contact" in table["personal_columns"] and "@example.com" not in text

        preview = await client.get(url + "/preview?combined=true&limit=2")
        assert preview.status_code == 200, preview.text
        shown = preview.json()["data"]
        assert shown["columns"] == ["id", "day", "contact", "city"] and shown["truncated"]
        assert shown["rows"][0] == ["0", "2024-01-01", "[REDACTED]", "Hanoi"]
        # without `combined`, the main file as before
        plain = (await client.get(url + "/preview")).json()["data"]
        assert plain["columns"] == ["id", "day", "contact"]

        seen = await client.post(
            url + "/profile/views", headers=headers, json={"columns": ["city"]}
        )
        assert seen.json()["data"] == {"recorded": 1}, json.dumps(seen.json())

        # files combined another way are another table, with a profile of its own
        assert (await configure("aside")).status_code == 200
        assert (await profile())[0]["tables"][0]["status"] == "queued"
        await profiling.run_once(harness.app.state)
        assert (await profile())[0]["tables"][0]["column_count"] == 3
