"""A table whose column names are years (as the World Bank writes it) through the Platform: the
Intake keeps its 219 rows and its own column names, the data Workspace reads the same, and the
clean version is rebuilt and verified. A Workspace may describe a population (``describe``)."""

import json

import numpy as np

from management.workspace.data.jobs import jobs_of
from management.workspace.data.store import CORE
from tests.helpers.datasets import upload_dataset
from tests.helpers.harness import Harness
from tests.helpers.projects import PROJECTS
from tests.integration.workspace.helpers import intake_of, open_data, records, study, workspace

YEARS = [str(y) for y in range(1960, 2016)]


def years_table(rows: int = 219) -> bytes:
    rng = np.random.default_rng(1)
    lines = [",".join(["Country Name", "Country Code", *YEARS])]
    for i in range(rows):
        values = [f"{v:.3f}" if rng.random() > 0.1 else "" for v in rng.uniform(1, 7, len(YEARS))]
        lines.append(",".join([f"Country {i}", f"C{i:03d}", *values]))
    return ("\n".join(lines) + "\n").encode()


async def _job(harness, client, base: str, answer) -> dict:
    assert answer.status_code == 202, answer.text
    await jobs_of(harness.app.state).settle()
    job = (await client.get(f"{base}/jobs/{answer.json()['data']['id']}")).json()["data"]
    assert job["status"] == "finished", job
    return job["result"]


async def test_a_header_of_years_keeps_its_rows_and_names_from_intake_to_verification(
    harness: Harness,
):
    async with harness.client() as client:
        s = await study(harness, client)
        uploaded = await upload_dataset(
            client, s.session, s.project["id"], content=years_table(), filename="fertility.csv"
        )
        assert uploaded.status_code == 201, uploaded.text
        dataset = uploaded.json()["data"]
        version_id = await intake_of(client, s, dataset)
        listed = await client.get(
            f"{PROJECTS}/{s.project['id']}/datasets/{dataset['id']}/versions",
            params={"kind": "intake"},
        )
        (intake,) = listed.json()["data"]
        assert intake["row_count"] == 219
        assert intake["column_names"] == ["Country Name", "Country Code", *YEARS]

        ws = await workspace(client, s)
        base = f"{s.base}/{ws['id']}/data"
        await open_data(client, s, ws, version_id, purpose="describe")
        await _job(
            harness,
            client,
            base,
            await client.post(
                f"{base}/checks", json={"dataset_version_id": version_id}, headers=s.headers
            ),
        )
        verify = f"{base}/verify"
        result = await _job(
            harness, client, base, await client.post(verify, json={}, headers=s.headers)
        )
        rerun = next(c for c in result["conditions"] if c["name"] == "rerun")
        for new in rerun["new_unhandled"]:
            classified = await client.post(
                f"{base}/findings/{new['id']}/classification",
                json={"status": "signal", "reason": "read and kept"},
                headers=s.headers,
            )
            assert classified.status_code == 200, classified.text
        result = await _job(
            harness, client, base, await client.post(verify, json={}, headers=s.headers)
        )
        assert result["clean"], result["label"]
        progress = (await client.get(f"{base}/progress")).json()["data"]
        names = [c["name"] for c in progress["readiness"]["levels"][1]["conditions"]]
        assert "outcome_named" not in names and "unit_settled" in names

    rows = await records(harness, ws["id"])
    core = [json.loads(r.payload[CORE]) for r in rows if CORE in (r.payload or {})]
    (version,) = [c["object"] for c in core if c["type"] == "DatasetVersion"]
    assert (version["rows"], version["columns"]) == (219, 58)
    columns = [c["object"]["name"] for c in core if c["type"] == "Column"]
    assert columns[:3] == ["Country Name", "Country Code", "1960"] and len(columns) == 58
