"""A research line made of several files: the primary table, a file stacked under it and a
lookup joined to it. The researcher reads what they would make, starts a Run on them, and the
core studies, publishes and exports the one table they make, every file named and hashed."""

from __future__ import annotations

import json
import zipfile
from io import BytesIO
from uuid import UUID

from logos_agent import Role

from management.workspace.data import service
from management.workspace.data.jobs import jobs_of
from tests.helpers.datasets import upload_dataset
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import intake_of as _intake
from tests.integration.workspace.helpers import records, settle, study, verify, workspace
from tests.integration.workspace.test_workspace_multi_outcome import AGENT

ROWS = 60


def _visits(start: int) -> bytes:
    lines = ["patient_id,cost"] + [
        f"{(start + i) % 45 + 1},{10 + (i * 7) % 90}" for i in range(ROWS)
    ]
    return ("\n".join(lines) + "\n").encode()


def _patients(repeat: bool = False) -> bytes:
    lines = ["patient_id,age"] + [f"{i},{20 + i}" for i in range(1, 41)]
    if repeat:
        lines.append("3,99")
    return ("\n".join(lines) + "\n").encode()


async def _upload(client, s, name: str, content: bytes) -> str:
    made = await upload_dataset(
        client, s.session, s.project["id"], name=name, content=content, filename=f"{name}.csv"
    )
    assert made.status_code == 201, made.text
    return await _intake(client, s, made.json()["data"])


async def _line(harness: Harness, client):
    s = await study(harness, client)
    harness.app.state.workspace_toolkits = None
    harness.app.state.workspace_models = lambda role: None if role == Role.CRITIC else s.model
    ws = await workspace(client, s, name="Clinic")
    may = await _upload(client, s, "visits-may", _visits(0))
    june = await _upload(client, s, "visits-june", _visits(7))
    patients = await _upload(client, s, "patients", _patients())
    inputs = [
        {"dataset_version_id": may, "role": "primary"},
        {"dataset_version_id": june, "role": "stack"},
        {"dataset_version_id": patients, "role": "lookup", "key": "patient_id"},
    ]
    return s, ws, inputs


async def test_several_files_make_the_one_table_the_line_studies_publishes_and_exports(
    harness: Harness, tmp_path, monkeypatch
):
    async with harness.client() as client:
        s, ws, inputs = await _line(harness, client)
        runs = f"{s.base}/{ws['id']}/runs"
        body = {"title": "Join the Clinic data", "inputs": inputs, "aim": "explore"}
        # read first: what the files would make, written nowhere
        seen = await client.post(f"{runs}/preview", json=body, headers=s.headers)
        assert seen.status_code == 200, seen.text
        preview = seen.json()["data"]
        stack, lookup = preview["combination"]["parts"]
        assert (stack["role"], stack["rows"]) == ("stack", ROWS)
        assert lookup["columns_added"] == ["age"] and lookup["unmatched_rows"] > 0
        assert lookup["matched_rows"] + lookup["unmatched_rows"] == 2 * ROWS
        assert preview["combination"]["rows"] == 2 * ROWS
        assert preview["opens_workspace"] and preview["queues_checks"]
        assert (await client.get(runs)).json()["data"] == []
        # start: the Run names every file with its role, its plan keeps the measure
        made = await client.post(runs, json=body, headers=s.headers)
        assert made.status_code == 201, made.text
        run = made.json()["data"]
        assert [(d["role"], d.get("key")) for d in run["datasets"]] == [
            ("primary", None), ("stack", None), ("lookup", "patient_id")]  # fmt: skip
        assert run["plan"]["combination"]["rows"] == 2 * ROWS
        await jobs_of(harness.app.state).settle()
        await settle(harness)
        base = f"{s.base}/{ws['id']}/data"
        (recipe,) = [r for r in await records(harness, ws["id"]) if r.object_kind == "recipe"]
        revision = recipe.payload["data"]
        assert [i["role"] for i in revision["inputs"]] == ["stack", "lookup"]
        assert revision["output_sha256"]
        # the core studied the combined table: the lookup's column and the file column
        names = await jobs_of(harness.app.state).run(
            harness.app.state, UUID(ws["id"]),
            lambda r: [str(c) for c in service.cleaning(r).frame.columns], AGENT,
        )  # fmt: skip
        assert {"age", "source_file", "cost"} <= set(names), names
        await verify(harness, client, s, base)
        published = await client.post(f"{base}/revisions/1/publish", headers=s.headers)
        assert published.status_code == 201, published.text
        version = published.json()["data"]
        assert version["row_count"] == 2 * ROWS
        assert {"age", "source_file"} <= set(version["column_names"])
        # the notebook reads every file, checks its hash and combines them the same way
        notebook = await client.get(f"{base}/revisions/1/notebook")
        assert notebook.status_code == 200, notebook.text
        made = json.loads(notebook.content)
        cells = "".join("".join(c["source"]) for c in made["cells"])
        assert "combine(df" in cells and "visits-june.csv" in cells and "patients.csv" in cells
        # run beside the three raw files, it builds the published table again, to its hash
        for name, content in (("visits-may", _visits(0)), ("visits-june", _visits(7)),
                              ("patients", _patients())):  # fmt: skip
            (tmp_path / f"{name}.csv").write_bytes(content)
        monkeypatch.chdir(tmp_path)
        names: dict = {}
        for cell in made["cells"]:
            if cell["cell_type"] == "code":
                exec("".join(cell["source"]), names)  # noqa: S102 - the notebook under test
        assert names["result"] == revision["output_sha256"]
        pack = await client.get(f"{base}/revisions/1/review-pack")
        assert pack.status_code == 200, pack.text
        with zipfile.ZipFile(BytesIO(pack.content)) as zipped:
            text = " ".join(zipped.read(n).decode("utf-8", "ignore") for n in zipped.namelist())
        assert "combined with patients.csv" in text
        # a later Run names the same files or none: they are fixed when the line opens
        done = await client.post(f"{runs}/{run['id']}/finish", json={"status": "completed"},
                                 headers=s.headers)  # fmt: skip
        assert done.status_code == 200, done.text
        assert len(done.json()["data"]["datasets_at_end"]) == 3
        fewer = await client.post(
            runs, json={"title": "x", "inputs": [inputs[0], inputs[2]]}, headers=s.headers
        )
        assert fewer.status_code == 409 and "INPUTS_FIXED" in fewer.text
        same = await client.post(runs, json={"title": "Next", "inputs": inputs},
                                 headers=s.headers)  # fmt: skip
        assert same.status_code == 201, same.text
        assert len(same.json()["data"]["datasets"]) == 3


async def test_files_that_would_change_the_data_are_refused_before_anything_opens(
    harness: Harness,
):
    async with harness.client() as client:
        s, ws, inputs = await _line(harness, client)
        runs = f"{s.base}/{ws['id']}/runs"
        twice = await _upload(client, s, "patients-twice", _patients(repeat=True))
        bad = [inputs[0], {"dataset_version_id": twice, "role": "lookup", "key": "patient_id"}]
        refused = await client.post(runs, json={"title": "x", "inputs": bad, "aim": "explore"},
                                    headers=s.headers)  # fmt: skip
        assert refused.status_code == 422, refused.text
        error = refused.json()["error"]
        assert error["code"] == "INPUTS_DO_NOT_COMBINE"
        assert error["reason"] == "lookup_key_not_unique"
        no_key = [inputs[0], {"dataset_version_id": twice, "role": "lookup"}]
        missing = await client.post(runs, json={"title": "x", "inputs": no_key, "aim": "explore"},
                                    headers=s.headers)  # fmt: skip
        assert missing.status_code == 422 and "KEY_REQUIRED" in missing.text
        twice_chosen = [inputs[0], {**inputs[0], "role": "stack"}]
        again = await client.post(
            runs, json={"title": "x", "inputs": twice_chosen, "aim": "explore"}, headers=s.headers
        )
        assert again.status_code == 422 and "INPUT_TWICE" in again.text
        assert (await client.get(runs)).json()["data"] == []
