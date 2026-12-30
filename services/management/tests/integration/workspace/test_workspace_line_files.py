"""A research line made of several files: the primary table, a file stacked under it and a
lookup joined to it. The researcher reads what they would make, starts a Run on them, and the
core studies, publishes and exports the one table they make, every file named and hashed."""

from __future__ import annotations

from logos_agent import Role

from tests.helpers.datasets import upload_dataset
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import intake_of as _intake
from tests.integration.workspace.helpers import records, study, workspace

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


async def test_arbitrary_multi_file_and_overrides_are_rejected_without_writes(harness: Harness):
    async with harness.client() as client:
        s, ws, inputs = await _line(harness, client)
        runs = f"{s.base}/{ws['id']}/runs"
        before = [(r.seq, r.kind) for r in await records(harness, ws["id"])]
        invalid = [
            [],
            inputs,
            [inputs[0], inputs[1]],
            [{**inputs[0], "role": "stack"}],
            [{**inputs[0], "key": "patient_id"}],
            [inputs[2]],
        ]
        for selection in invalid:
            body = {"title": "Clinic", "inputs": selection, "aim": "explore"}
            for endpoint in (f"{runs}/preview", runs):
                response = await client.post(endpoint, json=body, headers=s.headers)
                assert response.status_code == 422, response.text
                assert (await client.get(runs)).json()["data"] == []
                assert [(r.seq, r.kind) for r in await records(harness, ws["id"])] == before
