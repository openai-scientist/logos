"""An exploration question reaches the explorer with the exploration rows of the run's table and
none of the others, and no lease is kept in the note it leaves (S2, and the lease never stored)."""

import hashlib
import json
from io import BytesIO
from uuid import uuid4

import httpx
import numpy as np
import pandas as pd
import pytest
from logos_contract.handoff import HANDOFF_SCHEMAS, DatasetSnapshot
from logos_tables.split import CONFIRMATION, EXPLORATION, split_labels
from sqlalchemy import select

from management.datasets.models import Dataset, DatasetVersion
from management.infra.file_store import put_json
from management.research.models import ExplorationNote, RunArtifact, StageRun
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS
from tests.helpers.research import open_pipeline

FRACTIONS = {"exploration": 0.4, "confirmation": 0.4, "reserve": 0.2}
ANSWER = {
    "status": "ok",
    "code": "result = df",
    "rows": [{"group": "a", "mean": 1.5}],
    "row_count": 1,
    "columns": ["group", "mean"],
    "chart": {"type": "bar"},
    "refined_goal": {"chart": {"type": "bar"}},
    "df_version": "0.7.0",
}


def _table() -> bytes:
    rng = np.random.default_rng(7)
    frame = pd.DataFrame(
        {"row_id": range(200), "x": rng.normal(size=200), "y": rng.normal(size=200)}
    )
    return frame.to_csv(index=False).encode()


async def _seed(harness, db, run, csv: bytes) -> str:
    """A platform-held file, and an accepted dataset stage whose snapshot decided the split."""
    sha = hashlib.sha256(csv).hexdigest()
    key = f"datasets/{uuid4()}.csv"

    async def chunks():
        yield csv

    await harness.app.state.file_store.put(key, chunks())
    dataset = Dataset(
        project_id=run.project_id, name="d", created_by_user_id=run.created_by_user_id
    )
    db.add(dataset)
    await db.flush()
    version = DatasetVersion(
        dataset_id=dataset.id,
        version_number=1,
        storage_key=key,
        original_filename="d.csv",
        size_bytes=len(csv),
        sha256=sha,
        row_count=200,
        column_names=["row_id", "x", "y"],
        created_by_user_id=run.created_by_user_id,
    )
    db.add(version)
    await db.flush()
    run.dataset_version_id = version.id
    stage = StageRun(
        research_run_id=run.id, stage_key="dataset", engine_key="dataset", status="ACCEPTED"
    )
    db.add(stage)
    await db.flush()
    snapshot = DatasetSnapshot(
        id="dataset-snapshot",
        version=1,
        sources=[{"id": "s1", "role": "primary", "sha256": sha}],
        source_roles={"primary": "s1"},
        split={"method": "random_rows", "fractions": FRACTIONS, "outcomes": []},
    )
    skey = f"runs/{run.id}/{uuid4()}.json"
    stored = await put_json(harness.app.state.file_store, skey, snapshot.model_dump(mode="json"))
    db.add(
        RunArtifact(
            run_id=run.id,
            stage_run_id=stage.id,
            schema_id=HANDOFF_SCHEMAS[DatasetSnapshot],
            version=1,
            kind="other",
            filename="snapshot.json",
            content_type="application/json",
            storage_key=skey,
            size_bytes=stored.size_bytes,
            sha256=stored.sha256,
        )
    )
    await db.commit()
    return sha


@pytest.mark.parametrize("explorer", ["answers", "error_echoes_the_lease"])
async def test_only_exploration_rows_reach_the_explorer_and_no_lease_is_kept(tmp_path, explorer):
    async with open_pipeline(tmp_path) as (harness, db, run, _stage, _fakes):
        csv = _table()
        sha = await _seed(harness, db, run, csv)
        harness.app.state.settings.explorer_url = "http://explorer.test"
        sent: list[dict] = []

        def explorer_app(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            sent.append(body)
            if explorer == "answers":
                return httpx.Response(200, json=ANSWER)
            return httpx.Response(
                200, json={"status": "error", "message": f"401 for key {body['lease']}"}
            )

        harness.app.state.explorer_transport = httpx.MockTransport(explorer_app)
        async with harness.client() as client:
            session = await login(harness, client, uid="owner", email="owner@example.com")
            asked = await client.post(
                f"{PROJECTS}/{run.project_id}/runs/{run.id}/explorations",
                json={"question": "mean of y by group"},
                headers=mutation_headers(session["csrf_token"]),
            )
            listed = await client.get(f"{PROJECTS}/{run.project_id}/runs/{run.id}/explorations")
        assert asked.status_code == 200, asked.text
        assert [n["id"] for n in listed.json()["data"]] == [asked.json()["data"]["id"]]

        frame = pd.read_csv(BytesIO(csv))
        labels = split_labels(len(frame), sha, FRACTIONS, None, frame, [])
        # Positive control: the table does hold confirmation rows before anything is filtered.
        assert (labels == CONFIRMATION).sum() > 0
        assert len(frame) > (labels == EXPLORATION).sum()

        (request,) = sent
        sent_ids = {row["row_id"] for row in request["table"]}
        assert len(request["table"]) == int((labels == EXPLORATION).sum())
        assert sent_ids == set(frame["row_id"][labels == EXPLORATION])
        assert sent_ids.isdisjoint(frame["row_id"][labels == CONFIRMATION])

        async with harness.factory() as check:
            notes = (await check.scalars(select(ExplorationNote))).all()
        (note,) = notes
        stored_values = json.dumps(
            {c.name: getattr(note, c.name) for c in ExplorationNote.__table__.columns},
            default=str,
        )
        assert request["lease"] not in stored_values
        assert request["lease"] not in json.dumps(asked.json())
        assert note.status == ("ok" if explorer == "answers" else "error")
