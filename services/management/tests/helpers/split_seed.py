"""A run whose dataset stage decided the split: the precondition of the exploration rows."""

import hashlib
from uuid import uuid4

import numpy as np
import pandas as pd
from logos_contract.handoff import HANDOFF_SCHEMAS, DatasetSnapshot

from management.datasets.models import Dataset, DatasetVersion
from management.infra.file_store import put_json
from management.research.models import RunArtifact, StageRun

FRACTIONS = {"exploration": 0.4, "confirmation": 0.4, "reserve": 0.2}


def table_csv() -> bytes:
    rng = np.random.default_rng(7)
    frame = pd.DataFrame(
        {"row_id": range(200), "x": rng.normal(size=200), "y": rng.normal(size=200)}
    )
    return frame.to_csv(index=False).encode()


async def seed_split(harness, db, run, csv: bytes, status: str = "ACCEPTED") -> str:
    """A platform-held file, and a dataset stage (accepted unless ``status`` says otherwise) whose
    snapshot decided the split."""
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
        research_run_id=run.id, stage_key="dataset", engine_key="dataset", status=status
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
