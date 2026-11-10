"""Export a closed run as an RO-Crate (1.1) that follows the Workflow Run Crate profile.

The zip holds ``ro-crate-metadata.json`` and every run artifact. The input dataset is described
by its version id and sha256 only; its bytes are never copied.
"""

import asyncio
import json
import tempfile
import zipfile
from pathlib import PurePosixPath
from typing import IO, Any
from urllib.parse import quote

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.errors import APIError
from management.datasets.models import DatasetVersion
from management.infra.file_store import FileStore, safe_filename
from management.research.jobs.models import ResearchBundleSeal, ResearchSeal
from management.research.models import ResearchRun, RunArtifact, StageRun

ENDED_RUN_STATUSES = ("completed", "failed", "stopped")
MAX_EXPORT_BYTES = 1_073_741_824
RO_CRATE_CONTEXT = "https://w3id.org/ro/crate/1.1/context"
RO_CRATE_SPEC = "https://w3id.org/ro/crate/1.1"
WORKFLOW_RUN_PROFILE = "https://w3id.org/ro/wfrun/process/0.5"
METADATA_NAME = "ro-crate-metadata.json"
INPUT_DATASET_ID = "#input-dataset"
SPOOL_MAX_BYTES = 8 * 1024 * 1024
UNSTAGED_FOLDER = "run"

ACTION_STATUS = {
    "PENDING": "PotentialActionStatus",
    "RUNNING": "ActiveActionStatus",
    "COMPLETED": "CompletedActionStatus",
    "ACCEPTED": "CompletedActionStatus",
    "SUPERSEDED": "CompletedActionStatus",
    "FAILED": "FailedActionStatus",
    "STOPPED": "FailedActionStatus",
}


def run_has_ended(run: ResearchRun) -> bool:
    """True when the run can no longer change. A `budget_exceeded` run that still has a pipeline
    is resumable, so it has not ended."""
    return run.status in ENDED_RUN_STATUSES or (
        run.status == "budget_exceeded" and run.pipeline_key is None
    )


def _ref(entity_id: str) -> dict[str, str]:
    return {"@id": entity_id}


def _zip_names(stages: list[StageRun], artifacts: list[RunArtifact]) -> dict[Any, str]:
    """Map each artifact id to its path in the zip; a repeated filename gets a suffix."""
    folders: dict[Any, str] = {
        stage.id: f"stages/{number:02d}-{safe_filename(stage.stage_key, 'stage')}"
        for number, stage in enumerate(stages, start=1)
    }
    taken: set[str] = set()
    names: dict[Any, str] = {}
    for artifact in artifacts:
        folder = folders.get(artifact.stage_run_id, UNSTAGED_FOLDER)
        filename = safe_filename(artifact.filename, "file")
        path = f"{folder}/{filename}"
        if path in taken:
            suffix = str(artifact.version) if artifact.version else artifact.id.hex[:8]
            path = _suffixed(folder, filename, suffix)
            if path in taken:
                path = _suffixed(folder, filename, artifact.id.hex[:8])
        taken.add(path)
        names[artifact.id] = path
    return names


def _suffixed(folder: str, filename: str, suffix: str) -> str:
    name = PurePosixPath(filename)
    return f"{folder}/{name.stem}-{suffix}{name.suffix}"


def build_metadata(
    run: ResearchRun,
    stages: list[StageRun],
    artifacts: list[RunArtifact],
    names: dict[Any, str],
    missing: set[Any],
    dataset: DatasetVersion | None,
    bundle_seals: list[ResearchBundleSeal] | None = None,
) -> dict[str, Any]:
    """The ``ro-crate-metadata.json`` document of a run."""
    files_by_stage: dict[Any, list[str]] = {}
    for artifact in artifacts:
        files_by_stage.setdefault(artifact.stage_run_id, []).append(quote(names[artifact.id]))

    actions: list[dict[str, Any]] = []
    engines: dict[str, dict[str, Any]] = {}
    for stage in stages:
        engines.setdefault(
            stage.engine_key,
            {
                "@id": f"#engine-{stage.engine_key}",
                "@type": "SoftwareApplication",
                "name": stage.engine_key,
            },
        )
        action: dict[str, Any] = {
            "@id": f"#stage-run-{stage.id}",
            "@type": "CreateAction",
            "name": stage.stage_key,
            "instrument": _ref(f"#engine-{stage.engine_key}"),
            "startTime": stage.created_at.isoformat(),
            "actionStatus": ACTION_STATUS.get(stage.status, "PotentialActionStatus"),
            "result": [_ref(path) for path in files_by_stage.get(stage.id, [])],
        }
        if stage.finished_at is not None:
            action["endTime"] = stage.finished_at.isoformat()
        if dataset is not None:
            action["object"] = _ref(INPUT_DATASET_ID)
        actions.append(action)

    files: list[dict[str, Any]] = []
    for artifact in artifacts:
        entry: dict[str, Any] = {
            "@id": quote(names[artifact.id]),
            "@type": "File",
            "name": artifact.filename,
            "contentSize": artifact.size_bytes,
            "sha256": artifact.sha256,
            "encodingFormat": artifact.content_type,
        }
        if artifact.schema_id:
            entry["additionalType"] = artifact.schema_id
        if artifact.id in missing:
            entry["missing"] = True
        files.append(entry)

    finished = run.finished_at or run.updated_at
    root: dict[str, Any] = {
        "@id": "./",
        "@type": "Dataset",
        "name": f"Logos run {run.id}",
        "datePublished": finished.isoformat(),
        "conformsTo": _ref(WORKFLOW_RUN_PROFILE),
        "hasPart": [_ref(file["@id"]) for file in files],
        "mentions": [_ref(action["@id"]) for action in actions],
    }
    graph: list[dict[str, Any]] = [
        {
            "@id": METADATA_NAME,
            "@type": "CreativeWork",
            "about": _ref("./"),
            "conformsTo": _ref(RO_CRATE_SPEC),
        },
        root,
        {"@id": WORKFLOW_RUN_PROFILE, "@type": "CreativeWork", "name": "Workflow Run Crate"},
    ]
    if dataset is not None:
        graph.append(
            {
                "@id": INPUT_DATASET_ID,
                "@type": "Dataset",
                "name": dataset.original_filename,
                "identifier": str(dataset.id),
                "sha256": dataset.sha256,
                "contentSize": dataset.size_bytes,
            }
        )
    graph.extend(
        {
            "@id": f"#bundle-seal-{bundle.id}",
            "@type": "CreativeWork",
            "name": f"Sealed bundle of {bundle.experiment_id}",
            "identifier": bundle.experiment_id,
            "sha256": bundle.sha256,
            "calibration": bundle.calibration,
        }
        for bundle in bundle_seals or []
    )
    graph.extend(engines.values())
    graph.extend(actions)
    graph.extend(files)
    return {"@context": RO_CRATE_CONTEXT, "@graph": graph}


async def build_export(
    db: AsyncSession, store: FileStore, run: ResearchRun
) -> tuple[IO[bytes], int]:
    """Write the run's zip to a spooled temporary file, positioned at its start.

    The caller owns the returned file and closes it. Ends the database transaction before the
    artifacts are read.
    """
    stages = list(
        await db.scalars(
            select(StageRun)
            .where(StageRun.research_run_id == run.id)
            .order_by(StageRun.created_at, StageRun.id)
        )
    )
    artifacts = list(
        await db.scalars(
            select(RunArtifact)
            .where(RunArtifact.run_id == run.id)
            .order_by(RunArtifact.created_at, RunArtifact.id)
        )
    )
    dataset = (
        await db.get(DatasetVersion, run.dataset_version_id) if run.dataset_version_id else None
    )
    if sum(artifact.size_bytes for artifact in artifacts) > MAX_EXPORT_BYTES:
        raise APIError(
            409,
            "EXPORT_TOO_LARGE",
            "This run is too large to export in one file; download its artifacts one by one.",
        )
    names = _zip_names(stages, artifacts)
    missing = {
        artifact.id for artifact in artifacts if not await store.exists(artifact.storage_key)
    }
    bundle_seals = list(
        await db.scalars(
            select(ResearchBundleSeal)
            .join(ResearchSeal, ResearchSeal.id == ResearchBundleSeal.seal_id)
            .where(ResearchSeal.research_run_id == run.id)
            .order_by(ResearchBundleSeal.created_at, ResearchBundleSeal.id)
        )
    )
    metadata = build_metadata(run, stages, artifacts, names, missing, dataset, bundle_seals)
    # End the transaction now so a slow export does not hold a database connection.
    await db.commit()

    # The caller closes it.
    spool = await asyncio.to_thread(tempfile.SpooledTemporaryFile, max_size=SPOOL_MAX_BYTES)
    try:
        with zipfile.ZipFile(spool, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr(METADATA_NAME, json.dumps(metadata, ensure_ascii=False, indent=2))
            for artifact in artifacts:
                if artifact.id in missing:
                    continue
                with archive.open(names[artifact.id], "w", force_zip64=True) as entry:
                    async for chunk in store.open(artifact.storage_key):
                        await asyncio.to_thread(entry.write, chunk)
        size = spool.tell()
        spool.seek(0)
    except BaseException:
        spool.close()
        raise
    return spool, size
