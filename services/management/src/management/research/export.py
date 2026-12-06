"""Export a closed run as an RO-Crate (1.1) that follows the Workflow Run Crate profile.

The zip holds ``ro-crate-metadata.json`` and every run artifact. A failure before Execution also
holds a recovery manifest of the accepted handoffs. The input dataset is described by its
version id and sha256 only; its bytes are never copied.
"""

import asyncio
import hashlib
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
from management.research.models import ResearchRun, RunArtifact, StageRun
from management.research.package.common import (
    HYPOTHESES,
    LITERATURE,
    LOCK,
    PLAN,
    RECORDS,
    RESULT,
    SNAPSHOT,
    STORY,
)

ENDED_RUN_STATUSES = ("completed", "failed", "stopped")
MAX_EXPORT_BYTES = 1_073_741_824
RO_CRATE_CONTEXT = "https://w3id.org/ro/crate/1.1/context"
RO_CRATE_SPEC = "https://w3id.org/ro/crate/1.1"
WORKFLOW_RUN_PROFILE = "https://w3id.org/ro/wfrun/process/0.5"
METADATA_NAME = "ro-crate-metadata.json"
RECOVERY_NAME = "research-recovery.json"
RECOVERY_SCHEMA = "platform.research_recovery/v1"
RECOVERY_STAGE_BY_SCHEMA = {
    SNAPSHOT: "dataset",
    HYPOTHESES: "hypothesis",
    LITERATURE: "hypothesis",
    PLAN: "experiment_design",
    LOCK: "experiment_design",
}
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


def _recovery_manifest(
    run: ResearchRun,
    stages: list[StageRun],
    artifacts: list[RunArtifact],
    names: dict[Any, str],
    missing: set[Any],
) -> bytes | None:
    """Accepted upstream work when a terminal run has no confirmed Execution start."""
    execution = [stage for stage in stages if "execution" in (stage.stage_key, stage.engine_key)]
    execution_ids = {stage.id for stage in execution}
    if (
        not run_has_ended(run)
        or run.status == "completed"
        or run.current_stage_key not in {*RECOVERY_STAGE_BY_SCHEMA.values(), "execution"}
        or any(
            stage.engine_run_id is not None
            or stage.last_source_seq
            or stage.status in ("RUNNING", "COMPLETED", "ACCEPTED")
            for stage in execution
        )
        or any(
            artifact.stage_run_id in execution_ids
            and artifact.schema_id is not None
            and (
                artifact.schema_id.startswith("execution.")
                or artifact.schema_id in (RECORDS, RESULT, STORY)
            )
            for artifact in artifacts
        )
    ):
        return None
    accepted = {stage.id: stage for stage in stages if stage.status == "ACCEPTED"}
    candidates: list[tuple[RunArtifact, StageRun]] = []
    for artifact in artifacts:
        stage = accepted.get(artifact.stage_run_id)
        if (
            stage is not None
            and RECOVERY_STAGE_BY_SCHEMA.get(artifact.schema_id) == stage.stage_key
        ):
            candidates.append((artifact, stage))
    candidates.sort(
        key=lambda pair: (
            pair[1].iteration,
            pair[1].created_at,
            pair[0].version or 0,
            pair[0].created_at,
        )
    )
    newest = {artifact.schema_id: (artifact, stage) for artifact, stage in candidates}
    return json.dumps(
        {
            "schema": RECOVERY_SCHEMA,
            "run_id": str(run.id),
            "run_status": run.status,
            "stopped_at_stage": run.current_stage_key,
            "failure_message": run.failure_message,
            "execution_status": "start_unconfirmed" if execution else "not_started",
            "accepted_artifacts": [
                {
                    "artifact_id": str(artifact.id),
                    "stage": stage.stage_key,
                    "stage_run_id": str(stage.id),
                    "schema": artifact.schema_id,
                    "version": artifact.version,
                    "sha256": artifact.sha256,
                    "path": names[artifact.id],
                    "available": artifact.id not in missing,
                }
                for artifact, stage in newest.values()
            ],
        },
        ensure_ascii=False,
        indent=2,
    ).encode("utf-8")


def build_metadata(
    run: ResearchRun,
    stages: list[StageRun],
    artifacts: list[RunArtifact],
    names: dict[Any, str],
    missing: set[Any],
    dataset: DatasetVersion | None,
    recovery: bytes | None = None,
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
    if recovery is not None:
        files.append(
            {
                "@id": RECOVERY_NAME,
                "@type": "File",
                "name": "Research recovery manifest",
                "additionalType": RECOVERY_SCHEMA,
                "contentSize": len(recovery),
                "sha256": hashlib.sha256(recovery).hexdigest(),
                "encodingFormat": "application/json",
            }
        )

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
    recovery = _recovery_manifest(run, stages, artifacts, names, missing)
    metadata = build_metadata(run, stages, artifacts, names, missing, dataset, recovery)
    # End the transaction now so a slow export does not hold a database connection.
    await db.commit()

    # The caller closes it.
    spool = await asyncio.to_thread(tempfile.SpooledTemporaryFile, max_size=SPOOL_MAX_BYTES)
    try:
        with zipfile.ZipFile(spool, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr(METADATA_NAME, json.dumps(metadata, ensure_ascii=False, indent=2))
            if recovery is not None:
                archive.writestr(RECOVERY_NAME, recovery)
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
