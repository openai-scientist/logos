"""Exploration notes: a researcher asks a question about the table of a run, and the explorer
service answers it over the exploration rows alone.

The Platform holds the file of a Platform-stored dataset version. It reads the table as the
pipeline does (the stored file, the snapshot's cleaning recipe) and labels every row with the same
``logos_tables.split`` call, the same seed and the same fractions, so the exploration rows here are
the ones the pipeline calls exploration. Confirmation and reserve rows are never sent. The model
reaches its provider through the gateway on a short-lived lease, which no note, event or log keeps.
"""

import asyncio
import json
import logging
import tempfile
from pathlib import Path
from typing import Any
from uuid import UUID

import httpx
import numpy as np
import pandas as pd
from logos_contract import TableRecipe
from logos_contract.handoff import HANDOFF_SCHEMAS, DatasetSnapshot
from logos_contract.runs import ExplorationNoteInput
from logos_tables.masks import as_missing
from logos_tables.ops import cleaned, stored
from logos_tables.reading import read_dataset
from logos_tables.recipe import kept_words
from logos_tables.split import EXPLORATION, mask_digest, snapshot_labels
from sqlalchemy import select

from management.core.errors import APIError
from management.datasets.models import DatasetVersion
from management.research.model_gateway import (
    EXPLORE_ROLE,
    gateway_base,
    lease_exploration,
    revoke_lease,
)
from management.research.model_profiles import role_config
from management.research.models import ExplorationNote, StageRun
from management.research.seal import latest_artifact

logger = logging.getLogger("management.explorations")

DATASET_ENGINE_KEY = "dataset"
#: The recipe's checks keep only these keys, as the stage that applies the recipe reads them.
_CHECK_KEYS = ("id", "kind", "columns", "params", "source_mark")
TABLE_NAME = "exploration"


def _recipe(snapshot: DatasetSnapshot) -> TableRecipe | None:
    steps = list(snapshot.cleaning_recipe.get("steps") or [])
    if not steps:
        return None
    checks = [
        {k: c[k] for k in _CHECK_KEYS if k in c} for c in snapshot.data_checks if "origin" in c
    ]
    return TableRecipe(steps=steps, checks=checks)


def _primary_sha256(snapshot: DatasetSnapshot) -> str:
    wanted = snapshot.source_roles.get("primary")
    for source in snapshot.sources:
        if source.get("id") == wanted or (wanted is None and source.get("role") == "primary"):
            return str(source["sha256"])
    raise ValueError("the snapshot names no primary source")


def exploration_rows(
    path: Path, filename: str, snapshot: DatasetSnapshot
) -> tuple[pd.DataFrame, np.ndarray]:
    """The primary table as the pipeline reads it, and the part label of every row of it."""
    recipe = _recipe(snapshot)
    kept = kept_words(recipe.steps) if recipe is not None else None
    frame = as_missing(stored(read_dataset(path, filename).frame), kept)
    if recipe is not None:
        frame = cleaned(frame, recipe)
    labels = snapshot_labels(frame, snapshot.split, _primary_sha256(snapshot))
    return _typed(frame[labels == EXPLORATION].reset_index(drop=True)), labels


def _typed(part: pd.DataFrame) -> pd.DataFrame:
    """The part with each column of numbers as numbers: the table is read as text, and a question
    about means needs numbers. A column with any cell that is not a number stays text."""
    out = part.copy()
    for column in out.columns:
        numbers = pd.to_numeric(out[column], errors="coerce")
        if numbers.notna().sum() == out[column].notna().sum():
            out[column] = numbers
    return out


def _read(path: Path, filename: str, snapshot: DatasetSnapshot):
    rows, labels = exploration_rows(path, filename, snapshot)
    return json.loads(rows.to_json(orient="records", date_format="iso")), mask_digest(labels)


async def _snapshot(db, app_state, run) -> DatasetSnapshot:
    stage = await db.scalar(
        select(StageRun)
        .where(
            StageRun.research_run_id == run.id,
            StageRun.engine_key == DATASET_ENGINE_KEY,
            StageRun.status == "ACCEPTED",
        )
        .order_by(StageRun.iteration.desc(), StageRun.created_at.desc())
        .limit(1)
    )
    artifact = (
        await latest_artifact(db, stage, HANDOFF_SCHEMAS[DatasetSnapshot])
        if stage is not None
        else None
    )
    if artifact is None:
        raise APIError(
            409,
            "SPLIT_NOT_DECIDED",
            "The dataset stage has not been accepted, so the rows are not split yet.",
        )
    body = b"".join([chunk async for chunk in app_state.file_store.open(artifact.storage_key)])
    try:
        snapshot = DatasetSnapshot.model_validate_json(body)
    except ValueError:
        raise APIError(
            409, "SNAPSHOT_UNREADABLE", "The accepted dataset snapshot cannot be read."
        ) from None
    if not snapshot.split.get("fractions"):
        raise APIError(409, "SPLIT_NOT_DECIDED", "The dataset snapshot records no split.")
    return snapshot


async def checked(db, app_state, run) -> tuple[DatasetVersion, DatasetSnapshot]:
    """The run's Platform-held dataset version and its accepted snapshot with a decided split.

    409 when the run has no Platform-held dataset or no accepted split; the file of a local
    dataset never reaches the Platform."""
    if run.dataset_version_id is None:
        raise APIError(409, "NO_DATASET", "This run has no dataset.")
    version = await db.get(DatasetVersion, run.dataset_version_id)
    if version is None or version.storage != "platform" or version.storage_key is None:
        raise APIError(
            409, "DATASET_IS_LOCAL", "The file of this dataset stays on the researcher's machine."
        )
    return version, await _snapshot(db, app_state, run)


async def explorable(db, app_state, run) -> bool:
    """Whether the exploration rows can be asked for now: the precondition `exploration_part`
    applies, so an option offered on it is an option the Platform accepts."""
    try:
        await checked(db, app_state, run)
    except APIError:
        return False
    return True


async def exploration_part(db, app_state, run) -> tuple[list[dict[str, Any]], str]:
    """The exploration rows of the run's table as records, and the digest of the split's labels.

    409 under the conditions of `checked`, and when the split keeps no exploration rows."""
    version, snapshot = await checked(db, app_state, run)
    name = Path(version.original_filename).name or "data.csv"
    with tempfile.TemporaryDirectory(prefix="exploration_") as root:
        path = Path(root) / name
        with path.open("wb") as out:
            async for chunk in app_state.file_store.open(version.storage_key):
                out.write(chunk)
        try:
            rows, digest = await asyncio.to_thread(_read, path, name, snapshot)
        except Exception as exc:  # noqa: BLE001 - the message of a table error may quote a cell
            logger.warning("exploration rows unavailable: %s", type(exc).__name__)
            raise APIError(
                409, "EXPLORATION_ROWS_UNAVAILABLE", "The exploration rows could not be read."
            ) from None
    if not rows:
        raise APIError(409, "NO_EXPLORATION_ROWS", "The split keeps no exploration rows.")
    return rows, digest


#: The most notes, and rows of each, the hypothesis stage is sent.
NOTES_SENT = 20
NOTE_ROWS_SENT = 20


async def notes_for_stage(db, run) -> list[ExplorationNoteInput]:
    """The answered notes of the run (status ok), newest last, for the hypothesis stage."""
    found = await db.scalars(
        select(ExplorationNote)
        .where(ExplorationNote.research_run_id == run.id, ExplorationNote.status == "ok")
        .order_by(ExplorationNote.created_at.desc())
        .limit(NOTES_SENT)
    )
    return [
        ExplorationNoteInput(
            question=n.question,
            code=n.code,
            columns=list(n.columns or []),
            rows=list(n.rows or [])[:NOTE_ROWS_SENT],
            split_digest=n.split_digest,
        )
        for n in reversed(list(found))
    ]


def _error_note(run_id: UUID, user_id: UUID, question: str, digest: str, message: str):
    return ExplorationNote(
        research_run_id=run_id,
        question=question,
        split_digest=digest,
        status="error",
        message=message[:300],
        created_by=user_id,
    )


async def ask(db, app_state, run, user_id: UUID, question: str) -> ExplorationNote:
    """Answer ``question`` over the exploration rows and keep the answer as a note. An explorer
    that fails or times out gives a note with status "error", not an exception."""
    settings = app_state.settings
    if not settings.explorer_url or not settings.model_gateway_enabled:
        raise APIError(503, "EXPLORER_OFF", "Exploration is not available on this server.")
    rows, digest = await exploration_part(db, app_state, run)
    stage = await db.scalar(
        select(StageRun)
        .where(StageRun.research_run_id == run.id)
        .order_by(StageRun.created_at.desc())
        .limit(1)
    )
    model = (await role_config(db, app_state.secret_box, "stage")).model
    token = await lease_exploration(db, settings, run, stage)
    run_id = run.id
    # Release the transaction: the explorer may take minutes.
    await db.commit()
    request = {
        "table": rows,
        "table_name": TABLE_NAME,
        "question": question,
        "gateway_base": f"{gateway_base(settings)}/{EXPLORE_ROLE}",
        "lease": token,
        "model": model,
    }
    answer: dict[str, Any] | None = None
    message = "The explorer could not be reached."
    transport = getattr(app_state, "explorer_transport", None)
    try:
        async with httpx.AsyncClient(
            timeout=settings.explorer_timeout_seconds, transport=transport
        ) as client:
            url = f"{settings.explorer_url.rstrip('/')}/explore"
            response = await client.post(url, json=request)
        body = response.json() if response.is_success else None
        if isinstance(body, dict):
            answer = body
        else:
            message = f"The explorer answered with status {response.status_code}."
    except httpx.TimeoutException:
        message = "The exploration timed out."
    except (httpx.HTTPError, ValueError) as exc:
        logger.warning("explorer call failed: %s", type(exc).__name__)
    finally:
        await revoke_lease(db, token, "exploration_done")
    if answer is not None and answer.get("status") == "ok":
        shown = list(answer.get("rows") or [])[:200]
        note = ExplorationNote(
            research_run_id=run_id,
            question=question,
            code=answer.get("code"),
            rows=shown,
            row_count=answer.get("row_count"),
            columns=answer.get("columns") or (list(shown[0]) if shown else []),
            chart=answer.get("chart"),
            refined_goal=answer.get("refined_goal"),
            split_digest=digest,
            df_version=answer.get("df_version"),
            status="ok",
            created_by=user_id,
        )
    else:
        said = str((answer or {}).get("message") or message).replace(token, "[lease]")
        note = _error_note(run_id, user_id, question, digest, said)
    db.add(note)
    await db.flush()
    return note
