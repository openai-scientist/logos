"""``fetch``: import the chosen public dataset through the Platform and keep its bytes.

The Platform downloads the file from an allowed host and stores it as the run's dataset; this step
downloads that copy so ``ingest`` reads exactly what the Platform holds. A run that starts with a
dataset skips this step and writes nothing.
"""

from __future__ import annotations

import re

from logos_contract import DatasetImport
from logos_contract.artifacts.discovery import Candidate
from logos_engine import RunContext, StepError, StepResult
from logos_engine.publish import PlatformClosed, PlatformError

from logos_dataset.jsonsafe import to_jsonable
from logos_dataset.local import has_dataset
from logos_dataset.steps import discover

STEP = "fetch"
DATASET = "dataset.json"
_UNSAFE = re.compile(r"[^A-Za-z0-9._-]")
_REFUSALS = {
    "IMPORT_HOST_NOT_ALLOWED": "The Platform does not download from this repository.",
    "DATASET_TOO_LARGE": "The file is too large for the Platform.",
    "IMPORT_DOWNLOAD_FAILED": "The Platform could not download the file.",
    "DATASET_FILE_TYPE_NOT_ALLOWED": "The Platform does not take this file type.",
}
_PICK_ANOTHER = "Pick another candidate or upload the file yourself."


def citation_of(candidate: Candidate) -> str | None:
    """Title, repository and DOI, written by code; None when the record has no DOI."""
    if not candidate.doi:
        return None
    doi = candidate.doi if candidate.doi.startswith("http") else f"https://doi.org/{candidate.doi}"
    return f"{candidate.title.rstrip('.')}. {candidate.repository}. {doi}"


def stored_name(filename: str) -> str:
    """The filename as an output name: the same extension, no character the store refuses."""
    name = _UNSAFE.sub("_", filename.replace("\\", "/").rsplit("/", 1)[-1]).replace("..", "_")
    if not name[:1].isalnum() or name in (DATASET, "manifest.json"):
        name = f"file_{name}"
    return name


def _chosen(ctx: RunContext) -> Candidate:
    candidates = discover.open_candidates(ctx)
    if ctx.exists(discover.STEP, discover.CHOICE):
        wanted = ctx.read_json(discover.STEP, discover.CHOICE).get("candidate_id")
        found = next((c for c in candidates if c.candidate_id == wanted), None)
        if found is not None:
            return found
    if not candidates:
        raise discover.no_dataset()
    first = candidates[0]
    ctx.assume(
        "Which public dataset should the run use?",
        [c.candidate_id for c in candidates],
        first.candidate_id,
        f"No researcher chose: the highest ranked open candidate is {first.candidate_id}, "
        f"{first.title} ({first.repository}, {first.license or 'license unknown'}).",
    )
    return first


def _refusal(exc: PlatformError) -> StepError | None:
    if exc.code in _REFUSALS:
        return StepError(exc.code, f"{_REFUSALS[exc.code]} {_PICK_ANOTHER}")
    if exc.code == "RUN_HAS_DATASET":
        return StepError(
            exc.code,
            "A dataset was attached to this run while the search ran. "
            "Start a new run with that dataset.",
        )
    return None


def run(ctx: RunContext) -> StepResult:
    if has_dataset(ctx):
        return StepResult()
    candidate = _chosen(ctx)
    assert candidate.file is not None  # an open candidate always has a file
    citation = citation_of(candidate)
    body = DatasetImport(
        source=candidate.source,
        record_id=candidate.record_id,
        doi=candidate.doi,
        file_url=candidate.file.url,
        filename=candidate.file.filename,
        title=candidate.title,
        license=candidate.license,
        citation=citation,
        source_url=candidate.source_url,
    )
    try:
        ref = ctx.import_dataset_blocking(body)
        data = ctx.download_blocking(ref)
    except PlatformClosed:
        raise
    except PlatformError as exc:
        refusal = _refusal(exc)
        if refusal is None:
            raise
        raise refusal from None
    name = stored_name(candidate.file.filename)
    return StepResult(
        outputs={
            name: data,
            DATASET: to_jsonable(
                {
                    "dataset_version_id": ref.artifact_id,
                    "original_filename": candidate.file.filename,
                    "file": name,
                    "license": candidate.license,
                    "citation": citation,
                    "source_url": candidate.source_url,
                }
            ),
        }
    )
