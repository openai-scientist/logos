"""``ingest``: read the uploaded or imported file into a table and the metadata it holds."""

import tempfile
from pathlib import Path

from logos_contract import PLATFORM_DATASET
from logos_engine import RunContext, StepError, StepResult

from logos_dataset import local
from logos_dataset.jsonsafe import to_jsonable
from logos_dataset.reading import Loaded, read_dataset
from logos_dataset.steps import discover, fetch

TABLE = "table.parquet"
INGEST = "ingest.json"
LOCAL_PROFILE = "profile.json"  # a local dataset: the runner's profile of the file


def _read(ctx: RunContext) -> Loaded:
    """The uploaded file when the run has one, else the file ``fetch`` imported."""
    dataset = ctx.input(PLATFORM_DATASET)
    max_bytes = ctx.settings.max_unpacked_bytes
    if dataset is not None:
        info = ctx.params.get("dataset") or {}
        loaded = read_dataset(
            dataset.path, info.get("original_filename") or dataset.path.name, max_bytes
        )
    elif ctx.exists(fetch.STEP, fetch.DATASET):
        info = ctx.read_json(fetch.STEP, fetch.DATASET)
        data = ctx.read_bytes(fetch.STEP, info["file"])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / info["file"]
            path.write_bytes(data)
            loaded = read_dataset(path, info["original_filename"], max_bytes)
        loaded.source = loaded.source.model_copy(
            update={"license": info.get("license"), "citation": info.get("citation")}
        )
    else:
        raise StepError("VALIDATION_ERROR", discover.NEEDS_DATASET)
    if info.get("dataset_version_id"):
        loaded.source = loaded.source.model_copy(
            update={"dataset_version_id": info["dataset_version_id"]}
        )
    return loaded


def _run_local(ctx: RunContext) -> StepResult:
    """A file on the researcher's machine: a runner reads it; no table is stored."""
    result = local.profile(ctx)
    profile = result.profile
    assert profile is not None  # local.profile raises when the runner sent none
    report = profile.report.model_dump(mode="json")
    if version := local.dataset_info(ctx).get("dataset_version_id"):
        report["source"]["dataset_version_id"] = version
    return StepResult(
        outputs={
            INGEST: to_jsonable(report),
            LOCAL_PROFILE: to_jsonable(
                {
                    "n_rows": profile.n_rows,
                    "variables": [v.model_dump(mode="json") for v in profile.variables],
                    "split": profile.split.model_dump(mode="json"),
                    "disclosure": profile.disclosure,
                }
            ),
        }
    )


def run(ctx: RunContext) -> StepResult:
    if local.is_local(ctx):
        return _run_local(ctx)
    loaded = _read(ctx)
    try:
        table = loaded.frame.to_parquet()  # bytes: one copy of the parquet, no buffer around it
    except (ValueError, TypeError) as exc:  # pyarrow's ArrowInvalid and ArrowTypeError
        text = " ".join(str(exc).split())[:200]
        raise StepError(
            "VALIDATION_ERROR",
            f"The table in {loaded.source.filename} could not be stored: {text}. "
            "Check that each column holds one kind of value.",
        ) from None
    return StepResult(outputs={TABLE: table, INGEST: to_jsonable(loaded.to_report())})
