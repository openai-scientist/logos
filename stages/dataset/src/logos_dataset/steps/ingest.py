"""``ingest``: read the uploaded file into a table and the metadata the file holds."""

from io import BytesIO

from logos_contract import PLATFORM_DATASET
from logos_engine import RunContext, StepError, StepResult

from logos_dataset.jsonsafe import to_jsonable
from logos_dataset.reading import read_dataset

TABLE = "table.parquet"
INGEST = "ingest.json"


def run(ctx: RunContext) -> StepResult:
    dataset = ctx.input(PLATFORM_DATASET)
    if dataset is None:
        raise StepError(
            "VALIDATION_ERROR",
            "This stage needs a dataset: start the run with a dataset version",
        )
    info = ctx.params.get("dataset") or {}
    loaded = read_dataset(
        dataset.path,
        info.get("original_filename") or dataset.path.name,
        ctx.settings.max_unpacked_bytes,
    )
    if info.get("dataset_version_id"):
        loaded.source = loaded.source.model_copy(
            update={"dataset_version_id": info["dataset_version_id"]}
        )
    buffer = BytesIO()
    loaded.frame.to_parquet(buffer)
    return StepResult(outputs={TABLE: buffer.getvalue(), INGEST: to_jsonable(loaded.to_report())})
