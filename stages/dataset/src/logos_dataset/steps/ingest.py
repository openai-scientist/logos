"""``ingest``: read the uploaded file into a table and the metadata the file holds."""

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
