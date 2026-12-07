from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field, field_validator

from management.connections.connectors.base import (
    Source,
)
from management.core.responses import ApiResponse, ResponseMeta


class DatasetVersionItem(BaseModel):
    id: str
    dataset_id: str
    version_number: int
    original_filename: str
    size_bytes: int
    sha256: str = Field(description="SHA-256 of the stored file, as lowercase hex.")
    row_count: int = Field(description="Data rows, not counting the header row.")
    column_names: list[str]
    source_type: Literal["upload", "connection", "public"]
    source: dict[str, Any] | None = Field(
        description=(
            "For a version read from a data connection: `connection_id`, `connection_name`, "
            "`connection_kind`, the `source` that was read and `fetched_at`. They describe "
            "the connection as it was then; it may have been renamed or deleted since. "
            "The `source` of a time series holds the whole form: the metric, the fields "
            "and tags, `start` and `end` in UTC, the bucket and the aggregate. "
            "For a public dataset: `source`, `record_id`, `doi`, `source_url`, `license`, "
            "`citation`, `file_url` and `imported_at`. Null for an upload. "
            "For an intake: its `identity_sha256`, `environment`, the `types` inferred for "
            "its columns, how many cells were kept as text (`unreadable_cells`, "
            "`unreadable_by_column`), the declared missing codes (`coded_missing`), and "
            "`reused_from` when another intake of the same bytes was reused. For a published "
            "version: its `identity_sha256`, `environment`, `recipe`, `outcome`, `purpose`, "
            "`workspace_id` and `revision`. Never a cell of data."
        )
    )
    kind: Literal["raw", "intake", "published"] = Field(
        description=(
            "`raw`: a file as received. `intake`: the raw file as a typed table with nothing "
            "lost (its parent is the raw file). `published`: a table the Platform "
            "built from its parent and a recipe and froze."
        )
    )
    parent_version_id: str | None = Field(description="The direct parent; null for `raw`.")
    status: Literal["active", "superseded", "withdrawn"]
    status_reason: str | None = Field(
        description="Why it was withdrawn, or which version superseded it."
    )
    recipe_sha256: str | None
    output_sha256: str | None = Field(description="Hash of the table; null for `raw`.")
    checks_version: str | None
    quality_label: dict[str, Any] | None = Field(
        description=(
            "A published version's label: `text`, `limitations` (each with `code` and "
            "`text`) and `claim_level` (`exploratory` or `confirmatory`)."
        )
    )
    storage: Literal["platform", "local"] = Field(
        description=(
            "`local`: the file stays on a runner's machine and the Platform has no copy; "
            "it cannot be downloaded or previewed (409 DATASET_IS_LOCAL)."
        )
    )
    disclosure: Literal["standard", "strict"] = Field(
        description=(
            "How much of a local file's summary may leave the runner. "
            "`standard` for a Platform file."
        )
    )
    runner_id: str | None = Field(description="The runner that holds a local file; else null.")
    created_by_user_id: str
    created_at: datetime


class DatasetItem(BaseModel):
    id: str
    project_id: str
    name: str
    description: str | None
    created_by_user_id: str
    created_at: datetime
    updated_at: datetime
    latest_version: DatasetVersionItem | None


class UploadResult(BaseModel):
    outcome: Literal["created_dataset", "created_version", "created_copy"] = Field(
        description=(
            "`created_version`: the name was taken and `data.same_name` is `version`, so the "
            "file became the next version of that dataset. `created_copy`: `same_name` is "
            "`copy`, so a new dataset was made under a free name such as `Scores (2)`."
        )
    )
    dataset_id: str
    version_id: str


class DatasetUploadMeta(ResponseMeta):
    upload: UploadResult


class DatasetUploadResponse(ApiResponse[DatasetItem]):
    meta: DatasetUploadMeta


class DatasetPreview(BaseModel):
    dataset_id: str
    version_id: str
    columns: list[str] = Field(description="In file order.")
    rows: list[list[str]] = Field(
        description="Each row has one string per column; an empty cell is an empty string."
    )
    truncated: bool = Field(description="True when the version has more rows than are shown.")
    masking_applied: bool = Field(
        description="True when `data.pii` and `data.mask` are both on and the rows were masked."
    )
    masked_cells: int = Field(description="Cells replaced by `[REDACTED]`.")
    detection_status: Literal["ready", "off"] = Field(
        description="`ready`: detection ran on these rows. `off`: no masking was asked for."
    )


class DatasetPatch(BaseModel):
    name: str | None = Field(default=None, min_length=2, max_length=160)
    description: str | None = Field(default=None, max_length=5000)

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str | None) -> str:
        if value is None:
            raise ValueError("name cannot be cleared")
        return _clean_name(value)


class ImportVersion(BaseModel, extra="forbid"):
    connection_id: UUID
    source: Source = Field(
        description=(
            "One table or view, one SELECT statement, or for a `prometheus` or `influxdb` "
            "connection one metric or measurement over a span of time."
        )
    )


class ImportDataset(ImportVersion):
    name: str = Field(min_length=2, max_length=160)
    description: str | None = Field(default=None, max_length=5000)

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        return _clean_name(value)


def _clean_name(value: str) -> str:
    value = value.strip()
    if len(value) < 2:
        raise ValueError("name must contain at least two non-space characters")
    return value
