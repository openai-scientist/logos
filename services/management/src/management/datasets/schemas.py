from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field, field_validator, model_validator

from management.connections.connectors.base import (
    Source,
)
from management.core.responses import ApiResponse, ResponseMeta


class DatasetVersionItem(BaseModel):
    name_suggestion: dict | None = None
    id: str
    dataset_id: str
    version_number: int
    layout: Literal["file", "package"]
    resource_count: int = Field(description="Package resources, or 1 for a file version.")
    original_filename: str
    size_bytes: int
    sha256: str = Field(description="SHA-256 of the stored file, as lowercase hex.")
    row_count: int = Field(description="Data rows, not counting the header row.")
    column_names: list[str]
    data_bytes: int = Field(
        default=0,
        description=(
            "Bytes of the data: a file version's size, a package's resource files summed "
            "(`size_bytes` of a package is its descriptor's)."
        ),
    )
    table_columns: int = Field(
        default=0,
        description=(
            "Columns of the table studies read: a file's, or a package's combined table when it "
            "combines (`column_names` of a package are its primary resource's)."
        ),
    )
    source_type: Literal["upload", "connection", "public"]
    sheet: str = Field(
        default="",
        description=(
            "For an intake of a workbook, the sheet it is the table of: a workbook has one intake "
            "per sheet that reads as a table, none joined to another. Empty otherwise."
        ),
    )
    exceptions: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "What the original holds that a plain UTF-8 table would not, kept as found and never "
            "a reason to refuse it: `encoding` when the file is not UTF-8, `renamed_columns` "
            "(each positional name given to a missing or repeated header name, with the name "
            "the header gave), `short_rows` (how many rows hold fewer cells than the widest, read "
            "with the missing ones empty, and the first of them by 0-based position)."
        ),
    )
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
    kind: Literal["original", "intake", "published"] = Field(
        description=(
            "`original`: a file as received, byte for byte; it says nothing about whether the "
            "data was processed before it came. `intake`: the original file as a typed table "
            "with nothing lost (its parent is the original file). `published`: a table the "
            "Platform built from its parent and a recipe and froze."
        )
    )
    parent_version_id: str | None = Field(description="The direct parent; null for `original`.")
    status: Literal["active", "superseded", "withdrawn"]
    status_reason: str | None = Field(
        description="Why it was withdrawn, or which version superseded it."
    )
    recipe_sha256: str | None
    output_sha256: str | None = Field(description="Hash of the table; null for `original`.")
    checks_version: str | None
    quality_label: dict[str, Any] | None = Field(
        description=(
            "A published version's label: `text`, `limitations` (each with `code` and "
            "`text`) and `claim_level` (`exploratory` or `confirmatory`)."
        )
    )
    created_by_user_id: str
    created_at: datetime


class DatasetVersionRun(BaseModel):
    id: str
    status: str
    label: str | None = Field(
        description="The run's research question, as the run states it; may be null."
    )
    role: Literal["analysis", "validation"] = Field(
        description="`validation`: the run used the version as its validation file."
    )
    created_at: datetime


class DatasetVersionUsage(BaseModel):
    version_id: str
    run_count: int = Field(
        description="Runs that used this version as analysis or validation data."
    )
    runs: list[DatasetVersionRun] = Field(description="Newest first, at most 5.")


class ApprovalPerson(BaseModel):
    user_id: str
    display_name: str


class DatasetApproval(BaseModel):
    status: Literal["pending", "approved", "rejected"] = Field(
        description=(
            "`pending`: a member who is not a Project Manager added it, or a new version, and "
            "a Project Manager has not decided yet. Only `approved` data may start a run "
            "(409 DATASET_NOT_APPROVED); the project can still read and download it."
        )
    )
    decided_by: ApprovalPerson | None = Field(
        description="The Project Manager who decided, or who uploaded it; null while pending."
    )
    decided_at: datetime | None
    note: str | None = Field(description="The deciding manager's note, if they wrote one.")


class ApprovalDecision(BaseModel):
    decision: Literal["approve", "reject"]
    note: str | None = Field(default=None, max_length=1000)


class DatasetItem(BaseModel):
    display_name: str | None = None
    name_edited: bool = False
    id: str
    project_id: str
    name: str
    description: str | None
    created_by_user_id: str
    created_at: datetime
    updated_at: datetime
    approval: DatasetApproval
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
    resource: str | None = Field(
        default=None, description="Primary resource name for a package preview."
    )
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
    masking_available: bool = Field(
        default=False,
        description="True when `data.pii` and `data.mask` are both on, whether or not this answer "
        "applied them: `reveal=true` shows the original values to those who may read raw data.",
    )
    detection_status: Literal["ready", "off"] = Field(
        description="`ready`: detection ran on these rows. `off`: no masking was asked for."
    )
    classification_stored: bool = Field(
        default=False,
        description="True when a person's decisions on the dataset's columns were used for "
        "the columns they cover.",
    )


BULK_DATASET_LIMIT = 50


class BulkDatasetIds(BaseModel, extra="forbid"):
    dataset_ids: list[UUID] = Field(
        min_length=1,
        max_length=BULK_DATASET_LIMIT,
        description=f"The datasets to act on, at most {BULK_DATASET_LIMIT}. Repeats count once.",
    )

    @model_validator(mode="after")
    def drop_repeats(self) -> "BulkDatasetIds":
        self.dataset_ids = list(dict.fromkeys(self.dataset_ids))
        return self


class BulkDeletedItem(BaseModel):
    id: str
    name: str


class BulkFailedItem(BaseModel):
    id: str
    name: str | None = Field(description="Null when the dataset was not found in this project.")
    code: str = Field(
        description="NOT_FOUND, DATASET_OWNER_ONLY or DATASET_IN_USE: the same codes as a "
        "single delete."
    )
    message: str


class BulkDeleteResult(BaseModel):
    deleted: list[BulkDeletedItem]
    failed: list[BulkFailedItem]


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
