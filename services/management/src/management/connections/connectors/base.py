from contextlib import AbstractAsyncContextManager
from datetime import UTC, datetime
from typing import Annotated, Literal, Protocol, Self

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    model_validator,
)

from management.connections.connectors.errors import REASON_MESSAGES, ConnectorError
from management.connections.connectors.types import Column, RowStream, TableRef

# The failure vocabulary and the row shapes are the connector core's: a node reads the same
# sources and has to name the same failures. Re-exported here because this module is what the
# Platform's own code is written against.
__all__ = [
    "REASON_MESSAGES",
    "TIME_SERIES_KINDS",
    "Aggregate",
    "AnySource",
    "Bucket",
    "Column",
    "Connector",
    "ConnectorError",
    "FieldNames",
    "FormBucket",
    "Identifier",
    "Moment",
    "QuerySource",
    "RowStream",
    "Source",
    "TableRef",
    "TableSource",
    "TagNames",
    "TimeSeriesForm",
    "TimeSeriesSource",
    "check_series_names",
    "ensure_source_supported",
]

# A NUL byte is not valid in a PostgreSQL parameter and would make the driver raise.
Identifier = Annotated[str, StringConstraints(min_length=1, max_length=255, pattern=r"^[^\x00]+$")]


class TableSource(BaseModel):
    """Every row and column of one table or view."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    type: Literal["table"]
    schema_name: Identifier = Field(alias="schema")
    name: Identifier


class QuerySource(BaseModel, extra="forbid"):
    """The result of one SELECT statement."""

    type: Literal["query"]
    sql: Annotated[
        str,
        StringConstraints(
            strip_whitespace=True, min_length=1, max_length=20_000, pattern=r"^[^\x00]+$"
        ),
    ]


# The buckets a form can choose.
FormBucket = Literal["1m", "5m", "15m", "1h", "6h", "1d", "1w"]
# The buckets a connector reads: those, and the finer one a live view of the last minutes has.
Bucket = Literal["15s", "1m", "5m", "15m", "1h", "6h", "1d", "1w"]
# `increase` is in the list for every kind; a connector that cannot compute it refuses it.
Aggregate = Literal["mean", "sum", "min", "max", "count", "increase"]


def _in_utc(moment: datetime) -> datetime:
    try:
        return moment.astimezone(UTC)
    except OverflowError:
        # The first or last day there is, in a zone that puts it past the end in UTC.
        raise ValueError("the time is out of range") from None


# Kept in UTC, so what is stored and audited does not depend on the zone it was sent in.
Moment = Annotated[AwareDatetime, AfterValidator(_in_utc)]


# The values to read, where a measurement has several; each becomes a column.
FieldNames = Annotated[list[Identifier], Field(max_length=20)]
# The labels that tell one series from another; each becomes a column.
TagNames = Annotated[list[Identifier], Field(max_length=10)]


def check_series_names(fields: list[str], tags: list[str]) -> None:
    """Raise ValueError unless the fields and tags can each be a column beside `time`."""
    names = fields + tags
    if len(set(names)) != len(names):
        raise ValueError("fields and tags must not repeat a name")
    if "time" in names:
        raise ValueError("time is the column of the timestamps and cannot be asked for")


class TimeSeriesSource(BaseModel, extra="forbid"):
    """The points of one metric or measurement over a span of time, as a connector reads it.

    Nothing here is query text: a connector turns the names into its own language, quoting
    or checking each one.
    """

    type: Literal["timeseries"]
    name: Identifier
    fields: FieldNames = Field(default_factory=list)
    tags: TagNames = Field(default_factory=list)
    start: Moment
    end: Moment
    # Without a bucket the points are read as they were written.
    bucket: Bucket | None = None
    aggregate: Aggregate | None = None

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.start >= self.end:
            raise ValueError("start must be before end")
        if (self.bucket is None) != (self.aggregate is None):
            raise ValueError("bucket and aggregate are given together or not at all")
        check_series_names(self.fields, self.tags)
        return self


class TimeSeriesForm(TimeSeriesSource):
    """The points of one metric or measurement over a span of time, chosen from a form."""

    bucket: FormBucket | None = None


AnySource = TableSource | QuerySource | TimeSeriesSource
# What a request can ask for.
Source = Annotated[TableSource | QuerySource | TimeSeriesForm, Field(discriminator="type")]

TIME_SERIES_KINDS = frozenset({"prometheus", "influxdb"})


def ensure_source_supported(kind: str, source: AnySource) -> None:
    """Refuse a source the kind of connection cannot read, before any connector sees it.

    A time series connection reads time series and nothing else, and no other kind reads
    them. A kind that reads tables but not queries says so itself.
    """
    if (kind in TIME_SERIES_KINDS) != isinstance(source, TimeSeriesSource):
        raise ConnectorError("unsupported_source")


class Connector(Protocol):
    """Every method opens its own connection, and raises ConnectorError when anything fails.

    None of them bounds its total time: the caller wraps the call in a deadline, and a
    cancelled call must leave no connection behind.
    """

    async def test(self) -> None:
        """Connect and run a trivial statement."""

    async def list_schemas(self) -> list[str]:
        """The schemas this database user can read from, by name."""

    async def list_tables(self, schema: str, *, search: str | None, limit: int) -> list[TableRef]:
        """Tables and views of one schema, by name, optionally those whose name has `search`."""

    async def list_columns(self, schema: str, table: str) -> list[Column]:
        """The columns of one table in their order, read from metadata only."""

    def open_rows(
        self, source: AnySource, *, max_rows: int | None
    ) -> AbstractAsyncContextManager[RowStream]:
        """Read a source without writing to it, stopping after `max_rows` when given.

        The columns are known on entry; rows are fetched as they are iterated. Leaving the
        block closes the connection, however far the iteration got.
        """
