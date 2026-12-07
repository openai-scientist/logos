"""The objects of the data core. Each has an identifier computed from its content, a version and the
identifiers of the objects it is based on, so the same file read with the same settings gives the
same identifiers and a finding traces back to the data version and the seal it read."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Status = Literal["error", "signal", "unknown"]
Part = Literal["all", "exploration"]
Method = Literal["none", "random", "tail_by_order", "by_time", "by_group"]


def digest(value: Any) -> str:
    """The sha256 of ``value`` written as canonical JSON."""
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class Stored(BaseModel):
    """What every object of the study record carries. ``id`` is set from the content (every field
    but ``id``), so two objects with the same content have the same identifier."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = ""
    version: int = 1
    based_on: list[str] = []

    def model_post_init(self, _context: Any) -> None:
        if not self.id:
            content = self.model_dump(mode="json", exclude={"id"})
            prefix = type(self).__name__.lower()
            object.__setattr__(self, "id", f"{prefix}-{digest(content)[:16]}")


class DatasetVersion(Stored):
    """Layer 0 (the raw bytes, by their sha256) read into layer 1 by one reader in one
    environment. The identifier depends on the raw bytes, the reader, its options and the
    environment, not on when it was read."""

    raw_sha256: str
    source: str
    license: str | None = None
    reader: str
    reader_options: dict[str, Any] = {}
    tier1_sha256: str
    environment: dict[str, str]
    rows: int
    columns: int


class Column(Stored):
    name: str
    storage_type: str
    role_suggested: str
    role_confirmed: str | None = None
    scale: str | None = None
    distinct: int | None = None  # not counted for the outcome before the seal
    missing: int
    missing_share: float
    value_labels: dict[str, str] = {}
    declared_missing: list[str] = []


class Finding(Stored):
    """What one check found. ``status`` stays ``unknown`` until someone classifies it as an error
    or a signal; ``part`` says which rows were read, ``reads_outcome`` whether the outcome's values
    were among them."""

    check: str
    check_version: str
    kind: str
    params: dict[str, Any] = {}
    seed: int | None = None
    columns: list[str] = []
    counts: dict[str, Any] = {}
    statistics: dict[str, Any] = {}
    status: Status = "unknown"
    part: Part = "all"
    reads_outcome: bool = False


class Constraint(Stored):
    """A rule the later stages must keep, with the findings it rests on in ``based_on``."""

    kind: str
    columns: list[str] = []
    value: Any = None


class Seal(Stored):
    """The decision of which rows stay aside for confirmation, fixed before any look at the
    outcome. The digests are of the sorted row positions of each part. ``columns``: the column
    that orders the rows (``tail_by_order``, optional; ``by_time``), or the columns whose values
    together name a group (``by_group``)."""

    method: Method
    fraction: float = Field(ge=0, lt=1)
    columns: list[str] = []
    # the content sealed: one seal per raw file and per readable table, whatever their name
    raw_sha256: str
    tier1_sha256: str
    seed: int
    rows: int
    exploration_rows: int
    confirmation_rows: int
    exploration_digest: str
    confirmation_digest: str
    label: Literal["confirmatory", "exploratory"]


class Look(Stored):
    """One read of the outcome's values: which check, which columns, which rows (by digest), how
    many comparisons it made. ``sequence`` numbers the looks of a record, so two equal reads are
    two looks."""

    check: str
    columns: list[str]
    seal: str
    rows_read: int
    rows_digest: str
    comparisons: int = Field(ge=1)
    sequence: int = Field(ge=0)


class Prediction(Stored):
    """What the researcher expects of the outcome before a chart of it is shown: the columns
    expected to beat the noise bar, and a note in their words. ``sequence`` numbers the
    predictions of a record, so two equal predictions are two."""

    seal: str
    columns: list[str]  # the columns the chart will show against the outcome
    expected: list[str] = []
    note: str = ""
    sequence: int = Field(ge=0)


class Lineup(Stored):
    """A chart of the outcome against one column shown among copies drawn with the outcome
    shuffled. Which panel is the real one is not stored: it follows from the look."""

    look: str
    column: str
    panels: int = Field(ge=2)


class LineupChoice(Stored):
    """The panel the researcher picked as the real one, and whether it was."""

    lineup: str
    chosen: int = Field(ge=0)
    real: int = Field(ge=0)
    found: bool


KINDS: dict[str, type[Stored]] = {
    cls.__name__: cls
    for cls in (
        DatasetVersion,
        Column,
        Finding,
        Constraint,
        Seal,
        Look,
        Prediction,
        Lineup,
        LineupChoice,
    )
}
