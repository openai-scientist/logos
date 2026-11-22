"""What a local runner tells the Platform about a file that stays on the researcher's machine."""

from typing import Literal

from pydantic import ConfigDict, Field

from .artifacts.dataset import Disclosure
from .base import ContractModel
from .connectors import SnapshotManifest
from .jobs import JobKind

__all__ = [
    "CapabilityManifest",
    "NodeFamily",
    "LocalColumnEntry",
    "LocalDatasetRegistered",
    "LocalDatasetRegistration",
    "LocalDictionary",
]


class NodeFamily(ContractModel):
    """One computation family supported by a Local Node."""

    model_config = ConfigDict(extra="forbid")
    family: str = Field(pattern=r"^[a-z][a-z0-9_]{1,63}$")
    kind: JobKind
    op: str | None = None
    scopes: list[Literal["whole", "exploration", "confirmation", "reserve"]]
    max_calls: int = Field(1, ge=1, le=16)


class CapabilityManifest(ContractModel):
    """The computations and release floors a Local Node reports."""

    model_config = ConfigDict(extra="forbid")
    contract_version: Literal["1"] = "1"
    node_version: str = Field(max_length=64)
    families: list[NodeFamily] = Field(max_length=64)
    floors: dict[Literal["min_cell", "k_min"], int]
    isolation: Literal["appcontainer", "none"]
    runtime_pin_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")


class LocalColumnEntry(ContractModel):
    """What the researcher confirmed about one column. A column is named by its position alias
    (``v1``, ``v2``, ...); its real name is in ``column_names`` only when the researcher
    shared it."""

    model_config = ConfigDict(extra="forbid")
    alias: str = Field(pattern=r"^v[1-9][0-9]{0,3}$")
    kind: Literal["unknown", "continuous", "ordinal", "nominal", "binary", "identifier", "datetime"]
    role: Literal["unassigned", "outcome", "predictor", "covariate", "group", "exclude"]
    sensitivity: Literal["none", "personal", "special_category"]


class LocalDictionary(ContractModel):
    """The column dictionary a Local Node sends with a registration: fixed words only, no free
    text, so an agent can read the dataset's shape without any value of it."""

    model_config = ConfigDict(extra="forbid")
    unit_of_observation: Literal["unknown", "person", "visit", "event", "other"]
    columns: list[LocalColumnEntry] = Field(max_length=2000)


class LocalDatasetRegistration(ContractModel):
    name: str
    dataset_id: str | None = None  # None: a new dataset; else a new version of this one
    original_filename: str
    sha256: str
    size_bytes: int
    row_count: int
    column_names: list[str]
    disclosure: Disclosure
    # A signed-in Local Node device names the project it registers into; a runner token implies it.
    project_id: str | None = None
    # Sent only when the researcher described the columns; one entry per column, in order.
    dictionary: LocalDictionary | None = None
    # Provenance for a snapshot fetched on the Local Node. It contains no query text or data rows.
    manifest: SnapshotManifest | None = None


class LocalDatasetRegistered(ContractModel):
    dataset_id: str
    dataset_version_id: str
    version_number: int
