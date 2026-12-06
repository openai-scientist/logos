"""What a local runner tells the Platform about a file that stays on the researcher's machine."""

from .artifacts.dataset import Disclosure
from .base import ContractModel

__all__ = ["LocalDatasetRegistered", "LocalDatasetRegistration"]


class LocalDatasetRegistration(ContractModel):
    name: str
    dataset_id: str | None = None  # None: a new dataset; else a new version of this one
    original_filename: str
    sha256: str
    size_bytes: int
    row_count: int
    column_names: list[str]
    disclosure: Disclosure


class LocalDatasetRegistered(ContractModel):
    dataset_id: str
    dataset_version_id: str
    version_number: int
