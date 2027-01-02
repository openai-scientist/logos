"""The seal: what was fixed before any confirmatory number was computed."""

from datetime import datetime

from .base import ContractModel

__all__ = ["Seal"]


class Seal(ContractModel):
    seal_id: str
    research_run_id: str
    plan_sha256: str
    spec_sha256: str
    case_version: int
    dataset_version_id: str
    snapshot_sha256: str
    card_sha256: str
    split_mask_sha256: str | None
    confirmatory: bool
    created_at: datetime
