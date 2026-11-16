from datetime import datetime
from typing import Annotated, Any

from logos_contract import CapabilityManifest
from pydantic import BaseModel, Field, StringConstraints


class RunnerCreate(BaseModel):
    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=160)]


class RunnerItem(BaseModel):
    id: str
    name: str
    created_at: datetime
    last_seen_at: datetime | None
    online: bool
    revoked: bool
    capabilities: CapabilityManifest | None = None


class RunnerCreated(BaseModel):
    id: str
    name: str
    token: str
    created_at: datetime


class RunnerNodeItem(RunnerItem):
    """A runner with what a Local Node adds: its key, version and release state."""

    paired_node: bool
    node_version: str | None
    release_count: int
    pending_reviews: int
    # `signed_in`: a device a member signed in on and connected; `pairing_code` or `token` else.
    connection: str = "token"
    approval: str = "approved"
    owner_email: str | None = None


class LedgerHead(BaseModel):
    sequence: Annotated[int, Field(ge=0)]
    entry_hash: Annotated[str, StringConstraints(pattern=r"^(genesis|[0-9a-f]{64})$")]


class RunnerReleaseItem(BaseModel):
    release_id: str
    sequence: int
    entry_hash: str
    previous_hash: str
    job_id: str
    dataset_version_id: str
    snapshot_sha256: str
    result: dict[str, Any]
    received_at: datetime
    stale: bool = False
    superseded_by_version: int | None = None
    chain_gap: bool = False


class ReleaseAck(BaseModel):
    release_id: str
    entry_hash: str
    sequence: int


class RunnerIdentity(BaseModel):
    runner_id: str
    project_id: str
    project_name: str
    name: str
