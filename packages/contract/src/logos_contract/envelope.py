"""The envelope: confirmatory results the Platform holds until the engine asks to unseal them."""

import hashlib
import json
import math
from typing import Any, Literal, Self

from pydantic import Field, model_validator

from .base import ContractModel

__all__ = [
    "CommitRecord",
    "EnvelopeEntry",
    "EnvelopeReceipt",
    "UnsealRequest",
    "UnsealResult",
    "result_sha256",
]


def as_sent(value: Any) -> Any:
    """``value`` as JSON carries it: a number that is not finite (NaN, infinity) becomes null,
    as pydantic writes it, so a digest taken before sending is the one taken after receiving."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: as_sent(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [as_sent(item) for item in value]
    return value


def result_sha256(result: dict[str, Any]) -> str:
    """SHA-256 of the canonical JSON of a result (sorted keys, no spaces), as it is sent."""
    canonical = json.dumps(as_sent(result), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


class EnvelopeEntry(ContractModel):
    """One program result the engine posts: a confirmatory main program or a robustness check."""

    lock_id: str
    spec_hash: str
    entry_id: str
    kind: Literal["confirmatory", "robustness", "commit"]
    job_id: str
    #: UTC, ``%Y-%m-%dT%H:%M:%S.%fZ``.
    finished_at: str
    result: dict[str, Any]
    result_sha256: str

    @model_validator(mode="after")
    def check_digest(self) -> Self:
        if self.result_sha256 != result_sha256(self.result):
            raise ValueError("result_sha256 does not match the result")
        return self


class CommitRecord(ContractModel):
    """The ``result`` of a ``commit`` entry: the node the researcher's run commits to and the
    SHA-256 of its code. It holds no number. A confirm bundle runs only this code."""

    node_id: str
    code_sha256: str
    #: The digest of what the code is handed (``input_digest`` of its bundle ask). A confirm bundle
    #: runs only with the input this names; a commit without it is code of the stored columns.
    input_sha256: str | None = Field(default=None, exclude_if=lambda value: value is None)


class EnvelopeReceipt(ContractModel):
    entry_id: str
    #: The Platform's own clock, UTC.
    received_at: str


class UnsealRequest(ContractModel):
    lock_id: str
    spec_hash: str
    entry_ids: list[str]
    approved_by: Literal["auto", "user"]
    #: The question gate the researcher answered to approve this unseal. The Platform releases
    #: nothing for ``approved_by="user"`` unless the run holds that gate, answered by a person
    #: with the approving option.
    approval_gate_id: str | None = None
    #: Contract item key -> state.
    contract_status: dict[str, str]


class UnsealResult(ContractModel):
    lock_id: str
    unsealed_at: str
    #: Receipt time of the last confirmatory entry, by the Platform's clock.
    last_confirmatory_at: str
    approved_by: Literal["auto", "user"]
    entries: list[EnvelopeEntry]
