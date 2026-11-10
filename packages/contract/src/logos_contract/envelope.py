"""The envelope: confirmatory results the Platform holds until the engine asks to unseal them."""

import hashlib
import json
from typing import Any, Literal, Self

from pydantic import model_validator

from .base import ContractModel

__all__ = ["EnvelopeEntry", "EnvelopeReceipt", "UnsealRequest", "UnsealResult", "result_sha256"]


def result_sha256(result: dict[str, Any]) -> str:
    """SHA-256 of the canonical JSON of a result (sorted keys, no spaces)."""
    canonical = json.dumps(result, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


class EnvelopeEntry(ContractModel):
    """One program result the engine posts: a confirmatory main program or a robustness check."""

    lock_id: str
    spec_hash: str
    entry_id: str
    kind: Literal["confirmatory", "robustness"]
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


class EnvelopeReceipt(ContractModel):
    entry_id: str
    #: The Platform's own clock, UTC.
    received_at: str


class UnsealRequest(ContractModel):
    lock_id: str
    spec_hash: str
    entry_ids: list[str]
    approved_by: Literal["auto", "user"]
    #: Contract item key -> state.
    contract_status: dict[str, str]


class UnsealResult(ContractModel):
    lock_id: str
    unsealed_at: str
    #: Receipt time of the last confirmatory entry, by the Platform's clock.
    last_confirmatory_at: str
    approved_by: Literal["auto", "user"]
    entries: list[EnvelopeEntry]
