"""One bank release as the writing stage reads it: every collection by name, its aliases, and the
lookups the queries share. Mirrors the bank's ``BankData`` and ``contract.ts`` helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

#: The bank's ordinal scales (``schemas/common.ts``), weakest or lowest first.
STRENGTHS = ("str.s0", "str.s1", "str.s2", "str.s3", "str.s4")
EVIDENCE_LEVELS = ("evl.e0", "evl.e1", "evl.e2", "evl.e3", "evl.e4", "evl.e5")
CLAIM_TYPE_CODES = (
    "descriptive",
    "comparative",
    "correlational",
    "causal",
    "mechanistic",
    "predictive",
    "methodological",
    "generalisation",
    "novelty",
    "null",
    "theoretical",
    "recommendation",
)
#: Entry status rank; a deprecated entry meets no status (``contract.ts`` ``meetsStatus``).
STATUS_RANK = {"draft": 0, "reviewed": 1, "approved": 2, "deprecated": -1}
#: Lookups once named by a bare code, and their id prefix (``contract.ts`` ``LEGACY_CODES``).
LEGACY_CODES: dict[str, tuple[str, tuple[str, ...]]] = {
    "claim-types": ("ct", CLAIM_TYPE_CODES),
    "strength-levels": ("str", tuple(s.split(".")[1].upper() for s in STRENGTHS)),
    "evidence-levels": ("evl", tuple(e.split(".")[1].upper() for e in EVIDENCE_LEVELS)),
}


class BankQueryError(ValueError):
    """A query the bank's code would refuse (``QueryError``): an unknown id or a bad combination."""

    def __init__(self, code: str, field_name: str, value: str, message: str) -> None:
        super().__init__(message)
        self.code, self.field, self.value = code, field_name, value


def meets_status(status: str, min_status: str = "draft") -> bool:
    if status == "deprecated":
        return False
    return STATUS_RANK.get(status, -1) >= STATUS_RANK[min_status]


def strength_rank(strength: str) -> int:
    return STRENGTHS.index(strength)


def weakest(strengths: list[str]) -> str | None:
    return min(strengths, key=strength_rank) if strengths else None


def shift_evidence(base: str, net: int, max_net_shift: int) -> str:
    bounded = max(-max_net_shift, min(max_net_shift, net))
    position = max(0, min(len(EVIDENCE_LEVELS) - 1, EVIDENCE_LEVELS.index(base) + bounded))
    return EVIDENCE_LEVELS[position]


@dataclass(slots=True)
class Bank:
    """The collections of one release, merged as the bank's logos routes serve them: the snapshot,
    then the blueprint's full entries, then the library."""

    release: str
    content_hash: str
    collections: dict[str, list[dict[str, Any]]]
    aliases: dict[str, str] = field(default_factory=dict)
    _by_id: dict[str, dict[str, dict[str, Any]]] = field(default_factory=dict)

    @classmethod
    def from_release(cls, doc: dict[str, Any]) -> Bank:
        parts: dict[str, list[dict[str, Any]]] = {}
        for part in ("collections", "blueprint", "library"):
            parts.update(doc.get(part) or {})
        return cls(doc["release"], doc["contentHash"], parts, dict(doc.get("aliases") or {}))

    @classmethod
    def from_frame(cls, frame: Any) -> Bank:
        """The bank of a run's snapshot (``WritingBankFrame``)."""
        return cls(
            frame.release.release,
            frame.release.content_hash,
            {k: list(v) for k, v in frame.collections.items()},
            dict(frame.aliases),
        )

    def entries(self, collection: str) -> list[dict[str, Any]]:
        return self.collections.get(collection, [])

    def get(self, collection: str, entry_id: str) -> dict[str, Any] | None:
        index = self._by_id.get(collection)
        if index is None:
            index = {e["id"]: e for e in self.entries(collection) if isinstance(e.get("id"), str)}
            self._by_id[collection] = index
        return index.get(entry_id)

    def resolve(self, collection: str, field_name: str, value: str, resolved: list[dict]) -> str:
        """The id ``value`` names in ``collection``, through a former bare code or an alias; raises
        on an id the release does not hold (``contract.ts`` ``resolveId``)."""
        legacy = LEGACY_CODES.get(collection)
        if legacy and value in legacy[1]:
            entry_id = f"{legacy[0]}.{value.lower()}"
        else:
            entry_id = self.aliases.get(value, value)
        if self.get(collection, entry_id) is None:
            raise BankQueryError("unknown_id", field_name, value, f"Unknown {field_name}: {value}")
        resolved.append(
            {"field": field_name, "id": entry_id}
            if entry_id == value
            else {"field": field_name, "id": entry_id, "resolvedFrom": value}
        )
        return entry_id
