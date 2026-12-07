"""What the runtime needs from the study, without depending on how the study is stored.

``Record`` is the append-only ledger, ``SealState`` says whether the seal is decided, and
``Disclosure`` makes a tool result safe to show the model. The in-memory record and seal here
serve tests and scripts; the study's own storage implements the same three methods.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class Record(Protocol):
    def append(self, obj: Mapping[str, Any]) -> None: ...


@runtime_checkable
class SealState(Protocol):
    def decided(self) -> bool: ...


@runtime_checkable
class Disclosure(Protocol):
    def check(self, payload: Any, *, allowed: frozenset[str] = frozenset()) -> Any:
        """The part of ``payload`` the model may see; raises ``Withheld`` when none of it may.
        ``allowed`` are the strings it may hold besides the check's own fixed words."""
        ...


class Withheld(Exception):  # noqa: N818 - it names what happened to the result
    """A tool result that must not reach the model; ``reason`` says why, without its content."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass
class MemoryRecord:
    entries: list[dict[str, Any]] = field(default_factory=list)

    def append(self, obj: Mapping[str, Any]) -> None:
        self.entries.append(dict(obj))

    def of_kind(self, kind: str) -> list[dict[str, Any]]:
        return [e for e in self.entries if e.get("kind") == kind]


@dataclass
class MemorySeal:
    is_decided: bool = False

    def decided(self) -> bool:
        return self.is_decided

    def decide(self) -> None:
        self.is_decided = True
