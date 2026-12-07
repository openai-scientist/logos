"""What the runtime needs from the study, without depending on how the study is stored.

``Record`` is the append-only ledger, ``SealState`` says whether the seal is decided, and
``Disclosure`` makes a tool result safe to show the model. Their methods may be coroutines: the
runtime awaits what they return when it is awaitable. A record may also ``lookup`` an object of
the Study Record by id (its kind, version and ``based_on``); the runtime uses it to check the
evidence of a value change, and without it no evidence counts. The in-memory record and seal here
serve tests and scripts; the study's own storage implements the same methods.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class Record(Protocol):
    def append(self, obj: Mapping[str, Any]) -> Any: ...


@runtime_checkable
class SealState(Protocol):
    def decided(self) -> Any: ...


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


class Refused(Exception):  # noqa: N818 - it names what happened to the call
    """Raised by a tool that may not do what it was asked, such as reading outside its inputs;
    the call ends ``refused`` and the model gets ``reason``."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass
class MemoryRecord:
    entries: list[dict[str, Any]] = field(default_factory=list)
    objects: dict[str, dict[str, Any]] = field(default_factory=dict)

    def append(self, obj: Mapping[str, Any]) -> None:
        self.entries.append(dict(obj))

    def of_type(self, kind: str) -> list[dict[str, Any]]:
        return [e for e in self.entries if e.get("type") == kind]

    def put_object(
        self, object_id: str, kind: str, version: int, based_on: list[dict[str, Any]] = ()
    ) -> None:
        """An object of the Study Record, for ``lookup``; a later version replaces the earlier."""
        self.objects[object_id] = {
            "id": object_id,
            "kind": kind,
            "version": version,
            "based_on": [dict(ref) for ref in based_on],
        }

    def lookup(self, object_id: str) -> dict[str, Any] | None:
        return self.objects.get(object_id)


@dataclass
class MemorySeal:
    is_decided: bool = False

    def decided(self) -> bool:
        return self.is_decided

    def decide(self) -> None:
        self.is_decided = True
