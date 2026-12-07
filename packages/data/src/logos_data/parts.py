"""The part ledger: which part of a content's rows a seal fixed and who opened it, across every
project. A part is ``(content, part, rows digest)``; the content is the raw file's sha256 or the
readable table's, so the same rows under another file name are the same part. The ledger only
grows, and a look at a part spends it whoever looked: once one project opened the confirmation
part, it confirms nothing for any project that shares the content.

``PartLedger`` is the port; ``MemoryPartLedger`` and ``JsonlPartLedger`` keep it in memory and in
a JSON Lines file."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict

from logos_data.objects import Seal

PartName = Literal["exploration", "confirmation"]
PartState = Literal["sealed", "opened"]


class PartEntry(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    raw_sha256: str
    tier1_sha256: str
    part: PartName
    rows_digest: str
    state: PartState
    project: str
    seal: str


class PartView(BaseModel):
    """A part as one project sees it: whether anyone opened it, how many projects did, and
    whether this project was one of them."""

    model_config = ConfigDict(frozen=True)

    part: PartName
    rows_digest: str
    state: PartState
    opened_by_projects: int
    opened_here: bool
    projects_sharing: int


class PartLedger(Protocol):
    def append(self, entry: PartEntry) -> None: ...

    def entries(self) -> Iterator[PartEntry]: ...


class MemoryPartLedger:
    def __init__(self) -> None:
        self.lines: list[str] = []

    def append(self, entry: PartEntry) -> None:
        self.lines.append(entry.model_dump_json())

    def entries(self) -> Iterator[PartEntry]:
        for line in list(self.lines):
            yield PartEntry.model_validate_json(line)


class JsonlPartLedger:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, entry: PartEntry) -> None:
        with self.path.open("a", encoding="utf-8", newline="\n") as out:
            out.write(json.dumps(entry.model_dump(mode="json"), sort_keys=True) + "\n")

    def entries(self) -> Iterator[PartEntry]:
        if not self.path.exists():
            return
        with self.path.open(encoding="utf-8") as lines:
            for line in lines:
                yield PartEntry.model_validate_json(line)


def _digest(seal: Seal, part: PartName) -> str:
    return seal.exploration_digest if part == "exploration" else seal.confirmation_digest


def _same_part(entry: PartEntry, seal: Seal, part: PartName) -> bool:
    content = entry.raw_sha256 == seal.raw_sha256 or entry.tier1_sha256 == seal.tier1_sha256
    return content and entry.part == part and entry.rows_digest == _digest(seal, part)


def _entry(seal: Seal, part: PartName, state: PartState, project: str) -> PartEntry:
    return PartEntry(
        raw_sha256=seal.raw_sha256,
        tier1_sha256=seal.tier1_sha256,
        part=part,
        rows_digest=_digest(seal, part),
        state=state,
        project=project,
        seal=seal.id,
    )


def seal_parts(ledger: PartLedger, seal: Seal, project: str) -> None:
    """Write that ``project`` sealed both parts of ``seal`` (once per project)."""
    for part in ("exploration", "confirmation"):
        entry = _entry(seal, part, "sealed", project)  # type: ignore[arg-type]
        if entry not in set(ledger.entries()):
            ledger.append(entry)


def open_part(ledger: PartLedger, seal: Seal, project: str, part: PartName) -> None:
    """Write that ``project`` read the rows of ``part``: from now on every project that shares
    the content sees the part opened."""
    if seal.method == "none" and part == "confirmation":
        raise ValueError("a seal of method none keeps no confirmation part")
    entry = _entry(seal, part, "opened", project)
    if entry not in set(ledger.entries()):
        ledger.append(entry)


def part_views(ledger: PartLedger, seal: Seal, project: str) -> list[PartView]:
    """Both parts of ``seal`` as ``project`` sees them."""
    out: list[PartView] = []
    entries = list(ledger.entries())
    for part in ("exploration", "confirmation"):
        same = [e for e in entries if _same_part(e, seal, part)]  # type: ignore[arg-type]
        opened = {e.project for e in same if e.state == "opened"}
        out.append(
            PartView(
                part=part,  # type: ignore[arg-type]
                rows_digest=_digest(seal, part),  # type: ignore[arg-type]
                state="opened" if opened else "sealed",
                opened_by_projects=len(opened),
                opened_here=project in opened,
                projects_sharing=len({e.project for e in same}),
            )
        )
    return out


def spent(ledger: PartLedger, seal: Seal) -> bool:
    """Whether any project opened the confirmation part of ``seal``'s content."""
    return any(
        _same_part(e, seal, "confirmation") and e.state == "opened" for e in ledger.entries()
    )
