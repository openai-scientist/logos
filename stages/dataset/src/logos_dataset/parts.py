"""The part ledger: which part of a content's rows a seal fixed and who opened it, across every
project. A part is ``(content, part, row positions)``; the content is the raw file's sha256 or the
readable table's, so the same rows under another file name are the same part. The ledger only
grows, and a look at a part spends it whoever looked: once one project opened the confirmation
part, it confirms nothing for any project that shares the content. Parts are compared by their
rows, not by the digest of the whole split: two splits of one content that share rows share what
is spent, exactly those rows.

The rows of a part are found again from the seal; a seal that orders or groups by a column needs
the table it sealed (``frame``), checked against the seal's digest.

``PartLedger`` is the port; ``MemoryPartLedger`` and ``JsonlPartLedger`` keep it in memory and in
a JSON Lines file."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Literal, Protocol

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from logos_data.objects import Seal
from logos_dataset.seal import rows_digest, seal_mask

PartName = Literal["exploration", "confirmation"]
PartState = Literal["sealed", "opened"]


class PartEntry(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    raw_sha256: str
    tier1_sha256: str
    part: PartName
    rows_digest: str
    positions: tuple[int, ...]
    state: PartState
    project: str
    seal: str


class PartView(BaseModel):
    """A part as one project sees it: whether anyone opened rows of it, how many projects did,
    whether this project was one of them, and how many of its rows were opened."""

    model_config = ConfigDict(frozen=True)

    part: PartName
    rows_digest: str
    state: PartState
    opened_by_projects: int
    opened_here: bool
    projects_sharing: int
    rows_opened: int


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


def _positions(seal: Seal, part: PartName, frame: pd.DataFrame | None) -> tuple[int, ...]:
    """The row positions of ``part``, checked against the seal's digest."""
    if frame is None and seal.strata is not None:
        raise ValueError("a stratified seal is rebuilt from the table it sealed: give the table")
    table = frame if frame is not None else pd.DataFrame(index=range(seal.rows))
    confirm = seal_mask(table, seal)
    chosen = np.flatnonzero(confirm if part == "confirmation" else ~confirm)
    if rows_digest(chosen) != _digest(seal, part):
        raise ValueError(f"these are not the rows of the {part} part: give the table it sealed")
    return tuple(int(i) for i in chosen)


def _shared(entry: PartEntry, seal: Seal, part: PartName, rows: set[int]) -> set[int]:
    """The rows of ``part`` of ``seal`` that ``entry`` holds too."""
    content = entry.raw_sha256 == seal.raw_sha256 or entry.tier1_sha256 == seal.tier1_sha256
    if not content or entry.part != part:
        return set()
    return rows.intersection(entry.positions)


def _entry(
    seal: Seal, part: PartName, state: PartState, project: str, frame: pd.DataFrame | None
) -> PartEntry:
    return PartEntry(
        raw_sha256=seal.raw_sha256,
        tier1_sha256=seal.tier1_sha256,
        part=part,
        rows_digest=_digest(seal, part),
        positions=_positions(seal, part, frame),
        state=state,
        project=project,
        seal=seal.id,
    )


def seal_parts(
    ledger: PartLedger, seal: Seal, project: str, frame: pd.DataFrame | None = None
) -> None:
    """Write that ``project`` sealed both parts of ``seal`` (once per project)."""
    for part in ("exploration", "confirmation"):
        entry = _entry(seal, part, "sealed", project, frame)  # type: ignore[arg-type]
        if entry not in set(ledger.entries()):
            ledger.append(entry)


def open_part(
    ledger: PartLedger,
    seal: Seal,
    project: str,
    part: PartName,
    frame: pd.DataFrame | None = None,
) -> None:
    """Write that ``project`` read the rows of ``part``: from now on every project that shares
    the content sees those rows opened in the same part of its own split."""
    if seal.method == "none" and part == "confirmation":
        raise ValueError("a seal of method none keeps no confirmation part")
    entry = _entry(seal, part, "opened", project, frame)
    if entry not in set(ledger.entries()):
        ledger.append(entry)


def part_views(
    ledger: PartLedger, seal: Seal, project: str, frame: pd.DataFrame | None = None
) -> list[PartView]:
    """Both parts of ``seal`` as ``project`` sees them."""
    out: list[PartView] = []
    entries = list(ledger.entries())
    for part in ("exploration", "confirmation"):
        rows = set(_positions(seal, part, frame))  # type: ignore[arg-type]
        pairs = [(e, _shared(e, seal, part, rows)) for e in entries]  # type: ignore[arg-type]
        same = [(e, shared) for e, shared in pairs if shared]
        opened = {e.project for e, _ in same if e.state == "opened"}
        seen = set().union(*(shared for e, shared in same if e.state == "opened"))
        out.append(
            PartView(
                part=part,  # type: ignore[arg-type]
                rows_digest=_digest(seal, part),  # type: ignore[arg-type]
                state="opened" if opened else "sealed",
                opened_by_projects=len(opened),
                opened_here=project in opened,
                projects_sharing=len({e.project for e, _ in same}),
                rows_opened=len(seen),
            )
        )
    return out


def spent(ledger: PartLedger, seal: Seal, frame: pd.DataFrame | None = None) -> bool:
    """Whether any project opened rows of the confirmation part of ``seal``'s content."""
    rows = set(_positions(seal, "confirmation", frame))
    return any(
        e.state == "opened" and _shared(e, seal, "confirmation", rows) for e in ledger.entries()
    )
