"""The study record: append-only. ``StudyRecord`` is the port; ``MemoryRecord`` keeps it in
memory, with the raw bytes (layer 0) and the readable table (layer 1). A line is never rewritten;
a new version of an object is a new entry."""

from __future__ import annotations

import io
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Protocol

import pandas as pd

from logos_data.objects import KINDS, Stored


class StudyRecord(Protocol):
    def append(self, item: Stored) -> Stored: ...

    def items(self, kind: type[Stored] | None = None) -> Iterator[Stored]: ...

    def count(self, kind: type[Stored]) -> int: ...

    def keep_raw(self, sha256: str, path: Path) -> None:
        """Keep the file's bytes as layer 0, once; they are never changed."""

    def raw(self, sha256: str) -> bytes:
        """The bytes of layer 0 kept under ``sha256``."""
        ...

    def keep_tier1(self, version_id: str, frame: pd.DataFrame) -> pd.DataFrame:
        """Store layer 1 as parquet and return it read back."""
        ...


def _line(item: Stored) -> str:
    entry = {"type": type(item).__name__, "object": item.model_dump(mode="json")}
    return json.dumps(entry, sort_keys=True, ensure_ascii=False)


def _parsed(line: str, kind: type[Stored] | None) -> Stored | None:
    entry = json.loads(line)
    cls = KINDS[entry["type"]]
    return cls.model_validate(entry["object"]) if kind is None or cls is kind else None


class MemoryRecord:
    """The record in memory: each line as written, and the object it holds, parsed once (a line
    is never rewritten, so neither is its object). ``lines`` may be given whole; its objects are
    then parsed again, once, on the next read."""

    def __init__(self) -> None:
        self._lines: list[str] = []
        self._items: list[Stored] = []  # the objects of ``_lines[: len(_items)]``
        self.raws: dict[str, bytes] = {}
        self.tier1: dict[str, bytes] = {}

    @property
    def lines(self) -> list[str]:
        return self._lines

    @lines.setter
    def lines(self, lines: list[str]) -> None:
        self._lines = lines
        self._items = []

    def append(self, item: Stored) -> Stored:
        line = _line(item)
        self._parse()
        self._lines.append(line)
        self._items.append(_parsed(line, None))  # type: ignore[arg-type]
        return item

    def extend(self, lines: list[str]) -> None:
        """Lines written elsewhere, after the ones held."""
        self._parse()
        for line in lines:
            self._lines.append(line)
            self._items.append(_parsed(line, None))  # type: ignore[arg-type]

    def _parse(self) -> list[Stored]:
        """Every object, parsing only the lines not parsed yet."""
        held = len(self._items)
        if held < len(self._lines):
            self._items.extend(_parsed(line, None) for line in self._lines[held:])  # type: ignore[misc]
        return self._items

    def items(self, kind: type[Stored] | None = None) -> Iterator[Stored]:
        for item in list(self._parse()):
            if kind is None or type(item) is kind:
                yield item

    def count(self, kind: type[Stored]) -> int:
        return sum(1 for item in self._parse() if type(item) is kind)

    def keep_raw(self, sha256: str, path: Path) -> None:
        self.raws.setdefault(sha256, path.read_bytes())

    def raw(self, sha256: str) -> bytes:
        return self.raws[sha256]

    def keep_tier1(self, version_id: str, frame: pd.DataFrame) -> pd.DataFrame:
        buffer = io.BytesIO()
        frame.to_parquet(buffer, index=False)
        self.tier1[version_id] = buffer.getvalue()
        return pd.read_parquet(io.BytesIO(self.tier1[version_id]))
