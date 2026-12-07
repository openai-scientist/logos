"""The study record: append-only. ``StudyRecord`` is the port; ``JsonlRecord`` keeps it as a
JSON Lines file on disk, with the raw bytes (layer 0) and the readable table (layer 1) stored
beside it by content, and ``MemoryRecord`` keeps it in memory. A line is never rewritten; a new
version of an object is a new entry."""

from __future__ import annotations

import io
import json
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Protocol

import pandas as pd

from logos_data.objects import KINDS, Stored

RECORD_FILE = "record.jsonl"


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


class JsonlRecord:
    def __init__(self, folder: str | Path) -> None:
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.path = self.folder / RECORD_FILE

    def append(self, item: Stored) -> Stored:
        with self.path.open("a", encoding="utf-8", newline="\n") as out:
            out.write(_line(item) + "\n")
        return item

    def items(self, kind: type[Stored] | None = None) -> Iterator[Stored]:
        if not self.path.exists():
            return
        with self.path.open(encoding="utf-8") as lines:
            for line in lines:
                item = _parsed(line, kind)
                if item is not None:
                    yield item

    def count(self, kind: type[Stored]) -> int:
        return sum(1 for _ in self.items(kind))

    def keep_raw(self, sha256: str, path: Path) -> None:
        raw = self.folder / "raw" / sha256
        if not raw.exists():
            raw.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, raw)

    def raw(self, sha256: str) -> bytes:
        return (self.folder / "raw" / sha256).read_bytes()

    def keep_tier1(self, version_id: str, frame: pd.DataFrame) -> pd.DataFrame:
        tier1 = self.folder / "tier1" / f"{version_id}.parquet"
        tier1.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(tier1, index=False)
        return pd.read_parquet(tier1)


class MemoryRecord:
    def __init__(self) -> None:
        self.lines: list[str] = []
        self.raws: dict[str, bytes] = {}
        self.tier1: dict[str, bytes] = {}

    def append(self, item: Stored) -> Stored:
        self.lines.append(_line(item))
        return item

    def items(self, kind: type[Stored] | None = None) -> Iterator[Stored]:
        for line in list(self.lines):
            item = _parsed(line, kind)
            if item is not None:
                yield item

    def count(self, kind: type[Stored]) -> int:
        return sum(1 for _ in self.items(kind))

    def keep_raw(self, sha256: str, path: Path) -> None:
        self.raws.setdefault(sha256, path.read_bytes())

    def raw(self, sha256: str) -> bytes:
        return self.raws[sha256]

    def keep_tier1(self, version_id: str, frame: pd.DataFrame) -> pd.DataFrame:
        buffer = io.BytesIO()
        frame.to_parquet(buffer, index=False)
        self.tier1[version_id] = buffer.getvalue()
        return pd.read_parquet(io.BytesIO(self.tier1[version_id]))
