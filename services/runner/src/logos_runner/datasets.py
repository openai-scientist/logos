"""The datasets a local runner serves: version id -> where the file is, its digest and its level.

The list is a JSON file in the runner's home folder; the files themselves stay where they are."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

from logos_contract import Disclosure

FILENAME = "datasets.json"
_HASH_CHUNK = 1024 * 1024


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_HASH_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class LocalDataset:
    path: str  # absolute
    sha256: str
    disclosure: Disclosure


class DatasetList:
    def __init__(self, home: Path) -> None:
        self.file = home / FILENAME

    def load(self) -> dict[str, LocalDataset]:
        if not self.file.exists():
            return {}
        return {k: LocalDataset(**v) for k, v in json.loads(self.file.read_text("utf-8")).items()}

    def get(self, version_id: str) -> LocalDataset | None:
        return self.load().get(version_id)

    def add(self, version_id: str, dataset: LocalDataset) -> None:
        """Save the mapping in one step: a crash leaves the old list or the new one."""
        entries = self.load() | {version_id: dataset}
        self.file.parent.mkdir(parents=True, exist_ok=True)
        scratch = self.file.with_name(FILENAME + ".tmp")
        scratch.write_text(
            json.dumps({k: asdict(v) for k, v in entries.items()}, indent=2), "utf-8"
        )
        os.replace(scratch, self.file)
