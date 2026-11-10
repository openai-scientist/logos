"""A data source: the table read from one file and the facts that identify it."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Literal

import pandas as pd
from pydantic import BaseModel

from logos_dataset.reading import read_dataset

Role = Literal["primary", "enrichment", "validation", "replacement"]
Location = Literal["platform", "local"]
Origin = Literal["researcher", "public"]


class SourceInfo(BaseModel):
    id: str
    role: Role
    filename: str
    sha256: str
    rows: int
    columns: int
    licence: str | None = None
    location: Location = "local"
    dataset_version_id: str | None = None
    #: ``public``: found and imported by the run; it stays tentative until the researcher accepts
    #: the fitness verdict.
    origin: Origin = "researcher"
    tentative: bool = False
    citation: str | None = None
    source_url: str | None = None


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_source(
    path: Path,
    filename: str,
    source_id: str,
    role: Role,
    licence: str | None,
    max_bytes: int,
    location: Location = "local",
) -> tuple[pd.DataFrame, SourceInfo]:
    """Read ``path`` and describe it; the hash is that of the file bytes."""
    frame = read_dataset(path, filename, max_bytes).frame
    info = SourceInfo(
        id=source_id,
        role=role,
        filename=filename,
        sha256=file_sha256(path),
        rows=len(frame),
        columns=len(frame.columns),
        licence=licence,
        location=location,
    )
    return frame, info
