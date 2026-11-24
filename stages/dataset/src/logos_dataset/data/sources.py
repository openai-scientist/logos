"""A data source: the facts that identify one file."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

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
    doi: str | None = None


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()
