"""The SHA-256 of a file, read in chunks: what a job checks the file it reads against."""

from __future__ import annotations

import hashlib
from pathlib import Path

_HASH_CHUNK = 1024 * 1024


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_HASH_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()
