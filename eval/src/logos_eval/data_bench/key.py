"""Where the frozen keys of the Dataset bench live, and the check that they are the frozen ones.

``eval/data_bench/FROZEN.md`` names one sha256 per artifact, written by ``run.freeze``. A bench
that reads an artifact whose hash differs stops: a key changed after a run is a new series."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from logos_eval import tables

KEY_DIR = tables.ROOT / "eval" / "data_bench"
FROZEN = KEY_DIR / "FROZEN.md"
ANSWERS = KEY_DIR / "answers.mvp.json"
PLANTED = KEY_DIR / "planted" / "answers.json"
#: the raw files of the 31-item key, in the layout the key names them by
RAW = tables.CACHE / "data_bench" / "raw"
#: an earlier cache that holds the same raw files
OLD_RAW = tables.CACHE / "s1" / "raw"


class BenchError(Exception):
    """The bench cannot run honestly: a key or a data file is not the frozen one."""


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def digest(value: Any) -> str:
    """The sha256 of a JSON value, independent of key order."""
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode())


def frozen(name: str, path: Path = FROZEN) -> str:
    """The sha256 ``FROZEN.md`` names for ``name``."""
    found = re.search(
        rf"^- {re.escape(name)}: sha256 `([0-9a-f]{{64}})`", path.read_text("utf-8"), re.M
    )
    if not found:
        raise BenchError(f"{path} names no sha256 for {name}")
    return found[1]


def load(path: Path, name: str, frozen_md: Path = FROZEN) -> dict[str, Any]:
    """A key file, only when its bytes are the frozen ones."""
    data = path.read_bytes()
    found, named = sha256(data), frozen(name, frozen_md)
    if found != named:
        raise BenchError(f"{path} has sha256 {found}; FROZEN.md froze {named}")
    return json.loads(data)
