"""Layer 2 from layer 0 and a recipe, and the same in a new process.

``tier1`` reads the raw bytes kept in the study record back into layer 1 and checks its hash
against the data version. ``tier2`` applies a recipe to it. ``rebuild_elsewhere`` does both in a
fresh Python process that receives only the raw bytes, the file name, the header it was read with,
the recipe and the names of the outcomes, and returns the hashes it got, so a clean version is
shown to follow from its root and its recipe alone.

Run as ``python -m logos_dataset.rebuild <folder>`` with ``raw``, ``request.json`` in the folder; it
prints the hashes as JSON."""

from __future__ import annotations

import hashlib
import io
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd

from logos_data.objects import DatasetVersion, digest
from logos_data.record import StudyRecord
from logos_dataset.facts import FACTS
from logos_dataset.layers import (
    TEXT_SUFFIXES,
    Ingested,
    Readable,
    frame_sha256,
    read_file,
    read_text,
    readable_of,
)
from logos_dataset.steps import Outcomes, apply_recipe

REQUEST = "request.json"
RAW = "raw"
TABLE = "table"
TIMEOUT_SECONDS = 600


class RebuildError(RuntimeError):
    """Layer 1 or layer 2 could not be built again as recorded."""


def recipe_sha256(recipe: list[dict[str, Any]]) -> str:
    return digest(recipe)


def readable_from_bytes(
    data: bytes, file_name: str, header: bool | None = None, sheet: str | None = None
) -> Readable:
    """``header``: whether a text file's first row names its columns (None guesses); ``sheet``:
    the sheet of a workbook read as the table (None: the first)."""
    suffix = Path(file_name).suffix.lower()
    if suffix in TEXT_SUFFIXES or suffix == "":
        return read_text(data, suffix, header)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / file_name
        path.write_bytes(data)
        return read_file(path, sheet=sheet)


def tier1(record: StudyRecord, version: DatasetVersion) -> Ingested:
    """Layer 1 of ``version`` read again from its raw bytes, with the header it was read with;
    refused when its hash differs. Read and checked once per raw content and reader
    (``FACTS``): the key is the hash of the bytes the record holds, not the one recorded."""
    name = str(version.reader_options["file_name"])
    header = version.reader_options.get("header")
    data = record.raw(version.raw_sha256)
    held = hashlib.sha256(data).hexdigest()

    def read() -> Readable:
        readable = readable_of(
            held, Path(name).suffix, header, lambda: readable_from_bytes(data, name, header)
        )
        if frame_sha256(readable.frame) != version.tier1_sha256:
            raise RebuildError("layer 1 read again differs from the data version")
        return readable

    key = (held, Path(name).suffix.lower(), header, version.tier1_sha256)
    return Ingested(version, FACTS.of("tier1", key, read))


def tier2(frame: pd.DataFrame, recipe: list[dict[str, Any]], outcome: Outcomes) -> pd.DataFrame:
    return apply_recipe(frame, recipe, outcome)


def build(
    data: bytes,
    file_name: str,
    recipe: list[dict[str, Any]],
    outcome: Outcomes,
    header: bool | None = None,
) -> dict:
    """``outcome``: every column declared an outcome; ``header``: as the data version was read."""
    readable = readable_from_bytes(data, file_name, header)
    clean = tier2(readable.frame, recipe, outcome)
    return {
        "tier1_sha256": frame_sha256(readable.frame),
        "tier2_sha256": frame_sha256(clean),
        "recipe_sha256": recipe_sha256(recipe),
        "rows": len(clean),
    }


def identity_sha256(
    parent_output_sha256: str, recipe_sha: str, checks_version: str, environment: dict[str, str]
) -> str:
    """What names a version: its parent's output, its recipe, the checks and the environment."""
    return digest([parent_output_sha256, recipe_sha, checks_version, environment])


def table_from_bytes(table: bytes) -> pd.DataFrame:
    """A stored table (parquet) read back."""
    return pd.read_parquet(io.BytesIO(table))


def table_bytes(frame: pd.DataFrame) -> bytes:
    buffer = io.BytesIO()
    frame.to_parquet(buffer, index=False)
    return buffer.getvalue()


def build_from_table(
    table: bytes, recipe: list[dict[str, Any]], outcome: Outcomes
) -> tuple[pd.DataFrame, dict]:
    """The parent's table plus the recipe, read back as it will be stored, and its hashes."""
    parent = table_from_bytes(table)
    child = table_from_bytes(table_bytes(apply_recipe(parent, recipe, outcome)))
    return child, {
        "parent_sha256": frame_sha256(parent),
        "output_sha256": frame_sha256(child),
        "recipe_sha256": recipe_sha256(recipe),
        "rows": len(child),
    }


def rebuild_elsewhere(
    data: bytes,
    file_name: str,
    recipe: list[dict[str, Any]],
    outcome: Outcomes,
    header: bool | None = None,
) -> dict:
    """``build`` in a new Python process that shares nothing with this one but the inputs."""
    request = {"file_name": file_name, "recipe": recipe, "outcome": outcome, "header": header}
    return _elsewhere(RAW, data, request)


def rebuild_table_elsewhere(table: bytes, recipe: list[dict[str, Any]], outcome: Outcomes) -> dict:
    """``build_from_table`` in a new Python process that receives only the parent's table, the
    recipe and the outcome's name."""
    return _elsewhere(TABLE, table, {"recipe": recipe, "outcome": outcome})


def _elsewhere(name: str, data: bytes, request: dict[str, Any]) -> dict:
    with tempfile.TemporaryDirectory() as folder:
        (Path(folder) / name).write_bytes(data)
        (Path(folder) / REQUEST).write_text(json.dumps(request), encoding="utf-8")
        done = subprocess.run(
            [sys.executable, "-m", "logos_dataset.rebuild", folder],
            capture_output=True,
            text=True,
            timeout=TIMEOUT_SECONDS,
            check=False,
        )
    if done.returncode != 0:
        last = (done.stderr.strip().splitlines() or ["no output"])[-1]
        raise RebuildError(f"the rebuild process failed: {last}")
    return json.loads(done.stdout.strip().splitlines()[-1])


def main(argv: list[str]) -> int:
    folder = Path(argv[1])
    request = json.loads((folder / REQUEST).read_text(encoding="utf-8"))
    if (folder / TABLE).exists():
        _, made = build_from_table(
            (folder / TABLE).read_bytes(), request["recipe"], request["outcome"]
        )
        print(json.dumps(made))
        return 0
    built = build(
        (folder / RAW).read_bytes(),
        request["file_name"],
        request["recipe"],
        request["outcome"],
        request.get("header"),
    )
    print(json.dumps(built))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
