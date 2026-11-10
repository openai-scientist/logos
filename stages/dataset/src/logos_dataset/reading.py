"""Read an uploaded data file into one table of cells, with the metadata the file itself holds."""

from __future__ import annotations

from pathlib import Path

from logos_engine import StepError
from logos_tables import reading
from logos_tables.reading import Loaded, TableError

from logos_dataset.settings import DatasetSettings


def read_dataset(
    path: Path,
    filename: str,
    max_unpacked_bytes: int = DatasetSettings().max_unpacked_bytes,
) -> Loaded:
    """Read ``path``, uploaded as ``filename``; a zip may hold a codebook that labels columns."""
    try:
        return reading.read_dataset(path, filename, max_unpacked_bytes)
    except TableError as exc:
        raise StepError("VALIDATION_ERROR", str(exc)) from None
