"""Read an uploaded data file into one table of cells, with the metadata the file itself holds."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from logos_contract.artifacts import DataSource
from logos_engine import StepError
from logos_tables.reading import Table, TableError, read_table

from logos_dataset.codebook import apply_codebook, find_codebook
from logos_dataset.settings import DatasetSettings


@dataclass
class Loaded(Table):
    """The table as read, and what the file said about it."""

    codebook_match: dict | None = None  # matched count and the unmatched column names

    def to_report(self) -> dict:
        """Everything but the cells: the body of ``ingest.json``."""
        return {
            "source": self.source.model_dump(mode="json"),
            "labels": self.labels,
            "label_sources": self.label_sources,
            "value_labels": self.value_labels,
            "user_missing": self.user_missing,
            "measures": self.measures,
            "gaps": self.gaps,
            "warnings": self.warnings,
            "codebook_match": self.codebook_match,
        }

    @classmethod
    def from_report(cls, frame: pd.DataFrame, report: dict) -> Loaded:
        return cls(
            frame=frame,
            source=DataSource.model_validate(report["source"]),
            labels=report["labels"],
            label_sources=report["label_sources"],
            value_labels=report["value_labels"],
            user_missing=report["user_missing"],
            measures=report["measures"],
            gaps=report["gaps"],
            warnings=report["warnings"],
            codebook_match=report.get("codebook_match"),
        )


def read_dataset(
    path: Path,
    filename: str,
    max_unpacked_bytes: int = DatasetSettings().max_unpacked_bytes,
) -> Loaded:
    """Read ``path``, uploaded as ``filename``; a zip may hold a codebook that labels columns."""
    try:
        table = read_table(path, filename, max_unpacked_bytes, companions=True)
    except TableError as exc:
        raise StepError("VALIDATION_ERROR", str(exc)) from None
    candidates, table.companions = table.companions, {}
    loaded = Loaded(**vars(table))
    match = None
    try:  # a codebook is help, never a reason to fail the upload
        match = find_codebook(candidates, [str(c) for c in loaded.frame.columns])
        if match is not None:
            apply_codebook(loaded, match)
            loaded.source = loaded.source.model_copy(update={"codebook": match.member})
    except Exception as exc:
        member = match.member if match else ", ".join(candidates)
        loaded.warnings.append(f"codebook {member} not used: {exc}"[:240])
    return loaded
