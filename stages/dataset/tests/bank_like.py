"""A table shaped like UCI Bank Marketing (additional-full), made with known truths: ``unknown``
in three text columns, ``pdays`` 999 for the clients never contacted, macro columns that drift
along the row order (the rows are in time order), a few exact copies, and the outcome ``y``."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from logos_data.objects import DatasetVersion
from logos_data.record import MemoryRecord
from logos_dataset.intake import mismatches, readable_from_bytes
from logos_dataset.study import check


def bank_like(n: int = 1200, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    order = np.linspace(0, 1, n)
    job = rng.choice(["admin.", "blue-collar", "technician", "services"], n).astype(object)
    job[rng.choice(n, 24, replace=False)] = "unknown"
    education = rng.choice(["basic.4y", "high.school", "university.degree"], n).astype(object)
    education[rng.choice(n, 40, replace=False)] = "unknown"
    contacted = rng.random(n) < 0.1
    pdays = np.where(contacted, rng.integers(0, 27, n), 999)
    frame = pd.DataFrame(
        {
            "age": rng.integers(18, 90, n),
            "job": job,
            "marital": rng.choice(["married", "single", "divorced"], n),
            "education": education,
            "duration": rng.gamma(2.0, 120.0, n).round(0).astype(int),
            "campaign": rng.integers(1, 8, n),
            "pdays": pdays,
            "previous": np.where(contacted, rng.integers(1, 4, n), 0),
            "emp_var_rate": (1.4 - 3.0 * order + rng.normal(0, 0.2, n)).round(1),
            "euribor3m": (4.9 - 4.0 * order + rng.normal(0, 0.1, n)).round(3),
            "y": np.where(rng.random(n) < 0.05 + 0.25 * order + 0.3 * contacted, "yes", "no"),
        }
    )
    frame.iloc[-6:] = frame.iloc[100:106].to_numpy()
    return frame


def copy_of(record: MemoryRecord) -> MemoryRecord:
    """A record of its own with the same lines and files, so that a test changes only its copy."""
    copy = MemoryRecord()
    copy.lines = list(record.lines)
    copy.raws = dict(record.raws)
    copy.tier1 = dict(record.tier1)
    return copy


#: The record of each table already checked, by its file name, bytes and settings: checking a table
#: is the slow part of these tests, and the same file and settings always give the same record.
_CHECKED: dict[tuple, MemoryRecord] = {}


def checked_once(path: Path, **settings) -> MemoryRecord:
    """The record of ``check(path, **settings)``, one of its own for each caller."""
    key = (path.name, path.read_bytes(), repr(sorted(settings.items())))
    if key not in _CHECKED:
        record = MemoryRecord()
        check(path, record, **settings)
        _CHECKED[key] = record
    return copy_of(_CHECKED[key])


def checked_bank(tmp_path: Path, frame: pd.DataFrame | None = None, name: str = "bank.csv"):
    """The table through the data core with a seal: a record of its own and the data version."""
    path = tmp_path / name
    (bank_like() if frame is None else frame).to_csv(path, index=False)
    record = checked_once(path, outcome="y", positive="yes", seal_text="tail_by_order:0.2")
    return record, next(iter(record.items(DatasetVersion)))


def reconstructs(intake, data: bytes, file_name: str, header: bool | None = None) -> bool:
    """Whether a stored Intake gives back every cell of its raw file."""
    return mismatches(intake, readable_from_bytes(data, file_name, header)) == 0
