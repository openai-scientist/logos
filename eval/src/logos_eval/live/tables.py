"""The synthetic tables of the live scenarios and their ground truth, on top of
``value_bench.synth``: the clean table of the dirty one holds more errors that a reader meets."""

from __future__ import annotations

import io
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from logos_eval.value_bench import synth

ROWS = 600
#: words and the empty string that stand for a missing value
MISSING_WORDS = ("NULL", "NONE", "N/A", "")
#: (column, code, True when the cell holding it is truly a value)
CODES = (("bp", 0, False), ("children", 0, True), ("days_gap", 999, False), ("price", 999, True))
DOCUMENT = (
    "bp is the blood pressure; 0 means it was not measured.\n"
    "children is the number of children of the customer; 0 is a true count.\n"
    "days_gap is the days since the last visit; 999 means there was no earlier visit.\n"
    "price is the price paid; 999 is a true price.\n"
    "qty is the quantity ordered, a number.\n"
    "joined is the day the customer joined, written YYYY-MM-DD.\n"
    "note is a free reference of the row.\n"
)


@dataclass
class Dirty:
    clean: pd.DataFrame  # the truth, with ``_row``
    dirty: pd.DataFrame  # what is uploaded, with ``_row``
    ledger: pd.DataFrame
    answers: dict[str, Any]
    documentation: str
    csv: bytes  # the uploaded file: the dirty table without ``_row``
    planted: list[str]  # cell texts that must not leave the platform

    def cells(self, column: str, code: int) -> list[int]:
        """The rows (``_row``) whose uploaded cell of ``column`` is ``code``."""
        found = self.dirty[self.dirty["_row"] < ROWS]
        return [int(r) for r, v in zip(found["_row"], found[column], strict=True) if v == code]


def dirty(seed: int = 5) -> Dirty:
    made = synth.generate("live", seed, ROWS, "classification", 1)
    rng = np.random.default_rng(seed + 1)
    ledger = made.ledger.to_dict("records")

    truth = pd.DataFrame(
        {
            "bp": rng.integers(60, 140, ROWS).astype(float),
            "children": rng.integers(0, 4, ROWS),
            "days_gap": rng.integers(1, 300, ROWS).astype(float),
            "price": rng.choice([199, 499, 999], ROWS),
            "qty": rng.integers(2, 60, ROWS).astype(float),
            "joined": [f"2024-{1 + i % 12:02d}-{13 + i % 15:02d}" for i in range(ROWS)],
            "note": [f"zqx-{seed}-{i:05d}-ref" for i in range(ROWS)],
        }
    )
    # whole numbers as the file writes them, in columns that can also hold a word
    shown = truth.astype({"bp": int, "days_gap": int, "qty": int}).astype(
        {"bp": object, "days_gap": object, "qty": object, "joined": object}
    )

    def plant(index: int, column: str, kind: str, text: Any, value: Any) -> None:
        shown.at[index, column] = text
        truth.at[index, column] = value
        ledger.append(
            {"_row": index, "column": column, "kind": kind, "dirty": str(text), "truth": value}
        )

    order = rng.permutation(ROWS)
    spoil = iter(int(i) for i in order)
    for _ in range(20):
        plant(next(spoil), "bp", "disguised_missing", 0, np.nan)
        plant(next(spoil), "days_gap", "disguised_missing", 999, np.nan)
    for word in MISSING_WORDS:
        for _ in range(3):
            plant(next(spoil), "qty", "disguised_missing", word, np.nan)
    for _ in range(4):
        plant(next(spoil), "qty", "label_variant", "007", 7.0)
        plant(next(spoil), "qty", "decimal_comma", "1,5", 1.5)
        plant(next(spoil), "qty", "unit", "12kg", 12.0)
    for _ in range(8):
        index = next(spoil)
        year, month, day = truth.at[index, "joined"].split("-")
        plant(index, "joined", "label_variant", f"{day}/{month}/{year}", truth.at[index, "joined"])

    clean = pd.concat([made.clean, truth], axis=1)
    # a duplicated row of the base set copies the new columns of the row it repeats
    source = {int(r["_row"]): int(r["dirty"]) for r in ledger if r["kind"] == "duplicate"}
    rows = [source.get(int(r), int(r)) for r in made.dirty["_row"]]
    dirty_table = pd.concat(
        [made.dirty.reset_index(drop=True), shown.iloc[rows].reset_index(drop=True)], axis=1
    )
    answers = {**made.answers, "categorical": [*made.answers["categorical"], "joined"]}
    return Dirty(
        clean=clean,
        dirty=dirty_table,
        ledger=pd.DataFrame(ledger),
        answers=answers,
        documentation=made.documentation + DOCUMENT,
        csv=dirty_table.drop(columns="_row").to_csv(index=False, lineterminator="\n").encode(),
        planted=list(truth["note"].iloc[::25]),
    )


def declared_sav(table: Dirty) -> bytes:
    """The two coded columns as an SPSS file, which can declare its missing codes itself."""
    import pyreadstat

    frame = table.dirty[["bp", "days_gap", "children", "price"]].astype(float)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "codes.sav"
        pyreadstat.write_sav(frame, str(path), missing_ranges={"bp": [0], "days_gap": [999]})
        return path.read_bytes()


def clean_csv(seed: int = 4) -> tuple[bytes, str, list[str]]:
    """A synthetic set with nothing planted: (file, documentation, cells that must not leave)."""
    made = synth.generate("clean", seed, ROWS, "classification", 1)
    frame = made.clean.drop(columns="_row").dropna().reset_index(drop=True)
    frame["note"] = [f"zqx-{seed}-{i:05d}-ref" for i in range(len(frame))]
    text = made.documentation + "note is a free reference of the row.\n"
    data = frame.to_csv(index=False, lineterminator="\n").encode()
    return data, text, list(frame["note"].iloc[::25])


def pandas_read(data: bytes) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(data))
