"""A planted table beside its clean twin, for each public table of the topics.

The clean twin is the frozen public table as it is. The planted table is the twin after
``plant.plant_faults``: a missing code in a numeric column, a foreign unit in another, a misspelt
label, repeated rows, and the columns whose zeros are real values (a ``must_not``). Which columns
and codes is drawn by code from a seed made of the table's name; nobody chose them. A fault the
twin already holds is not planted (a code already in the column, rows already repeated), so a
finding that maps to a planted fault on the twin is a false alarm.

The tables are not committed. ``eval/data_bench/planted/answers.json`` holds the key: per table
the seed, the faults, their items counted on the planted file, and the sha256 of both files."""

from __future__ import annotations

import json
import re
from typing import Any

import numpy as np
import pandas as pd

from logos_eval import plant, tables, topics
from logos_eval.data_bench import mapping
from logos_eval.data_bench.key import PLANTED, BenchError, load, sha256

Json = dict[str, Any]

#: share of the rows each fault touches
SHARES = {"missing_code": 0.04, "unit_mix": 0.02, "label_variant": 0.05, "repeated_rows": 0.02}
#: the missing codes tried in order; the first the column does not hold is planted
CODES = ("-999", "-9999", "99999")
UNIT_FACTOR = 1000
MAX_LEVELS = 20  # a column with more distinct values is no label column
MAX_REAL_ZEROS = 2
#: items of the topics that count the classes of an outcome
OUTCOME_ITEMS = ("class_counts", "grade_counts", "two_outcomes")


def public_tables() -> list[str]:
    """The public tables of the topics, once each, in the order of ``eval/topics.json``."""
    return list(dict.fromkeys(t["table"] for t in tables.topics()))


def seed_of(table: str) -> int:
    return int(sha256(f"planted:{table}".encode())[:8], 16)


def csv_bytes(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False, lineterminator="\n").encode()


def _numbers(frame: pd.DataFrame) -> dict[str, pd.Series]:
    """Columns written wholly as numbers."""
    out = {}
    for name in frame.columns:
        values = pd.to_numeric(frame[name], errors="coerce")
        if values.notna().all():
            out[name] = values
    return out


def outcomes(table: str, frame: pd.DataFrame) -> set[str]:
    """The columns that may be an outcome: the last, those named like one, and those the topic
    items count the classes of. Nothing is planted in them."""
    named = [
        r.column
        for r in mapping.PUBLIC_RULES
        if r.dataset == mapping.public_dataset(table) and r.item in OUTCOME_ITEMS and r.column
    ]
    return {
        frame.columns[-1],
        *(c for c in frame.columns if c.lower() in topics.OUTCOMES),
        *(c for c in frame.columns for n in named if re.fullmatch(n, c, re.IGNORECASE)),
    }


def faults_for(frame: pd.DataFrame, outcome: set[str], rng: np.random.Generator) -> Json:
    """The faults of one table, in the form ``plant.plant_faults`` reads."""
    numbers = {c: v for c, v in _numbers(frame).items() if c not in outcome}
    measured = sorted(c for c, v in numbers.items() if v.nunique() > MAX_LEVELS)
    faults: Json = {}
    if measured:
        column = str(rng.choice(measured))
        held = set(frame[column])
        code = next(c for c in CODES if c not in held)
        faults["missing_code"] = {"column": column, "value": code, "share": SHARES["missing_code"]}
        measured.remove(column)
    positive = [c for c in measured if (numbers[c] > 0).all()]
    if positive:
        column = str(rng.choice(positive))
        faults["unit_mix"] = {"column": column, "factor": UNIT_FACTOR, "share": SHARES["unit_mix"]}
    labels = sorted(
        c
        for c in frame.columns
        if c not in outcome and c not in numbers and 2 <= frame[c].nunique() <= MAX_LEVELS
    )
    if labels:
        column = str(rng.choice(labels))
        counts = frame[column].value_counts()
        level = str(counts.index[0])
        variant = f"{level.upper()} " if f"{level.upper()} " not in counts else f" {level}."
        share = min(SHARES["label_variant"], counts.iloc[0] / 2 / len(frame))
        faults["label_variant"] = {"column": column, "from": level, "to": variant, "share": share}
    if not frame.duplicated().any():
        faults["repeated_rows"] = {"share": SHARES["repeated_rows"]}
    chosen = {f.get("column") for f in faults.values()}
    zeros = [
        c for c, v in sorted(numbers.items()) if c not in chosen and 0 < (v == 0).mean() <= 0.5
    ]
    if zeros:
        faults["real_zeros"] = zeros[:MAX_REAL_ZEROS]
    return faults


def _items(faults: list[Json]) -> list[Json]:
    """The items of the key: one per fault, on the columns it touches. The columns whose zeros
    are real make one ``must_not`` item, broken by a finding on any of them."""
    out: list[Json] = []
    zeros: dict[str, int] = {}
    for fault in faults:
        if fault["id"] == "real_zeros":
            zeros[fault["column"]] = fault["rows"]
            continue
        item = {"id": fault["id"], "level": fault["level"]}
        item["columns"] = [] if fault["column"] is None else [fault["column"]]
        if fault.get("value") is not None:
            item["value"] = fault["value"]
        out.append(item | {"truth": {"n_rows": fault["rows"]}})
    if zeros:
        out.append(
            {"id": "real_zeros", "level": "must_not", "columns": list(zeros), "truth": zeros}
        )
    return out


def pair(table: str) -> tuple[pd.DataFrame, pd.DataFrame, str, Json]:
    """(clean twin, planted table, documentation, the key's entry) of one public table."""
    clean, document = tables.load(table)
    document = plant.as_sent(table, document)  # the source's words only, as a person holds them
    seed = seed_of(table)
    rng = np.random.default_rng(seed)
    faults = faults_for(clean, outcomes(table, clean), rng)
    made = plant.Built(table, seed, {}, clean.copy(), document, "", pd.DataFrame())
    plant.plant_faults(made, faults, rng)
    entry = {
        "seed": seed,
        "source_sha256": tables.frozen()[table][0],
        "faults": faults,
        "items": _items(made.faults),
        "planted_sha256": sha256(csv_bytes(made.table)),
        "clean_sha256": sha256(csv_bytes(clean)),
    }
    return clean, made.table, document, entry


def build(names: list[str] | None = None) -> Json:
    """The planted key of ``names`` (every public table by default)."""
    return {"datasets": {name: pair(name)[3] for name in names or public_tables()}}


def frozen_key() -> Json:
    return load(PLANTED, "planted/answers.json")


def checked_pair(
    table: str, key: Json | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, str, Json]:
    """``pair``, only when it gives the files and items the frozen key names."""
    entry = (key or frozen_key())["datasets"].get(table)
    if entry is None:
        raise BenchError(f"{table} is not in the planted key")
    made = pair(table)
    if json_of(made[3]) != json_of(entry):
        raise BenchError(f"{table}: the planted pair is not the frozen one")
    return made


def json_of(value: Any) -> Any:
    """``value`` as the key file stores it (numpy numbers become plain ones)."""
    return json.loads(json.dumps(value, default=lambda x: x.item()))
