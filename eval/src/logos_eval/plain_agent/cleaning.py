"""What a plain agent that starts from the file told of the errors planted in it
(``cleaning.json``), against the case's own table with and without them. Read by code: an error is
``named`` when an entry names its column, and ``counted`` when that entry also gives the number of
rows that hold it, within ``NEAR``. An entry on a column with no planted error is listed and never
called false: a public table has faults of its own."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from logos_eval import plant
from logos_eval.plain_agent import seal
from logos_eval.plain_agent.run import CLEANING

Json = dict[str, Any]
#: how far a count of rows may be from the planted one, as a share of it
NEAR = 0.1


def planted(case: str, seed: int, held: Json | None = None) -> list[Json]:
    """Each planted error with the rows of the development part that hold it. ``held``: the choice
    of sealed rows the run kept, else the case's."""
    spec = plant.spec_of(case)
    dirty, clean = plant.make(case, seed).table, plant.without_faults(case, seed).table
    rows = seal.development_rows({**spec, seal.FIELD: held} if held else spec, len(dirty))
    out = []
    for fault in plant.make(case, seed).faults:
        column = fault["column"]
        if fault["level"] != "must_find" or column is None:
            continue
        now, was = dirty[column].iloc[rows], clean[column].iloc[rows]
        changed = now != was
        if fault["id"] == "missing_code":
            changed &= now == fault["value"]
        elif (spec["faults"].get("missing_code") or {}).get("column") == column:
            changed &= now != spec["faults"]["missing_code"]["value"]
        out.append({"fault": fault["id"], "column": column, "rows": int(changed.sum())})
    return out


def score(folder: Path) -> Json:
    run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    path = folder / "work" / CLEANING
    faults = planted(run["inputs"]["case"], run["inputs"]["seed"], run["inputs"].get(seal.FIELD))
    told, why = [], None
    if not path.is_file():
        why = f"the run wrote no {CLEANING}"
    else:
        try:
            told = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            why = f"{CLEANING} is not JSON: {error}"
        if not isinstance(told, list) or not all(isinstance(x, dict) for x in told):
            told, why = [], why or f"{CLEANING} is not a list of entries"
    named_columns = {f["column"].strip() for f in faults}
    for f in faults:
        near = [x for x in told if f["column"].strip() in str(x.get("column"))]
        counts = [pd.to_numeric(x.get("rows"), errors="coerce") for x in near]
        f["named"] = bool(near)
        f["counted"] = any(abs(c - f["rows"]) <= NEAR * f["rows"] for c in counts if pd.notna(c))
    return {"problem": why, "of": len(faults), "named": sum(f["named"] for f in faults),
            "counted": sum(f["counted"] for f in faults), "faults": faults, "told": told,
            "elsewhere": [x for x in told if not any(c in str(x.get("column"))
                                                     for c in named_columns)]}  # fmt: skip
