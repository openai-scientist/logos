"""Which rows of the uploaded file are sealed for a case, and the hash of that choice.

One function gives the sealed rows to both sides of this arm: the run hands exactly these rows to
the agent after ``plan.json``, and the scorer computes the truth of a sealed claim on them. A run
paired with one of LOGOS takes the rows that run sealed (``shared``): it recorded them before
anybody looked at the outcome. The choice is kept in ``run.json`` and read from there
(``as_run``), never from the case, which may say another. A run of no pair takes the case's, by
default the last fifth of the rows in file order, by the platform's rule (``round(n * 0.2)`` rows),
as ``truth.verify`` makes it.

The hash is the platform's own (``logos_dataset.seal.rows_digest``: the sorted row positions), so
it can be set beside the ``confirmation_digest`` of the seal a LOGOS run decided."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
from logos_dataset.seal import SealError, confirmation_mask, rows_digest

from logos_eval import plant, truth

Json = dict[str, Any]
#: where a case writes which rows it seals; absent, the last fifth
FIELD = "seal"
DEFAULT = {"method": "tail_by_order", "fraction": 0.2}


def choice(spec: Json) -> Json:
    """The case's choice of sealed rows, with the default filled in."""
    return {**DEFAULT, **(spec.get(FIELD) or {})}


def sealed_rows(spec: Json, n: int) -> np.ndarray:
    """The positions of the sealed rows among the ``n`` rows of the file: the bench's own
    ``truth.sealed_rows``, which takes the platform's rule, so the scorer, this arm and LOGOS seal
    the same rows. This arm sees no columns: a choice made by one comes with the positions it
    gave (``shared``), and any other is by position, the tail of the file or a draw with its
    seed."""
    held = choice(spec)
    if "positions" in held:
        return np.array(held["positions"], dtype=int)
    if held["method"] == "none":
        return np.array([], dtype=int)
    by_position = ("tail_by_order", "random")
    if held["method"] not in by_position or any(
        held.get(k) for k in ("column", "columns", "strata")
    ):
        raise plant.CaseError(
            f"these rows are not chosen by their position alone ({held}): the plain agent cannot "
            "be handed the same ones, and the two are not comparable"
        )
    return truth.sealed_rows({FIELD: {"columns": [], **held}}, pd.DataFrame(index=range(n)))


def development_rows(spec: Json, n: int) -> np.ndarray:
    return np.setdiff1d(np.arange(n), sealed_rows(spec, n))


def digest(positions: np.ndarray) -> str:
    return rows_digest(positions)


def shared(records: list[Json], table: pd.DataFrame) -> Json:
    """The choice of rows of ``table``, the file, a LOGOS run recorded, for the arm paired with it,
    shown to give the very rows it sealed; a choice made by a column (whole groups, class shares)
    with their ``positions``. Raises ``CaseError`` when that cannot be shown: the pair is not
    comparable, and is not run."""
    found = logos_seal(records, len(table))
    if not found["digest"]:
        raise plant.CaseError(f"the two arms cannot be compared: "
                              f"{found.get('why') or 'the paired run kept no digest'}")  # fmt: skip
    held = {k: found.get(k) for k in ("method", "fraction", "seed", "columns", "strata")}
    held = {k: v for k, v in held.items() if v is not None}
    try:
        aside = confirmation_mask(table, held["method"], held["fraction"], held.get("seed", 0),
                                  held.get("columns") or [], held.get("strata"),
                                  found.get("date_format"))  # fmt: skip
    except SealError:
        aside = np.zeros(len(table), dtype=bool)
    rows = np.flatnonzero(aside)
    if digest(rows) != found["digest"]:
        raise plant.CaseError("the two arms cannot be compared: the rows the paired run sealed "
                              "cannot be found again from its record")  # fmt: skip
    by_column = held.get("columns") or held.get("strata")
    return held | ({"positions": rows.tolist()} if by_column else {})


def as_run(key: plant.Key, run: Json) -> plant.Key:
    """The key of a run's case with the rows that run sealed, as its ``run.json`` keeps them."""
    held = (run.get("inputs") or {}).get(FIELD)
    if not held:  # a run made before it was kept there
        return key
    return replace(key, body={**key.body, "spec": {**key.body["spec"], FIELD: held}})


def logos_seal(records: list[Json], rows: int) -> Json:
    """The seal a LOGOS run decided, from its records: its digest of the sealed rows, or why it
    cannot be set beside this arm's."""
    seals = [r for r in records if r["kind"] == "object.committed"
             and r.get("object_kind") == "data.seal"]  # fmt: skip
    if not seals:
        return {"digest": None, "why": "the paired run's records hold no data.seal"}
    data = (seals[-1].get("payload") or {}).get("data") or {}
    out = {"digest": data.get("confirmation_digest"), "method": data.get("method"),
           "fraction": data.get("fraction"), "rows": data.get("rows"), "seed": data.get("seed"),
           "columns": data.get("columns"), "strata": data.get("strata"),
           "date_format": data.get("date_format"),
           "seal_id": data.get("id")}  # fmt: skip
    if data.get("rows") != rows:
        return out | {"digest": None, "why": f"the LOGOS seal is over {data.get('rows')} rows, "
                      f"the file has {rows}: its positions are not the file's rows"}  # fmt: skip
    if data.get("method") == "none":  # both arms read every row: the same rows aside, none
        return out | {"digest": digest(np.array([], dtype=int))}
    return out
