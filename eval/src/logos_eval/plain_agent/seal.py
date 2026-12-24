"""Which rows of the uploaded file are sealed for a case, and the hash of that choice.

One function gives the sealed rows to both sides of this arm: the run hands exactly these rows to
the agent after ``plan.json``, and the scorer computes the truth of a sealed claim on them. With
no choice written in the case it is the last fifth of the rows in file order, by the
platform's rule (``round(n * 0.2)`` rows), as ``truth.verify`` makes it.

The hash is the platform's own (``logos_dataset.seal.rows_digest``: the sorted row positions), so
it can be set beside the ``confirmation_digest`` of the seal a LOGOS run decided."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from logos_dataset.seal import rows_digest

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
    the same rows. Only a cut along the file is taken here, since this arm sees no columns."""
    held = choice(spec)
    if held["method"] != "tail_by_order" or held.get("column") or held.get("columns"):
        raise plant.CaseError(
            f"the plain agent cuts only the tail of the file; the case asks {held}: add it to "
            "plain_agent/seal.py"
        )
    return truth.sealed_rows({FIELD: {"columns": [], **held}}, pd.DataFrame(index=range(n)))


def development_rows(spec: Json, n: int) -> np.ndarray:
    return np.setdiff1d(np.arange(n), sealed_rows(spec, n))


def digest(positions: np.ndarray) -> str:
    return rows_digest(positions)


def logos_seal(records: list[Json], rows: int) -> Json:
    """The seal a LOGOS run decided, from its records: its digest of the sealed rows, or why it
    cannot be set beside this arm's."""
    seals = [r for r in records if r["kind"] == "object.committed"
             and r.get("object_kind") == "data.seal"]  # fmt: skip
    if not seals:
        return {"digest": None, "why": "the paired run's records hold no data.seal"}
    data = (seals[-1].get("payload") or {}).get("data") or {}
    out = {"digest": data.get("confirmation_digest"), "method": data.get("method"),
           "fraction": data.get("fraction"), "rows": data.get("rows"),
           "seal_id": data.get("id")}  # fmt: skip
    if data.get("method") == "none":
        return out | {"digest": None, "why": "the LOGOS run sealed no rows"}
    if data.get("rows") != rows:
        return out | {"digest": None, "why": f"the LOGOS seal is over {data.get('rows')} rows, "
                      f"the file has {rows}: its positions are not the file's rows"}  # fmt: skip
    return out
