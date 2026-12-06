"""The table operation ``estimate``: a first answer to a hypothesis, computed on the exploration
rows and on no others.

``logos_tables.ops`` registers the operation and calls ``estimate_exploration`` when a call asks
for it. The operation runs the registry program of a hypothesis on the rows the split calls
exploration and returns the estimate with its interval and the rows it used. It never returns a
p-value, so the first answer cannot be read as a test.

It has no argument that names the part to read: the rows are the exploration rows of the split
the call carries, whatever else the call says. A call that names another part, or that claims the
results are unsealed, gets the fixed reason ``exploration_rows_only``: the confirmation rows are
read only by the confirmatory computation after the unseal."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from logos_contract.artifacts import DataCard, IndexedExperiment
from logos_tables.relations import UNKNOWN_COLUMN, Rows
from logos_tables.split import EXPLORATION as EXPLORATION_CODE
from logos_tables.split import LEGACY_COPY_RULE, split_labels
from pydantic import BaseModel, Field

from logos_analysis.program import prepare, run_program

#: The reason a call answers when it names a part other than the exploration part.
EXPLORATION_ONLY = "exploration_rows_only"
#: The name of the part the operation reads.
EXPLORATION_PART = "exploration"
#: The reason a program gives when the exploration rows leave it nothing to compute.
NO_EXPLORATION_ROWS = "too_few_rows"


class Split(BaseModel):
    """The split of the table as the engine states it: no part is named, so no part can be asked
    for."""

    seed_sha256: str
    fractions: dict[str, float]
    unit_column: str | None = None
    outcomes: list[str] = []
    copy_rule: str | None = None  # the rule that drew the split; absent: the legacy rule


class EstimateArgs(BaseModel):
    program: dict[str, Any]
    card: dict[str, Any]
    split: Split
    seed: int = 0
    #: Read only to be refused: a call that names a part other than the exploration part.
    rows: Rows | None = None
    #: Read only to be ignored: the state of the run is the runner's to know, not the call's.
    unsealed: bool = Field(default=False)


def _signed(x: float) -> dict[str, Any]:
    """A number that may be negative as a size and a sign: an answer holds no negative number."""
    return {"abs": abs(float(x)), "negative": bool(x < 0)}


def estimate_exploration(frame: pd.DataFrame, args: dict[str, Any]) -> dict[str, Any]:
    """The estimate of the program of ``args`` on the exploration rows of ``frame``: the metric,
    the estimate and its 95 % interval as sizes with signs, the rows used and the rows of the
    exploration part; or the fixed reason the program does not compute there."""
    a = EstimateArgs.model_validate(args)
    if a.rows is not None and a.rows.parts != [EXPLORATION_PART]:
        return {"estimate": {"reason": EXPLORATION_ONLY}}
    program = IndexedExperiment.model_validate(a.program)
    card = DataCard.model_validate(a.card)
    unit = a.split.unit_column
    named = {*program.outcome, *program.exposure, *program.covariates}
    named |= {t_name for t in program.transforms for t_name in t.variables}
    if unit is not None:
        named.add(unit)
    produced = {t.into for t in program.transforms if t.into}
    if not (named - produced) <= {str(c) for c in frame.columns}:
        return {"error": UNKNOWN_COLUMN}
    units = None if unit is None else frame[unit]
    labels = split_labels(
        len(frame),
        a.split.seed_sha256,
        a.split.fractions,
        units,
        frame,
        a.split.outcomes,
        a.split.copy_rule or LEGACY_COPY_RULE,
    )
    keep = labels == EXPLORATION_CODE
    n_rows = int(keep.sum())
    if n_rows == 0:
        return {"estimate": {"reason": NO_EXPLORATION_ROWS, "n_rows": 0}}
    analysis = prepare(program, card, frame, a.seed, np.asarray(keep), unit_column=unit)
    if isinstance(analysis, str):
        return {"estimate": {"reason": analysis, "n_rows": n_rows}}
    found = run_program(analysis).result
    if isinstance(found, str):
        return {"estimate": {"reason": found, "n_rows": n_rows}}
    return {
        "estimate": {
            "metric": found.metric,
            "value": _signed(found.value),
            "ci_low": _signed(found.ci_low),
            "ci_high": _signed(found.ci_high),
            "n_used": int(found.n_used),
            "n_rows": n_rows,
        }
    }
