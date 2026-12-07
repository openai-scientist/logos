"""The operation ``lead_scan``: the relation of each candidate column with one target column, with
a noise bar from shuffles. The tests and the bar are computed by ``logos_data.leads.scan``; this
module reads the operation's arguments and chooses the rows.

The operation reads the exploration part of the split only: its ``rows`` are required and may name
no other part, so a confirmation row never shapes a lead. Only column names, p values and row
counts leave."""

from __future__ import annotations

from typing import Any

import pandas as pd
from logos_data.leads import NO_TARGET_VARIATION, scan
from pydantic import BaseModel, Field, field_validator

from logos_tables.covariate_screen import _cells
from logos_tables.relations import UNKNOWN_COLUMN, Column, Rows, _part_rows

Answer = dict[str, Any]

__all__ = ["NO_TARGET_VARIATION", "LeadScanArgs", "lead_scan"]


class LeadScanArgs(BaseModel):
    target: Column
    candidates: list[Column] = Field(min_length=1, max_length=60)
    rows: Rows  # required: the exploration part only
    min_cell: int = Field(ge=1)  # complete rows a test needs
    max_levels: int = Field(ge=2)  # most levels of a categorical candidate
    filled_min: float = Field(0.5, gt=0, le=1)  # least share of the rows a candidate must fill
    permutations: int = Field(200, ge=20, le=2000)
    seed: int = Field(ge=0)
    level: float = Field(0.05, gt=0, lt=0.5)  # chance that noise alone beats the bar

    @field_validator("rows")
    @classmethod
    def _exploration_only(cls, rows: Rows) -> Rows:
        if rows.parts != ["exploration"]:
            raise ValueError("a lead scan reads the exploration part only")
        return rows


def lead_scan(frame: pd.DataFrame, args: dict[str, Any]) -> Answer:
    """The operation ``lead_scan``: per candidate its p value against the target (``tests``, with
    the rows used) or the reason it was left out (``skipped``), and the ``noise_bar``."""
    a = LeadScanArgs.model_validate(args)
    names = [a.target.name, *(c.name for c in a.candidates)]
    if not set(names) <= {str(c) for c in frame.columns}:
        return {"error": UNKNOWN_COLUMN}
    try:
        rows = _part_rows(frame, a.rows)
    except ValueError:  # the split is by a unit column the table lacks
        return {"error": UNKNOWN_COLUMN}
    candidates = [
        (c.name, _cells(rows, c), c.kind == "numeric")
        for c in a.candidates
        if c.name != a.target.name
    ]
    found = scan(
        a.target.name,
        _cells(rows, a.target),
        a.target.kind == "numeric",
        candidates,
        min_cell=a.min_cell,
        max_levels=a.max_levels,
        filled_min=a.filled_min,
        permutations=a.permutations,
        seed=a.seed,
        level=a.level,
    )
    return {"lead_scan": found}
