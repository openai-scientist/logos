"""Changes of the uploaded table that keep its meaning: the same rows or the same columns in
another order, drawn from a fixed seed. A column keeps its name, which is part of a claim's id."""

from __future__ import annotations

import numpy as np
import pandas as pd

SEED = 20261209
KINDS = ("rows", "columns")


def apply(frame: pd.DataFrame, kind: str | None) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    if kind is None:
        return frame
    if kind == "rows":
        return frame.iloc[rng.permutation(len(frame))].reset_index(drop=True)
    if kind == "columns":
        return frame.iloc[:, rng.permutation(frame.shape[1])]
    raise ValueError(f"unknown transform {kind!r}; known: {', '.join(KINDS)}")
