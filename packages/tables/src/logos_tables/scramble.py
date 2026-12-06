"""The exposure column shuffled across rows, so that a read of the outcome against the other
columns holds no relation between the outcome and the real exposure."""

from __future__ import annotations

import numpy as np
import pandas as pd
from logos_contract.jobs import TableAsk

#: What a call answers when the ask wants a scrambled exposure and the table cannot give one.
SCRAMBLE_IMPOSSIBLE = (
    "scramble_impossible: the exposure or a column to scramble within is not in the table, so "
    "no scrambled read is possible"
)


def scrambled(frame: pd.DataFrame, column: str, within: list[str], seed: int) -> pd.DataFrame:
    """``frame`` with the values of ``column`` shuffled among the rows of each group of ``within``
    (every row is one group when ``within`` is empty). The seed fixes the shuffle."""
    rng = np.random.default_rng(seed)
    order = np.arange(len(frame))
    groups = frame.groupby(within, dropna=False).indices.values() if within else [order]
    for rows in groups:
        order[rows] = rng.permutation(rows)
    out = frame.copy()
    out[column] = frame[column].iloc[order].set_axis(frame.index)
    return out


def scrambled_for(frame: pd.DataFrame, ask: TableAsk) -> pd.DataFrame | None:
    """The frame ``ask`` reads: scrambled when it asks for that, None when it asks and the table
    cannot give it (no exposure named, or a column missing). Without the ask, ``frame`` itself."""
    if not ask.scramble_exposure:
        return frame
    names = [ask.exposure, *ask.scramble_within]
    if ask.exposure is None or any(n not in frame.columns for n in names):
        return None
    return scrambled(frame, ask.exposure, ask.scramble_within, ask.scramble_seed)
