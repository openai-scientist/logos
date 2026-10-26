"""Counts over all rows that follow the card's missing values."""

from __future__ import annotations

import numpy as np
import pandas as pd
from logos_contract.artifacts import DataCard

from logos_tables.masks import settled_mask, valid_mask
from logos_tables.options import ProfileOptions
from logos_tables.reading import Loaded


def complete_cases(
    frame: pd.DataFrame,
    loaded: Loaded,
    card: DataCard,
    options: ProfileOptions,
    groups: list[list[str]],
) -> list[int]:
    """For each group of variable names, the rows valid on every variable of the group."""
    index = {v.name: i for i, v in enumerate(card.variables)}
    masks: dict[str, np.ndarray] = {}  # each column is parsed once per call
    counts = []
    for names in groups:
        everyone = np.ones(len(frame), dtype=bool)
        for name in names:
            if name not in masks:
                column = frame.iloc[:, index[name]]
                masks[name] = settled_mask(
                    column, card.variable(name), valid_mask(column, name, loaded, options)
                ).to_numpy()
            everyone &= masks[name]
        counts.append(int(everyone.sum()))
    return counts
