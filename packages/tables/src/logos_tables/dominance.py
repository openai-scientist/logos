"""Which declared block of predictors explains most of one numeric outcome.

The operation takes an outcome and at most ``MAX_BLOCKS`` blocks of columns that the caller named
beforehand; a block is a list of columns, and the dummies of a categorical column are one block. It
fits the linear model of the outcome on every subset of blocks (an intercept and the columns of
the blocks) and answers the general dominance weight of each block: the mean over the subset sizes
of the mean gain in R squared when the block joins a subset of that size without it (Budescu 1993;
Azen and Budescu 2003). The weights equal the LMG shares of Gromping (2007) and sum to the R
squared of the model with every block. A weight says how much of the outcome's variance a block
adds, on average, to the others. It is not an effect and not a cause.

The answer also holds a percentile interval of each weight and the probability of each rank over
bootstrap draws of the rows (of the units, when the table names a repeated unit). The operation
reads only the exploration rows of the split, so a confirmation row stays out. Only counts, shares
and block names leave."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from logos_tables.relations import (
    DECIMALS,
    UNKNOWN_COLUMN,
    Column,
    Rows,
    _numbers,
    _part_rows,
    _texts,
)

Answer = dict[str, Any]

MAX_BLOCKS = 8
MAX_DRAWS = 2000
TOO_FEW_ROWS = "too_few_rows"
CONSTANT = "constant"
MANY_LEVELS = "many_levels"
TOO_MANY_BLOCKS = "too_many_blocks"
TOO_FEW_BLOCKS = "too_few_blocks"
EXPLORATION_ONLY = "exploration_rows_only"
EXPLORATION = "exploration"
LOW, HIGH = 2.5, 97.5  # the percentile interval is 95%


class Block(BaseModel):
    name: str
    columns: list[Column]


class DominanceArgs(BaseModel):
    outcome: Column  # numeric
    blocks: list[Block]
    rows: Rows  # required: only the exploration part may be read
    unit: str | None = None  # the column whose values name the repeated units
    max_levels: int = Field(default=10, ge=2)  # most levels of a categorical column
    draws: int = Field(default=200, ge=1, le=MAX_DRAWS)
    seed: int = 0


def _design(rows: pd.DataFrame, block: Block, max_levels: int) -> list[np.ndarray] | None:
    """The columns of a block as numbers: a numeric column as it is, a categorical column as the
    indicators of its levels but the first; None when a categorical column has too many levels."""
    out: list[np.ndarray] = []
    for column in block.columns:
        if column.kind == "numeric":
            out.append(_numbers(rows[column.name], column.missing).to_numpy(dtype=float))
            continue
        cells = _texts(rows[column.name], column.missing)
        levels = column.levels or sorted(cells.dropna().unique())
        if len(levels) > max_levels:
            return None
        out.extend((cells == level).to_numpy(dtype=float) for level in levels[1:])
    return out


def _complete(rows: pd.DataFrame, a: DominanceArgs) -> pd.DataFrame:
    """The rows in which the outcome, every column of every block and the unit are filled."""
    keep = pd.Series(True, index=rows.index)
    keep &= _numbers(rows[a.outcome.name], a.outcome.missing).notna()
    for block in a.blocks:
        for column in block.columns:
            if column.kind == "numeric":
                cells = _numbers(rows[column.name], column.missing)
            else:
                cells = _texts(rows[column.name], column.missing)
            keep &= cells.notna()
    if a.unit is not None:
        keep &= _texts(rows[a.unit], []).notna()
    return rows[keep]


def _subset_masks(k: int) -> tuple[np.ndarray, list[list[tuple[np.ndarray, np.ndarray]]]]:
    """For each block, per subset size, the subsets without it and the same subsets with it
    (as indices of the 2^k subsets, a subset being a bit mask)."""
    masks = np.arange(1 << k)
    sizes = np.array([bin(m).count("1") for m in masks])
    pairs: list[list[tuple[np.ndarray, np.ndarray]]] = []
    for j in range(k):
        bit = 1 << j
        per_size = []
        for size in range(k):
            without = masks[((masks & bit) == 0) & (sizes == size)]
            per_size.append((without, without | bit))
        pairs.append(per_size)
    return masks, pairs


def _r_squared(gram: np.ndarray, spans: list[np.ndarray], masks: np.ndarray) -> np.ndarray:
    """R squared of the least squares fit on each subset, from the weighted cross-products:
    ``gram`` over the columns then the outcome last, ``spans`` the column positions of each
    block. A rank-deficient subset uses the minimum-norm solution, which has the same fit."""
    total = gram[-1, -1]
    out = np.zeros(len(masks))
    for m in masks[1:]:
        cols = np.concatenate([spans[j] for j in range(len(spans)) if m >> j & 1])
        if len(cols) == 0:
            continue
        s = gram[cols, -1]
        beta = np.linalg.lstsq(gram[np.ix_(cols, cols)], s, rcond=1e-10)[0]
        out[m] = min(1.0, max(0.0, float(s @ beta) / total))
    return out


def _weights(
    data: np.ndarray, w: np.ndarray, spans: list[np.ndarray], masks: np.ndarray, pairs: Any
) -> tuple[np.ndarray, float]:
    """The general dominance weight of each block and the R squared of the full model, with the
    rows weighted by ``w`` (the number of times a bootstrap draw took each)."""
    centred = data - (w @ data) / w.sum()
    gram = centred.T @ (w[:, None] * centred)
    if gram[-1, -1] <= 0.0:
        return np.zeros(len(spans)), 0.0
    r2 = _r_squared(gram, spans, masks)
    weights = np.array(
        [np.mean([np.mean(r2[with_] - r2[without]) for without, with_ in per]) for per in pairs]
    )
    return weights, float(r2[-1])


def dominance(frame: pd.DataFrame, args: dict[str, Any]) -> Answer:
    """The operation ``dominance``: the general dominance weight of each block with its interval
    and rank probabilities, or the fixed reason it is not defined."""
    a = DominanceArgs.model_validate(args)
    if len(a.blocks) > MAX_BLOCKS:
        return {"dominance": {"reason": TOO_MANY_BLOCKS, "n_blocks": len(a.blocks)}}
    if len(a.blocks) < 2:
        return {"dominance": {"reason": TOO_FEW_BLOCKS, "n_blocks": len(a.blocks)}}
    if a.rows.parts != [EXPLORATION]:
        return {"dominance": {"reason": EXPLORATION_ONLY}}
    named = {a.outcome.name, *(c.name for b in a.blocks for c in b.columns)}
    if a.unit is not None:
        named.add(a.unit)
    if not named <= {str(c) for c in frame.columns}:
        return {"error": UNKNOWN_COLUMN}
    rows = _complete(_part_rows(frame, a.rows), a)
    base: Answer = {"outcome": a.outcome.name, "n_rows": len(rows), "n_blocks": len(a.blocks)}
    columns: list[np.ndarray] = []
    spans: list[np.ndarray] = []
    for block in a.blocks:
        design = _design(rows, block, a.max_levels)
        if design is None:
            return {"dominance": {**base, "reason": MANY_LEVELS}}
        spans.append(np.arange(len(columns), len(columns) + len(design)))
        columns.extend(design)
    if len(rows) <= len(columns) + 1:
        return {"dominance": {**base, "reason": TOO_FEW_ROWS}}
    outcome = _numbers(rows[a.outcome.name], a.outcome.missing).to_numpy(dtype=float)
    data = np.column_stack([*columns, outcome])
    masks, pairs = _subset_masks(len(a.blocks))
    n = len(rows)
    weights, full = _weights(data, np.ones(n), spans, masks, pairs)
    if full == 0.0 and not weights.any():
        return {"dominance": {**base, "reason": CONSTANT}}
    rng = np.random.default_rng(a.seed)
    if a.unit is not None:
        codes, labels = pd.factorize(_texts(rows[a.unit], []))
        units = len(labels)
    drawn = np.zeros((a.draws, len(a.blocks)))
    for d in range(a.draws):
        if a.unit is None:
            w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        else:
            w = np.bincount(rng.integers(0, units, units), minlength=units).astype(float)[codes]
        drawn[d] = _weights(data, w, spans, masks, pairs)[0]
    ranks = (-drawn).argsort(axis=1).argsort(axis=1)  # 0 is the largest weight
    low, high = np.percentile(drawn, [LOW, HIGH], axis=0)
    blocks = [
        {
            "name": block.name,
            "weight": round(float(weights[j]), DECIMALS),
            "ci_low": round(float(low[j]), DECIMALS),
            "ci_high": round(float(high[j]), DECIMALS),
            "rank_probability": [
                round(float((ranks[:, j] == r).mean()), DECIMALS) for r in range(len(a.blocks))
            ],
        }
        for j, block in enumerate(a.blocks)
    ]
    return {
        "dominance": {
            **base,
            "r2": round(full, DECIMALS),
            "draws": a.draws,
            "seed": a.seed,
            "blocks": blocks,
        }
    }
