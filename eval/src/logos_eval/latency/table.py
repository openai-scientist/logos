"""A seeded survey-shaped table of any size, for timing the stage's table computations.

It has the structure the checks read: numeric counts and scales, categorical columns of a few
levels, free-ish text, a unit column, blocks of columns that are missing together (skip logic) and
a mask that depends on another column (so ``missing_model`` has something to find). The values
carry no meaning; only the shape and the cost matter."""

from __future__ import annotations

import numpy as np
import pandas as pd


def survey_table(rows: int, columns: int, seed: int = 7) -> pd.DataFrame:
    """``rows`` x ``columns`` (the id column included), the same for the same arguments."""
    rng = np.random.default_rng(seed)
    data: dict[str, object] = {"respondent_id": np.arange(1, rows + 1)}
    n_numeric = max(1, (columns - 2) * 6 // 10)
    driver = rng.normal(size=rows)
    for i in range(n_numeric):
        kind = i % 3
        if kind == 0:  # a count
            values = rng.poisson(3 + i % 5, size=rows).astype(float)
        elif kind == 1:  # a 1..7 scale tied to the driver
            values = np.clip(np.round(4 + 1.2 * driver + rng.normal(size=rows)), 1, 7)
        else:  # a decimal
            values = np.round(rng.lognormal(3, 1, size=rows) + 2 * driver, 2)
        data[f"num_{i:03d}"] = values
    n_categorical = columns - 1 - n_numeric
    for i in range(n_categorical):
        levels = 2 + i % 9
        data[f"cat_{i:03d}"] = rng.choice([f"level {k}" for k in range(levels)], size=rows)
    data["country"] = rng.choice([f"country {k}" for k in range(40)], size=rows)
    frame = pd.DataFrame(data).iloc[:, :columns]
    names = [str(c) for c in frame.columns[1:]]
    for position, name in enumerate(names):
        share = (0.02, 0.08, 0.2, 0.35)[position % 4]
        if position % 5 == 0:  # missing more where the driver is high: a mask a model can find
            cut = np.quantile(driver, 1 - 2 * share)
            hole = (driver > cut) & (rng.random(rows) < 0.5)
        else:
            hole = rng.random(rows) < share
        frame.loc[hole, name] = np.nan
    block = names[: max(2, len(names) // 6)]  # one skip-logic block: missing together
    frame.loc[rng.random(rows) < 0.3, block] = np.nan
    return frame
