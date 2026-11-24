"""Builders for analysis tests: a seeded survey table, its data card and an experiment row."""

from __future__ import annotations

import numpy as np
import pandas as pd
from logos_contract.artifacts import (
    DataCard,
    DataSource,
    IndexedExperiment,
    Split,
    Summary,
    ValueLabel,
    Variable,
)
from logos_tables.split import exploration_mask, mask_sha256

N_ROWS = 800
TRUE_EFFECT = 6.0
FILENAME = "survey.csv"
SEED = 11


def survey(n: int = N_ROWS, seed: int = 5) -> pd.DataFrame:
    """Outcome y = 10 + 6 * (group == b) + 0.5 * age + noise, 5% coded -99 (half as "-99.0")."""
    rng = np.random.default_rng(seed)
    group = rng.choice(["a", "b"], n)
    age = rng.normal(40, 10, n).round(1)
    y = 10 + TRUE_EFFECT * (group == "b") + 0.5 * age + rng.normal(0, 3, n)
    cells = [f"{v:.3f}" for v in y]
    for i in rng.choice(n, n // 20, replace=False):
        cells[i] = "-99" if i % 2 else "-99.0"
    liked = np.where(rng.random(n) < 0.3 + 0.2 * (group == "b"), "yes", "no")
    return pd.DataFrame({"group": group, "age": age.astype(str), "y": cells, "liked": liked})


def _variable(name: str, position: int, measure: str, values=(), missing=()) -> Variable:
    return Variable(
        name=name,
        position=position,
        type="numeric" if measure == "scale" else "string",
        measure=measure,
        measure_source="code",
        values=[ValueLabel(value=v) for v in values],
        missing_values=list(missing),
        summary=Summary(n_valid=N_ROWS, n_missing=0),
    )


def make_card(
    sha256: str, n_rows: int = N_ROWS, min_cell: int = 5, digest: bool = True
) -> DataCard:
    split = Split(seed=SEED, exploration_fraction=0.3, n_exploration=0, n_confirmation=0)
    mask = exploration_mask(n_rows, split)
    split = split.model_copy(
        update={
            "n_exploration": int(mask.sum()),
            "n_confirmation": int((~mask).sum()),
            "mask_sha256": mask_sha256(mask) if digest else None,
        }
    )
    return DataCard(
        title="Survey",
        n_rows=n_rows,
        n_columns=4,
        min_cell=min_cell,
        source=DataSource(filename=FILENAME, format="csv", sha256=sha256),
        variables=[
            _variable("group", 0, "nominal", ["a", "b"]),
            _variable("age", 1, "scale"),
            _variable("y", 2, "scale", missing=["-99"]),
            _variable("liked", 3, "nominal", ["no", "yes"]),
        ],
        split=split,
    )


def experiment(experiment_id: str = "E1", **changes) -> IndexedExperiment:
    fields = {
        "experiment_id": experiment_id,
        "type": "analysis",
        "hypothesis_ids": ["H1"],
        "datasets": ["D1"],
        "baselines": [],
        "metrics": [],
        "controls": [],
        "plan_section": "## E1",
        "role": "primary",
        "family": "mean_difference",
        "outcome": ["y"],
        "exposure": ["group"],
        "reference_level": "a",
        "rows": "confirmation",
    }
    return IndexedExperiment(**(fields | changes))
