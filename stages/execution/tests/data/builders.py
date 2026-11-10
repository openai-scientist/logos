"""Synthetic tables, cards and programs for the data-side tests. No survey row is used."""

from __future__ import annotations

import numpy as np
import pandas as pd
from logos_contract.artifacts import (
    DataCard,
    DataSource,
    IndexedExperiment,
    Summary,
    ValueLabel,
    Variable,
)


def variable(name: str, position: int, measure: str, values: tuple[str, ...] = ()) -> Variable:
    return Variable(
        name=name,
        position=position,
        type="numeric" if measure == "scale" else "string",
        measure=measure,
        measure_source="code",
        values=[ValueLabel(value=v) for v in values],
        summary=Summary(n_valid=1, n_missing=0),
    )


def card(*variables: Variable, min_cell: int = 5) -> DataCard:
    return DataCard(
        title="synthetic",
        n_rows=1000,
        n_columns=len(variables),
        min_cell=min_cell,
        source=DataSource(filename="synthetic.csv", format="csv", sha256="0" * 64),
        variables=list(variables),
    )


def program(experiment_id: str = "H1-main", **changes) -> IndexedExperiment:
    fields = {
        "experiment_id": experiment_id,
        "type": "analysis",
        "hypothesis_ids": ["H1"],
        "datasets": ["primary"],
        "baselines": [],
        "metrics": [],
        "controls": [],
        "plan_section": "Hypothesis H1",
        "role": "primary",
        "family": "linear_regression",
        "outcome": ["y"],
        "exposure": ["group"],
        "reference_level": "a",
        "rows": "all",
    }
    return IndexedExperiment(**(fields | changes))


def survey_card() -> DataCard:
    return card(
        variable("group", 0, "nominal", ("a", "b")),
        variable("age", 1, "scale"),
        variable("y", 2, "scale"),
        variable("site", 3, "nominal", ("n", "s", "e")),
    )


def survey(
    n: int = 2000, effect: float = 0.0, seed: int = 1, interaction: tuple[str, float] | None = None
) -> pd.DataFrame:
    """y = effect * (group == b) + 0.1 * age + noise; with ``interaction`` = (site level, size)
    the effect of group differs by that size in that site."""
    rng = np.random.default_rng(seed)
    group = rng.choice(["a", "b"], n)
    age = rng.normal(0, 1, n).round(3)
    site = rng.choice(["n", "s", "e"], n)
    y = effect * (group == "b") + 0.1 * age + rng.normal(0, 1, n)
    if interaction is not None:
        level, size = interaction
        y = y + size * ((group == "b") & (site == level))
    return pd.DataFrame({"group": group, "age": age, "y": y.round(4), "site": site})
