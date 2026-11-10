"""The validation source as the engine reads it: its table with normalised text, and a card that
describes the validation program's columns.

The validation program names the validation source's columns and labels. The card of the primary
table names the primary ones. The validation card is the primary card with each variable the
program reads renamed to its validation column and its labels mapped the way the program maps
them, so the program compiles on the validation rows as it did on the twin."""

from __future__ import annotations

import pandas as pd
from logos_contract import DatasetSnapshot
from logos_contract.artifacts import DataCard, IndexedExperiment
from logos_tables.harmonise import normalise_text

from logos_execution.data.validation import pairs


def prepared(frame: pd.DataFrame) -> pd.DataFrame:
    """The table with the text of every text cell normalised, as the program's labels are."""
    found = frame.copy()
    for column in found.columns:
        if found[column].dtype == object:
            found[column] = found[column].map(
                lambda cell: normalise_text(cell) if isinstance(cell, str) else cell
            )
    return found


def renames(
    program: IndexedExperiment, mapped: IndexedExperiment, unadjusted_for: list[str]
) -> dict[str, str]:
    """The validation column of each primary column the program reads, by position. The
    covariates the validation program left out (``unadjusted_for``) have none."""
    kept = [c for c in program.covariates if c not in set(unadjusted_for)]
    found: dict[str, str] = {}
    sides = [
        (program.outcome, mapped.outcome),
        (program.exposure, mapped.exposure),
        (kept, mapped.covariates),
        ([f.variable for f in program.population], [f.variable for f in mapped.population]),
    ]
    for old, new in sides:
        found |= dict(zip(old, new, strict=True))
    for before, after in zip(program.transforms, mapped.transforms, strict=True):
        found |= dict(zip(before.variables, after.variables, strict=True))
    return found


def validation_card(
    card: DataCard,
    columns: dict[str, str],
    snapshot: DatasetSnapshot,
    source_id: str,
) -> DataCard:
    """``card`` with each primary column of ``columns`` renamed to its validation column and its
    labels mapped through the pair's value map and ``normalise_text``."""
    by_pair = pairs(snapshot, source_id)
    variables = []
    for old, new in columns.items():
        variable = card.variable(old)
        if variable is None:
            continue
        value_map = {
            normalise_text(k): normalise_text(v)
            for k, v in (by_pair.get(old, {}).get("value_map") or {}).items()
        }
        values = [
            v.model_copy(
                update={"value": value_map.get(normalise_text(v.value), normalise_text(v.value))}
            )
            for v in variable.values
        ]
        variables.append(
            variable.model_copy(update={"name": new, "position": len(variables), "values": values})
        )
    return card.model_copy(update={"variables": variables, "n_columns": len(variables)})
