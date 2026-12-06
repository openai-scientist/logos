"""The negative control outcome: the main program with the outcome the plan names as one the
exposure should not affect. The program is derived by a fixed rule and the rule is recorded."""

from __future__ import annotations

from typing import Any

from logos_contract.artifacts import AnalysisFamily, DataCard, IndexedExperiment
from logos_contract.artifacts.dataset import NUMERIC_MEASURES
from logos_contract.handoff import DatasetSnapshot

from logos_execution.data.screen import near_copy_pairs


def control_problem(
    snapshot: DatasetSnapshot, program: IndexedExperiment, variable: str
) -> str | None:
    """Why ``variable`` cannot be a negative control of ``program``, or None. A key column and a
    near copy of the program's outcome or exposure track the exposure by construction, so an
    association with them says nothing about bias."""
    row = next((r for r in snapshot.dictionary if r.get("column") == variable), {})
    if row.get("role") == "key":
        return f"{variable} is a key column, so it cannot be a negative control"
    copies = near_copy_pairs(snapshot)
    if any(frozenset({variable, name}) in copies for name in (*program.outcome, *program.exposure)):
        return f"{variable} is a near copy of the outcome or the exposure, so it is no control"
    return None


def negative_control_program(
    program: IndexedExperiment, variable: str, card: DataCard
) -> tuple[IndexedExperiment, dict[str, Any]]:
    """The program with ``variable`` as its outcome.

    The rule: the transforms that make the old outcome go; a numeric control keeps the family,
    the covariates and the fallbacks; a categorical control is tested as a chi-square of the
    exposure by the control on the same population, with no covariate. ``card`` must describe
    ``variable``: its measure decides which of the two it is."""
    described = card.variable(variable)
    if described is None:
        raise ValueError(f"the card does not describe the negative control variable {variable}")
    hid = program.hypothesis_ids[0]
    old = set(program.outcome)
    kept, dropped = [], []
    for transform in program.transforms:
        written = {transform.into} if transform.into else set(transform.variables)
        (dropped if written & old else kept).append(transform)
    numeric = described.measure in NUMERIC_MEASURES
    changes: dict[str, Any] = {
        "experiment_id": f"{hid}-negative-control",
        "outcome": [variable],
        "transforms": kept,
        "event_level": None,
        "role": "exploratory",
        "plan_section": f"Hypothesis {hid} negative control",
    }
    if not numeric:
        changes |= {"family": AnalysisFamily.chi_square, "covariates": [], "fallbacks": []}
    derived = program.model_copy(update=changes)
    derivation = {
        "rule": "main program with the control as outcome; numeric keeps the family, "
        "categorical is a chi-square of exposure by outcome",
        "variable": variable,
        "kind": "numeric" if numeric else "categorical",
        "family": derived.family.value if derived.family else None,
        "dropped_transforms": [t.model_dump(mode="json") for t in dropped],
        "dropped_covariates": [] if numeric else list(program.covariates),
    }
    return derived, derivation
