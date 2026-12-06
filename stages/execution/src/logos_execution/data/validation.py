"""The program of the external validation: the main program renamed to the validation source's
columns and labels, without the covariates the validation source does not have."""

from __future__ import annotations

from typing import Any

from logos_contract import DatasetSnapshot
from logos_contract.artifacts import IndexedExperiment, RowFilter, Transform
from logos_tables.harmonise import normalise_text


def pairs(snapshot: DatasetSnapshot, source_id: str) -> dict[str, dict[str, Any]]:
    """The harmonisation pair of each primary column, for the validation source."""
    for source in snapshot.sources:
        if source.get("id") == source_id:
            found = (source.get("harmonisation") or {}).get("pairs") or []
            return {p["primary_column"]: p for p in found}
    return {}


def _produced(program: IndexedExperiment) -> set[str]:
    return {t.into for t in program.transforms if t.into}


def validation_program(
    program: IndexedExperiment, external_validation_entry: dict[str, Any], snapshot: DatasetSnapshot
) -> tuple[IndexedExperiment | None, list[str]]:
    """The program on the validation source, and the notes that record how it was derived.

    A variable maps by the plan's ``column_map``; a filter column the map lacks maps by the
    snapshot's harmonisation pair, and the note says so. The covariates in ``unadjusted_for`` are
    dropped. Labels map through the pair's value map, then ``normalise_text``. The result is None,
    with a note naming the variable, when a variable cannot be mapped."""
    entry = external_validation_entry
    column_map: dict[str, str] = entry.get("column_map") or {}
    by_primary = pairs(snapshot, entry["source_id"])
    produced = _produced(program)
    notes: list[str] = []
    dropped = [c for c in program.covariates if c in set(entry.get("unadjusted_for") or [])]
    if dropped:
        notes.append(f"dropped the covariates {', '.join(dropped)}: the plan fits them unadjusted")
    covariates = [c for c in program.covariates if c not in dropped]
    filters = {f.variable for f in program.population}
    renamed: dict[str, str] = {}

    def mapped(name: str) -> str | None:
        if name in produced:
            return name
        if name in renamed:
            return renamed[name]
        if name in column_map:
            found = column_map[name]
            renamed[name] = found
            if found != name:
                notes.append(f"{name} is {found} in the validation source (the plan's column map)")
        elif name in filters and name in by_primary:
            found = by_primary[name]["validation_column"]
            renamed[name] = found
            notes.append(
                f"filter column {name} is {found} in the validation source "
                "(the snapshot's harmonisation pair)"
            )
        else:
            return None
        return renamed[name]

    def labels(name: str, values: list[str]) -> list[str]:
        value_map = {
            normalise_text(k): normalise_text(v)
            for k, v in (by_primary.get(name, {}).get("value_map") or {}).items()
        }
        return [value_map.get(normalise_text(v), normalise_text(v)) for v in values]

    def label(name: str, value: str | None) -> str | None:
        return None if value is None else labels(name, [value])[0]

    used = [
        *program.outcome,
        *program.exposure,
        *covariates,
        *(f.variable for f in program.population),
        *(v for t in program.transforms for v in t.variables),
    ]
    unmapped = [n for n in dict.fromkeys(used) if mapped(n) is None]
    if unmapped:
        notes.append(
            f"cannot map {', '.join(unmapped)} to the validation source: neither the plan's "
            "column map nor a filter pair names it"
        )
        return None, notes
    exposure = program.exposure[0] if program.exposure else None
    outcome = program.outcome[0] if program.outcome else None
    changes: dict[str, Any] = {
        "experiment_id": f"{program.hypothesis_ids[0]}-validation",
        "datasets": [entry["source_id"]],
        "rows": "all",
        "outcome": [mapped(n) for n in program.outcome],
        "exposure": [mapped(n) for n in program.exposure],
        "covariates": [mapped(n) for n in covariates],
        "population": [
            RowFilter(
                variable=mapped(f.variable),
                levels=labels(f.variable, f.levels),
                min=f.min,
                max=f.max,
            )
            for f in program.population
        ],
        "transforms": [
            Transform(
                kind=t.kind,
                variables=[mapped(v) for v in t.variables],
                levels=labels(t.variables[0], t.levels),
                into=t.into,
                cut=t.cut,
                against=labels(t.variables[0], t.against),
            )
            for t in program.transforms
        ],
        "reference_level": label(exposure, program.reference_level) if exposure else None,
        "event_level": label(outcome, program.event_level) if outcome else None,
    }
    return program.model_copy(update=changes), notes
