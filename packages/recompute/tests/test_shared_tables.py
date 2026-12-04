"""One set of small tables with hard edges runs through both computations of a confirmatory
estimate, and the rows each reads and the estimate each gives must agree. A table is a directory of
``shared_tables``: the file as a researcher uploads it and ``spec.json``, the program and what the
table must show. The first path reads the file as the Platform does, profiles it into a data card
and builds the analysis; the second reads the file by its own code and rebuilds the rows from the
program and the release the card implies."""

import json
from pathlib import Path

import numpy as np
import pytest
from logos_analysis.program import prepare, run_program
from logos_contract import ProfileOptions
from logos_contract.artifacts import DataCard, DataSource, IndexedExperiment
from logos_contract.artifacts.dataset import NUMERIC_MEASURES
from logos_tables.checks import DataCheck
from logos_tables.profiling import profile
from logos_tables.reading import read_dataset
from logos_tables.recipe import RecipeStep, apply_recipe

from logos_recompute.core import (
    CONFIRMATION,
    FAMILIES,
    MATCH,
    Release,
    analysed_frame,
    clean,
    compare,
    read_table,
)

TABLES = Path(__file__).parent / "shared_tables"
NAMES = sorted(p.name for p in TABLES.iterdir() if p.is_dir())


def _program(spec: dict) -> dict:
    return {
        "experiment_id": "E1",
        "type": "analysis",
        "hypothesis_ids": ["H1"],
        "datasets": ["D1"],
        "baselines": [],
        "metrics": [],
        "controls": [],
        "plan_section": "## E1",
        "role": "primary",
        "rows": "all",
        **spec["program"],
    }


def _second_program(spec: dict) -> dict:
    """The program as the plan stores it."""
    return IndexedExperiment.model_validate(_program(spec)).model_dump(mode="json")


def first_path(directory: Path, spec: dict):
    """The analysis the pipeline builds from the file, and the estimate it gives."""
    loaded = read_dataset(directory / "table.csv", "table.csv")
    options = ProfileOptions(min_cell=spec.get("min_cell", 3))
    recipe = spec.get("recipe", {})
    steps = [RecipeStep(cites="a1", **step) for step in recipe.get("steps", [])]
    checks = {c["id"]: DataCheck.model_validate(c) for c in recipe.get("checks", [])}
    frame = apply_recipe(loaded.frame, steps, checks)
    variables = profile(frame.iloc[: spec.get("release_rows", len(frame))], loaded, options)
    card = DataCard(
        title="Shared",
        n_rows=len(frame),
        n_columns=len(variables),
        min_cell=options.min_cell,
        source=DataSource(filename="table.csv", format="csv", sha256="0" * 64),
        variables=variables,
    )
    analysis = prepare(IndexedExperiment.model_validate(_program(spec)), card, frame, 1)
    assert not isinstance(analysis, str), analysis
    return card, analysis, run_program(analysis).result


def second_path(directory: Path, spec: dict, card: DataCard):
    """The rows the independent script rebuilds from the same file, and its estimate. The release
    and the measures are what the Platform logs from the card."""
    recipe = spec.get("recipe", {})
    table = clean(read_table(directory / "table.csv"), recipe, recipe.get("checks", []))
    columns = [
        {
            "name": v.name,
            "kind": "numeric"
            if v.type == "numeric" or v.measure in NUMERIC_MEASURES
            else "categorical",
        }
        for v in card.variables
    ]
    release = Release(
        table.iloc[: spec.get("release_rows", len(table))],
        {"columns": columns, "min_cell": card.min_cell, "max_levels": 30},
        {v.name: v.measure for v in card.variables},
    )
    program = _second_program(spec)
    labels = np.full(len(table), CONFIRMATION)
    frame, program, dropped = analysed_frame(program, table, labels, release)
    return frame, FAMILIES[program["family"]](frame, program), dropped


@pytest.mark.parametrize("name", NAMES)
def test_both_paths_read_the_same_rows_and_give_the_same_estimate(name):
    directory = TABLES / name
    spec = json.loads((directory / "spec.json").read_text(encoding="utf-8"))
    card, analysis, first = first_path(directory, spec)
    frame, second, dropped = second_path(directory, spec, card)
    rows = compare(spec["program"]["family"], first.model_dump(), second)
    assert [r["field"] for r in rows if r["status"] != MATCH] == []
    assert {"value", "p_value", "n_used"} <= {r["field"] for r in rows}
    assert first.n_used == spec["n_used"] == second["n_used"]
    assert analysis.dropped_unseen_level == spec.get("dropped_unseen_level", 0) == dropped
    assert analysis.frame.index.equals(frame.index)


def test_a_rule_that_differs_between_the_paths_is_a_mismatch():
    # positive control: the second path's own frame with one row less is told apart
    directory = TABLES / "header_edges"
    spec = json.loads((directory / "spec.json").read_text(encoding="utf-8"))
    card, _, first = first_path(directory, spec)
    frame, *_ = second_path(directory, spec, card)
    short = FAMILIES[spec["program"]["family"]](frame.iloc[1:], _second_program(spec))
    rows = compare(spec["program"]["family"], first.model_dump(), short)
    assert [r["field"] for r in rows if r["status"] != MATCH]
