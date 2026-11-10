import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from logos_contract.jobs import TableAsk, TableCall

from logos_tables.dominance import MAX_BLOCKS
from logos_tables.firewall import answer_screened
from logos_tables.ops import OPS
from logos_tables.relations import UNKNOWN_COLUMN
from logos_tables.split import split_labels

FIXTURES = Path(__file__).parent / "fixtures"
REFERENCE = json.loads((FIXTURES / "dominance_reference.json").read_text())
DATA = pd.read_csv(FIXTURES / "dominance_reference.csv")
SHA = "ab" * 32
ALL_ROWS = {
    "seed_sha256": SHA,
    "fractions": {"exploration": 1.0, "confirmation": 0.0},
    "parts": ["exploration"],
}
# the weights against domir: the same least squares fits, so only rounding differs
TOLERANCE = 1e-5


def scenario_table(name: str) -> pd.DataFrame:
    table = DATA[DATA["scenario"] == name].dropna(axis=1, how="all")
    return table.drop(columns="scenario").reset_index(drop=True)


def as_columns(names: str | list[str], table: pd.DataFrame) -> list[dict]:
    names = [names] if isinstance(names, str) else names
    return [
        {"name": n, "kind": "numeric" if pd.api.types.is_numeric_dtype(table[n]) else "categorical"}
        for n in names
    ]


def args_of(name: str, table: pd.DataFrame, **more) -> dict:
    return {
        "outcome": {"name": "y", "kind": "numeric"},
        "blocks": [
            {"name": block, "columns": as_columns(cols, table)}
            for block, cols in REFERENCE["scenarios"][name]["blocks"].items()
        ],
        "rows": ALL_ROWS,
        **more,
    }


def run(table: pd.DataFrame, args: dict) -> dict:
    return OPS["dominance"](table, args)["dominance"]


def test_the_generator_hash_is_the_fixture_s():
    digest = hashlib.sha256((FIXTURES / "dominance_reference.R").read_bytes()).hexdigest()
    assert REFERENCE["provenance"]["generator_sha256"] == digest
    assert REFERENCE["provenance"]["domir_version"] == "1.3.0"


@pytest.mark.parametrize("name", list(REFERENCE["scenarios"]))
def test_the_weights_equal_domir_and_sum_to_the_full_model_r_squared(name):
    expected = REFERENCE["scenarios"][name]
    table = scenario_table(name)
    found = run(table, args_of(name, table, draws=20))
    assert found["n_rows"] == len(table)
    assert found["r2"] == pytest.approx(expected["r2"], abs=TOLERANCE)
    by_name = {b["name"]: b for b in found["blocks"]}
    for block, weight in expected["weights"].items():
        assert by_name[block]["weight"] == pytest.approx(weight, abs=TOLERANCE)
    assert sum(b["weight"] for b in found["blocks"]) == pytest.approx(found["r2"], abs=1e-5)


def test_intervals_and_rank_probabilities_follow_the_weights():
    table = scenario_table("four_blocks")
    args = args_of("four_blocks", table, draws=300, seed=7)
    found = run(table, args)
    assert found["draws"] == 300
    blocks = {b["name"]: b for b in found["blocks"]}
    for block in blocks.values():
        assert block["ci_low"] <= block["weight"] <= block["ci_high"]
        assert sum(block["rank_probability"]) == pytest.approx(1.0, abs=1e-5)
    assert blocks["A"]["rank_probability"][0] > 0.9
    # the same seed gives the same answer, another seed another draw
    assert run(table, args) == found
    assert run(table, {**args, "seed": 8}) != found


def test_a_repeated_unit_widens_the_interval_of_a_unit_level_factor():
    rng = np.random.default_rng(3)
    units = 40
    frame = pd.DataFrame({"u": np.repeat(np.arange(units), 10)})
    shared = np.repeat(rng.normal(size=units), 10)
    frame["a"] = shared
    frame["b"] = rng.normal(size=len(frame))
    frame["y"] = 0.5 * shared + frame["b"] + rng.normal(size=len(frame))
    base = {
        "outcome": {"name": "y", "kind": "numeric"},
        "blocks": [
            {"name": "A", "columns": [{"name": "a", "kind": "numeric"}]},
            {"name": "B", "columns": [{"name": "b", "kind": "numeric"}]},
        ],
        "rows": {**ALL_ROWS, "unit_column": "u"},
        "draws": 300,
    }
    by_row = run(frame, base)["blocks"][0]
    by_unit = run(frame, {**base, "unit": "u"})["blocks"][0]
    assert by_unit["ci_high"] - by_unit["ci_low"] > by_row["ci_high"] - by_row["ci_low"]


def test_more_than_eight_blocks_are_refused_and_eight_run():
    table = scenario_table("eight_blocks")
    args = args_of("eight_blocks", table, draws=1)
    assert len(args["blocks"]) == MAX_BLOCKS
    assert "blocks" in run(table, args)
    extra = {"name": "B9", "columns": args["blocks"][0]["columns"]}
    refused = run(table, {**args, "blocks": [*args["blocks"], extra]})
    assert refused == {"reason": "too_many_blocks", "n_blocks": 9}


def test_only_the_exploration_part_may_be_read():
    table = scenario_table("four_blocks")
    halves = {**ALL_ROWS, "fractions": {"exploration": 0.5, "confirmation": 0.5}}
    ran = run(table, args_of("four_blocks", table, draws=1, rows=halves))
    labels = split_labels(len(table), SHA, halves["fractions"])
    assert ran["n_rows"] == int((labels == 0).sum()) < len(table)  # positive control
    for parts in (["confirmation"], ["exploration", "confirmation"], ["reserve"]):
        asked = args_of("four_blocks", table, rows={**halves, "parts": parts})
        assert run(table, asked) == {"reason": "exploration_rows_only"}
    absent = {k: v for k, v in args_of("four_blocks", table).items() if k != "rows"}
    with pytest.raises(ValueError):
        OPS["dominance"](table, absent)


def test_the_answer_passes_the_output_firewall():
    table = scenario_table("categorical_block")

    def ask(**more) -> TableAsk:
        call = TableCall(op="dominance", args=args_of("categorical_block", table, **more))
        return TableAsk(filename="t.csv", calls=[call], unsealed=True)

    (screened,) = answer_screened(table, ask(draws=5))
    found = screened["dominance"]
    assert set(found) == {"outcome", "n_rows", "n_blocks", "r2", "draws", "seed", "blocks"}
    assert set(found["blocks"][0]) == {"name", "weight", "ci_low", "ci_high", "rank_probability"}
    reserve = {**ALL_ROWS, "parts": ["reserve"]}
    (refused,) = answer_screened(table, ask(rows=reserve))
    assert refused == {"dominance": {"reason": "exploration_rows_only"}}


def test_a_flat_outcome_and_a_missing_column_say_why():
    table = scenario_table("categorical_block")
    flat = table.assign(y=1.0)
    assert run(flat, args_of("categorical_block", flat))["reason"] == "constant"
    assert run(table, args_of("categorical_block", table, max_levels=3))["reason"] == "many_levels"
    args = args_of("categorical_block", table)
    args["outcome"]["name"] = "absent"
    assert OPS["dominance"](table, args) == {"error": UNKNOWN_COLUMN}
