import json

import pandas as pd
import pytest
from logos_contract.jobs import TableAsk, TableCall, TableRecipe

from logos_tables.masks import as_missing
from logos_tables.ops import OPS, answer, answer_calls, stored
from logos_tables.recipe import frame_hash

RANGE = {
    "id": "pay_range",
    "kind": "range",
    "columns": ["pay"],
    "params": {"min": 0, "max": 1000},
    "source_mark": "model",
}
CUT = {"kind": "set_invalid_missing", "column": "pay", "cites": "check:pay_range"}


@pytest.fixture
def raw():
    """A table as a CSV reader gives it: every cell text, empty cells and NA tokens as text."""
    n = 40
    return pd.DataFrame(
        {
            "id": [str(i) for i in range(n)],
            "setting": ["Remote", "Office", "Hybrid", ""] * (n // 4),
            "pay": [str(100 + i * 10) if i % 9 else "99999" for i in range(n)],
            "years": [str(i % 7) for i in range(n)],
            "exp": [str(i % 7 + (1 if i % 5 else -1)) for i in range(n)],
            "sat": [str(i % 5) if i % 4 != 3 else "NA" for i in range(n)],
            "copy": [str(i % 5) if i % 4 != 3 else "NA" for i in range(n)],
            "quote": ["it’s fine", "it's fine"] * (n // 2),
        }
    )


def _calls() -> list[TableCall]:
    args = {
        "quality": {"min_cell": 5},
        "keys": {"columns": ["id", "absent"]},
        "hash": {},
        "missingness": {
            "numeric": ["pay", "years", "exp", "sat"],
            "high": 0.8,
            "low": 0.2,
            "min_cell": 5,
            "max_levels": 10,
        },
        "text_variants": {},
        "checks": {"checks": [RANGE]},
        "order_candidates": {
            "groups": {"years": ["years", "exp"]},
            "min_cell": 5,
            "violation_max": 0.3,
            "ordinal_max_levels": 3,
        },
        "recipe": {"steps": [{**CUT, "check_id": "pay_range"}], "checks": [RANGE]},
        "complete": {"groups": [["setting", "sat"], ["pay", "absent"]]},
        "leakage": {
            "outcome": "sat",
            "threshold": 0.95,
            "columns": ["setting", "pay", "copy", "absent"],
        },
        "overlap": {
            "column": "setting",
            "levels": ["Remote", "In person"],
            "numeric": False,
            "value_map": {"Office": "In person"},
        },
        "relations": {
            "columns": [
                {"name": "sat", "kind": "categorical"},
                {"name": "setting", "kind": "categorical", "levels": ["Remote", "Office"]},
            ],
            "related": ["sat", "setting"],
            "population": [{"variable": "years", "min": 0, "max": 5}],
            "min_cell": 5,
            "max_levels": 5,
        },
    }
    assert set(args) == set(OPS)  # every operation is exercised
    return [TableCall(op=op, args=a) for op, a in args.items()]


def test_every_answer_is_json_aggregates_of_the_table(raw):
    calls = _calls()
    answers = answer(raw, TableAsk(filename="t.csv", calls=calls))
    assert len(answers) == len(calls)
    by_op = {c.op: a for c, a in zip(calls, answers, strict=True)}
    json.dumps(answers, allow_nan=False)
    assert by_op["keys"]["keys"]["id"]["unique"] is True and "absent" not in by_op["keys"]["keys"]
    assert by_op["hash"]["rows"] == len(raw)
    assert by_op["checks"]["runs"]["pay_range"]["failing"] == 5
    assert by_op["complete"] == {"rows": 40, "complete": [30, 40]}
    assert by_op["text_variants"]["variants"][0]["columns"] == ["quote"]
    assert [f["column"] for f in by_op["leakage"]["flags"]] == ["copy"]
    # Remote and In person (Office mapped) of Remote, In person, Hybrid
    assert by_op["overlap"]["overlap"] == pytest.approx(0.6667)
    assert by_op["relations"]["n"] == 35 and by_op["relations"]["correlation"]["n_min"] > 0
    recipe = by_op["recipe"]
    assert recipe["hash"] == recipe["replayed_hash"] != by_op["hash"]["hash"]


def test_a_recipe_in_the_ask_cleans_the_table_before_every_call(raw):
    recipe = TableRecipe(steps=[{**CUT, "check_id": "pay_range"}], checks=[RANGE])
    call = TableCall(op="complete", args={"groups": [["pay"]]})
    (plain,) = answer(raw, TableAsk(filename="t.csv", calls=[call]))
    (clean,) = answer(raw, TableAsk(filename="t.csv", recipe=recipe, calls=[call]))
    assert plain["complete"] == [40] and clean["complete"] == [35]


def test_a_recipe_that_cannot_apply_answers_with_its_reason_and_no_value(raw):
    bad = TableRecipe(steps=[{**CUT, "check_id": "nope"}], checks=[RANGE])
    call = TableCall(op="hash", args={})
    (found,) = answer(raw, TableAsk(filename="t.csv", recipe=bad, calls=[call]))
    assert "nope" in found["error"]
    absent = TableCall(
        op="recipe",
        args={"steps": [{"kind": "cast", "column": "absent", "cites": "x", "type": "int"}]},
    )
    (failed,) = answer(raw, TableAsk(filename="t.csv", calls=[absent]))
    assert failed == {"error": "a step cannot be applied (KeyError)"}


def test_the_engine_and_a_runner_hash_the_same_table_alike(raw):
    """The engine stores the table as Parquet and reads it back; a runner reads the file. Both
    answer over ``stored``, so the hash does not depend on where the table lives."""
    engine = as_missing(pd.read_parquet(__import__("io").BytesIO(raw.to_parquet())))
    (here,) = answer_calls(engine, [TableCall(op="hash", args={})])
    (there,) = answer(raw, TableAsk(filename="t.csv", calls=[TableCall(op="hash", args={})]))
    assert here == there
    assert frame_hash(as_missing(stored(raw))) == here["hash"]
