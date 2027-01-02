"""The splits of the sandbox's harness, run on a small table: a grouped split by time is forward
chaining (live run C01: sample codes recur over the collection order, and the old grouped split
trained on rows after the scoring rows, failing its own check L3.1)."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd

import logos_design

SOURCE = (Path(logos_design.__file__).parent / "sandbox" / "harness.py").read_text("utf-8")


def _functions(plan: dict, table: pd.DataFrame) -> dict:
    tree = ast.parse(SOURCE)
    wanted = [n for n in tree.body if isinstance(n, ast.FunctionDef)
              and n.name in ("splits", "order_key", "unit_key", "unit_columns", "unit_codes",
                             "main_unit", "ids", "together", "known")]  # fmt: skip
    scope = {"np": np, "pd": pd, "PLAN": plan, "TABLE": table}
    exec(compile(ast.Module(body=wanted, type_ignores=[]), "harness", "exec"), scope)  # noqa: S102
    return scope


def test_a_grouped_split_by_time_learns_only_from_rows_before_the_origin():
    # 40 rows in collection order; 12 sample codes, several recurring later in the file
    codes = [f"s{(i * 7) % 12}" for i in range(40)]
    table = pd.DataFrame({"code": codes, "x": np.arange(40)})
    plan = {"scheme": "rolling_origin_grouped", "seed_base": 1, "origins": 3,
            "group_by": ["code"], "time_by": [], "kind": "binary"}  # fmt: skip
    scope = _functions(plan, table)
    made = scope["splits"](np.zeros(40))
    assert made
    for _, _, _, train, test in made:
        assert len(test)
        assert train.max() < test.min()  # L3.1: every training row before every scoring row
        assert not set(table.code.iloc[train]) & set(table.code.iloc[test])  # L3.2


def test_a_split_by_time_keeps_the_rows_of_one_time_on_one_side():
    """Seven stations measured each day: cut by rows alone, a day was learned from and scored."""
    days = np.repeat(np.arange(20), 7)
    plan = {"scheme": "rolling_origin", "seed_base": 1, "origins": 5, "time_by": ["day"],
            "kind": "continuous"}  # fmt: skip
    order = np.random.default_rng(1).permutation(140)
    made = _functions(plan, pd.DataFrame({"day": days[order]}))["splits"](np.zeros(140))
    assert len(made) == 5 and sum(len(test) for *_, test in made) > 100
    for *_, train, test in made:
        assert days[order][train].max() < days[order][test].min()


def test_a_split_by_time_without_ties_cuts_even_parts():
    plan = {"scheme": "rolling_origin", "seed_base": 1, "origins": 4, "time_by": ["t"],
            "kind": "continuous"}  # fmt: skip
    made = _functions(plan, pd.DataFrame({"t": np.arange(23)}))["splits"](np.zeros(23))
    assert [len(test) for *_, test in made] == [5, 5, 4, 4]
