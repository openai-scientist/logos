import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from logos_contract.jobs import TableAsk, TableCall

from logos_tables.collinearity import VIF_CAP
from logos_tables.firewall import answer_screened
from logos_tables.ops import OPS
from logos_tables.relations import UNKNOWN_COLUMN
from logos_tables.tiers import InfoTier, refused_before_unseal, tier_of

REFERENCE = json.loads(
    (Path(__file__).parent / "fixtures" / "collinearity_reference.json").read_text(encoding="utf-8")
)


def column(name: str, kind: str = "numeric") -> dict:
    return {"name": name, "kind": kind}


def args(exposure: str, covariates: list[str], **more) -> dict:
    return {
        "exposure": column(exposure),
        "covariates": [column(c, "categorical" if c == "group" else "numeric") for c in covariates],
        "min_cell": 5,
        "max_levels": 30,
        **more,
    }


def run(frame: pd.DataFrame, call_args: dict) -> dict:
    return OPS["collinearity"](frame, call_args)["collinearity"]


@pytest.mark.parametrize("case", REFERENCE["cases"], ids=lambda c: "+".join(c["vif"]))
def test_each_factor_matches_statsmodels(case):
    names = [*case["numeric"], *case["categorical"]]
    found = run(pd.DataFrame(REFERENCE["table"]), args(names[0], names[1:]))
    got = {v["column"]: v["vif"] for v in found["vif"]}
    assert set(got) == set(case["vif"]) and found["n"] == len(REFERENCE["table"]["base"])
    for name, expected in case["vif"].items():
        assert got[name] == pytest.approx(expected, rel=1e-5), name


def test_an_exact_copy_has_a_finite_factor_and_independent_columns_stay_low():
    rng = np.random.default_rng(1)
    frame = pd.DataFrame({"a": rng.normal(size=60), "free": rng.normal(size=60)})
    frame["copy"] = frame["a"] * 2 + 1
    copied = {v["column"]: v["vif"] for v in run(frame, args("a", ["copy", "free"]))["vif"]}
    assert copied["a"] == copied["copy"] == VIF_CAP and copied["free"] < 1.5
    free = {v["column"]: v["vif"] for v in run(frame, args("a", ["free"]))["vif"]}
    assert max(free.values()) < 1.5


def test_constant_and_many_level_columns_are_left_out_with_a_reason():
    frame = pd.DataFrame(
        {"a": np.arange(40.0) % 7, "b": np.arange(40.0) % 5, "flat": 1.0, "group": list("ab") * 20}
    )
    call = args("a", ["b", "flat", "group"], max_levels=2)
    assert [s["column"] for s in run(frame, call)["skipped"]] == ["flat"]
    wide = pd.DataFrame({**frame, "group": [f"g{i}" for i in range(40)]})
    found = run(wide, call)
    assert {(s["column"], s["reason"]) for s in found["skipped"]} == {
        ("flat", "constant"),
        ("group", "many_levels"),
    }
    assert [v["column"] for v in found["vif"]] == ["a", "b"]


def test_too_few_complete_rows_is_a_reason_not_a_number():
    frame = pd.DataFrame({"a": [1.0, 2, 3, 4], "b": [2.0, 1, 4, 3]})
    found = run(frame, args("a", ["b"]))
    assert found["reason"] == "too_few_rows" and found["vif"] == []


def test_an_unknown_column_is_an_error():
    assert OPS["collinearity"](pd.DataFrame({"a": [1.0]}), args("a", ["zz"])) == {
        "error": UNKNOWN_COLUMN
    }


def test_the_call_reads_no_outcome_so_it_runs_before_unseal():
    call = TableCall(op="collinearity", args=args("a", ["b", "c"]))
    assert tier_of(call, outcome="y", exposure="a") == InfoTier.I1
    ask = TableAsk(filename="t.csv", calls=[call], outcome="y", exposure="a", unsealed=False)
    assert refused_before_unseal(ask) == [False]
    # positive control: the same reads with the outcome among them are an outcome read
    named = TableCall(op="collinearity", args=args("a", ["y"]))
    assert tier_of(named, outcome="y", exposure="a") == InfoTier.I4


def test_the_answer_passes_the_output_firewall():
    frame = pd.DataFrame(REFERENCE["table"])
    call = TableCall(op="collinearity", args=args("base", ["copy", "free"]))
    ask = TableAsk(filename="t.csv", calls=[call], outcome="y", exposure="base")
    (answer,) = answer_screened(frame, ask)
    assert "error" not in answer and len(answer["collinearity"]["vif"]) == 3
