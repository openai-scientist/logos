import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from logos_contract.jobs import TableAsk, TableCall

from logos_tables.covariate_screen import CovariateScreenArgs
from logos_tables.firewall import answer_screened
from logos_tables.ops import OPS, answer_calls
from logos_tables.relations import UNKNOWN_COLUMN
from logos_tables.split import CONFIRMATION, split_labels

REFERENCE = json.loads(
    (Path(__file__).parent / "fixtures" / "covariate_screen_reference.json").read_text(
        encoding="utf-8"
    )
)
NUMERIC = {"age", "income", "noise"}


def reference_table() -> pd.DataFrame:
    return pd.DataFrame(REFERENCE["table"])


def column(name: str) -> dict:
    return {"name": name, "kind": "numeric" if name in NUMERIC else "categorical"}


def screen(frame: pd.DataFrame, exposure: str, candidates: list[str], **more) -> dict:
    args = {
        "exposure": column(exposure),
        "candidates": [column(c) for c in candidates],
        "min_cell": 5,
        "max_levels": 30,
        **more,
    }
    return OPS["covariate_screen"](frame, args)["covariate_screen"]


@pytest.mark.parametrize(
    "case", REFERENCE["cases"], ids=lambda c: f"{c['exposure']}~{c['candidate']}"
)
def test_each_pair_matches_statsmodels(case):
    found = screen(reference_table(), case["exposure"], [case["candidate"]])
    assert found["skipped"] == []
    (test,) = found["tests"]
    assert test["column"] == case["candidate"] and test["n"] == case["n"]
    assert test["p_value"] == pytest.approx(case["p_value"], rel=1e-6, abs=1e-12)


def test_every_candidate_is_answered_in_one_call_in_the_order_asked():
    wanted = ["income", "noise", "smoker", "region"]
    found = screen(reference_table(), "age", wanted)
    assert [t["column"] for t in found["tests"]] == wanted
    expected = {c["candidate"]: c["p_value"] for c in REFERENCE["cases"] if c["exposure"] == "age"}
    for test in found["tests"]:
        assert test["p_value"] == pytest.approx(expected[test["column"]], rel=1e-6, abs=1e-12)


def test_the_answer_does_not_depend_on_a_column_the_call_does_not_name():
    frame = reference_table()
    other = frame.copy()
    other["tier"] = np.random.default_rng(0).permutation(other["tier"].to_numpy())
    other["noise"] = other["noise"].iloc[::-1].to_numpy()
    assert screen(frame, "age", ["income", "smoker"]) == screen(other, "age", ["income", "smoker"])


def test_the_arguments_have_no_outcome_field():
    assert set(CovariateScreenArgs.model_fields) == {
        "exposure",
        "candidates",
        "min_cell",
        "max_levels",
        "filled_min",
        "rows",
    }


def test_with_rows_a_confirmation_row_is_never_read():
    frame = reference_table()
    sha = "ab" * 32
    fractions = {"exploration": 0.5, "confirmation": 0.3, "reserve": 0.2}
    rows = {"seed_sha256": sha, "fractions": fractions, "parts": ["exploration", "reserve"]}
    held = split_labels(len(frame), sha, fractions, None) == CONFIRMATION
    assert held.sum() > 50
    changed = frame.copy()
    # the confirmation rows of the candidate become a copy of the exposure: a read of them shows
    changed.loc[held, "income"] = changed.loc[held, "age"]
    assert screen(frame, "age", ["income"], rows=rows) == screen(
        changed, "age", ["income"], rows=rows
    )
    assert screen(frame, "age", ["income"]) != screen(changed, "age", ["income"])


def test_a_column_that_cannot_adjust_is_left_out_with_its_reason():
    n = 60
    rng = np.random.default_rng(3)
    frame = pd.DataFrame(
        {
            "x": rng.normal(size=n),
            "mostly": [1.0] * 10 + [np.nan] * 50,
            "flat": [7.0] * n,
            "many": [f"level{i}" for i in range(n)],
            "ok": rng.normal(size=n),
        }
    )
    kinds = {"x": "numeric", "mostly": "numeric", "flat": "numeric", "many": "categorical"}
    args = {
        "exposure": {"name": "x", "kind": "numeric"},
        "candidates": [{"name": c, "kind": kinds.get(c, "numeric")} for c in frame.columns[1:]],
        "min_cell": 5,
        "max_levels": 30,
    }
    found = OPS["covariate_screen"](frame, args)["covariate_screen"]
    assert {s["column"]: s["reason"] for s in found["skipped"]} == {
        "mostly": "mostly_missing",
        "flat": "constant",
        "many": "many_levels",
    }
    assert [t["column"] for t in found["tests"]] == ["ok"]


def test_a_pair_with_too_few_complete_rows_is_not_tested():
    # each column is filled in half the rows, but no row holds both
    frame = pd.DataFrame(
        {"x": [1.0, 2, 3, 4, np.nan, np.nan, np.nan, np.nan], "c": [np.nan] * 4 + [1.0, 2, 3, 4]}
    )
    found = screen_numeric(frame, "x", ["c"])
    assert found["tests"] == [] and found["skipped"] == [{"column": "c", "reason": "too_few_rows"}]
    frame["c"] = [1.0, 2, 3, 5, 5, 6, 7, 8]  # four rows hold both
    found = screen_numeric(frame, "x", ["c"], min_cell=5)
    assert found["skipped"] == [{"column": "c", "reason": "too_few_rows"}]
    found = screen_numeric(frame, "x", ["c"], min_cell=4)
    assert [t["n"] for t in found["tests"]] == [4]


def screen_numeric(frame, exposure, candidates, **more):
    args = {
        "exposure": {"name": exposure, "kind": "numeric"},
        "candidates": [{"name": c, "kind": "numeric"} for c in candidates],
        "min_cell": 5,
        "max_levels": 30,
        "filled_min": 0.4,
        **more,
    }
    return OPS["covariate_screen"](frame, args)["covariate_screen"]


def test_a_constant_exposure_tests_nothing():
    frame = pd.DataFrame({"x": [1.0] * 30, "c": np.arange(30.0)})
    found = screen_numeric(frame, "x", ["c"])
    assert found["tests"] == [] and found["skipped"] == [
        {"column": "c", "reason": "no_exposure_variation"}
    ]


def test_a_missing_column_is_an_error_answer():
    frame = pd.DataFrame({"x": np.arange(30.0)})
    answer = OPS["covariate_screen"](
        frame,
        {
            "exposure": {"name": "x", "kind": "numeric"},
            "candidates": [{"name": "gone", "kind": "numeric"}],
            "min_cell": 5,
            "max_levels": 30,
        },
    )
    assert answer == {"error": UNKNOWN_COLUMN}


def test_a_declared_missing_code_is_not_a_value():
    rng = np.random.default_rng(5)
    x = rng.normal(size=200)
    c = x + rng.normal(size=200)
    coded = c.copy()
    coded[:40] = -99.0
    frame = pd.DataFrame({"x": x, "c": coded})
    args = {
        "exposure": {"name": "x", "kind": "numeric"},
        "candidates": [{"name": "c", "kind": "numeric", "missing": [-99]}],
        "min_cell": 5,
        "max_levels": 30,
    }
    (test,) = OPS["covariate_screen"](frame, args)["covariate_screen"]["tests"]
    assert test["n"] == 160


def test_the_answer_passes_the_output_firewall():
    frame = reference_table()
    ask = TableAsk(
        filename="t.csv",
        calls=[
            TableCall(
                op="covariate_screen",
                args={
                    "exposure": column("age"),
                    "candidates": [column(c) for c in ("income", "smoker", "region")],
                    "min_cell": 5,
                    "max_levels": 30,
                },
            )
        ],
    )
    (answer,) = answer_screened(frame, ask)
    assert "error" not in answer
    assert answer == answer_calls(frame, ask.calls, ask.recipe)[0]
