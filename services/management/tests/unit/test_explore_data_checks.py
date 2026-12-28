import pandas as pd
import pytest

from management.explore.data_checks import DataResult, DataTable, preflight, verify


def table(name, **columns):
    return DataTable(name, pd.DataFrame(columns))


def codes(result):
    return {item["code"]: item["status"] for item in result.checks}


def test_incompatible_units_block_union_in_both_orders():
    data = [table("a", value=[25]), table("b", value=[150])]
    constraints = {"source_mode": "union", "units": {"a": "USD", "b": "EUR"}}
    for ordered in (data, data[::-1]):
        assert codes(preflight("Average", ordered, constraints))["units"] == "blocked"
    assert (
        codes(preflight("Compare", data, {**constraints, "source_mode": "compare"})).get("units")
        != "blocked"
    )
    assert codes(preflight("Average", data, {"units": constraints["units"]}))["units"] == "blocked"
    assert (
        codes(preflight("Compare each file separately", data, {"units": constraints["units"]})).get(
            "units"
        )
        != "blocked"
    )


def test_join_cardinality_and_nulls():
    data = [table("a", key=[1, 1, 2]), table("b", key=[1, 1, 2])]
    spec = {
        "source_mode": "join",
        "join": {"left": "a", "right": "b", "left_key": "key", "right_key": "key"},
    }
    assert codes(preflight("total", data, spec))["join_cardinality"] == "blocked"
    data[1] = table("b", key=[1, 2])
    assert codes(preflight("total", data, spec))["join_cardinality"] == "unverified"
    data[1] = table("b", key=[1, None])
    assert preflight("total", data, spec).status == "blocked"  # key types differ


def test_independent_output_detects_wrong_value_and_missing_source():
    data = [table("a", amount=[10, 20, 30])]
    spec = {"source_id": "a", "operation": "mean", "column": "amount", "output_column": "average"}
    assert (
        verify(
            "Average amount", data, DataResult(pd.DataFrame({"average": [20]}), ["a"]), spec
        ).status
        == "pass"
    )
    wrong = verify("Average amount", data, DataResult(pd.DataFrame({"average": [10]}), ["a"]), spec)
    assert codes(wrong)["output"] == "blocked"
    assert (
        codes(
            verify("Average amount", data, DataResult(pd.DataFrame({"average": [20]}), []), spec)
        )["source_usage"]
        == "blocked"
    )
    assert (
        verify("Average amount", data, DataResult(pd.DataFrame({"average": [20]})), spec).status
        == "unverified"
    )
    data[0].complete = False
    assert (
        codes(
            verify("Average amount", data, DataResult(pd.DataFrame({"average": [20]}), ["a"]), spec)
        )["output"]
        == "unverified"
    )


@pytest.mark.parametrize(
    ("question", "column", "values", "correct", "wrong"),
    [
        ("What is the average value_usd?", "value_usd", [10, 20, 30], 20, 10),
        ("What is the sum of amount?", "amount", [10, 20, 30], 60, 30),
        ("How many rows?", "amount", [10, 20, 30], 3, 2),
    ],
)
def test_natural_question_checks_correct_and_wrong_output(question, column, values, correct, wrong):
    data = [table("sales", **{column: values})]
    checked = preflight(question, data, None)
    assert checked.status == "pass"
    good = verify(
        question,
        data,
        DataResult(pd.DataFrame({"result": [correct]}), ["sales"]),
        checked.constraints,
    )
    bad = verify(
        question,
        data,
        DataResult(pd.DataFrame({"result": [wrong]}), ["sales"]),
        checked.constraints,
    )
    assert codes(good)["output"] == "pass"
    assert codes(bad)["output"] == "blocked"
    assert (
        codes(
            verify(
                question, data, DataResult(pd.DataFrame({"result": [correct]})), checked.constraints
            )
        )["source_usage"]
        == "unverified"
    )


@pytest.mark.parametrize(
    "question",
    [
        "Compare mean value_usd for each file separately.",
    ],
)
@pytest.mark.parametrize("reverse", [False, True])
def test_comparison_requires_every_source_and_checks_labeled_pair(question, reverse):
    a = table("a", value_usd=[10, 40])
    b = table("b", value_usd=[30, 50])
    a.metadata["dataset_name"] = "sales_a"
    b.metadata["dataset_name"] = "sales_b"
    planets = table("planet", radius=[1, 2])
    sources = [b, a] if reverse else [a, b]
    assert preflight(question, [a, planets], None).status == "blocked"
    assert preflight(question, [planets, a], None).status == "blocked"
    checked = preflight(question, sources, None)
    assert checked.status == "pass"
    scalar = DataResult(pd.DataFrame({"value": [25]}), ["a", "b"])
    assert codes(verify(question, sources, scalar, checked.constraints))["output"] == "blocked"
    correct = DataResult(
        pd.DataFrame({"source": ["sales_b", "sales_a"], "mean": [40, 25]}), ["a", "b"]
    )
    assert codes(verify(question, sources, correct, checked.constraints))["output"] == "pass"
    wrong = DataResult(
        pd.DataFrame({"source": ["sales_a", "sales_b"], "mean": [40, 25]}), ["a", "b"]
    )
    assert codes(verify(question, sources, wrong, checked.constraints))["output"] == "blocked"
    duplicate = DataResult(
        pd.DataFrame({"source": ["sales_a", "sales_a"], "mean": [25, 25]}), ["a", "b"]
    )
    assert codes(verify(question, sources, duplicate, checked.constraints))["output"] == "blocked"
