import pandas as pd
import pytest

from management.explore.data_checks import DataResult, DataTable, preflight, verify


def table(name, **columns):
    return DataTable(name, pd.DataFrame(columns))


def codes(result):
    return {item["code"]: item["status"] for item in result.checks}


@pytest.mark.parametrize(
    "question", ["What is the average profit?", "Lợi nhuận trung bình là bao nhiêu?"]
)
def test_missing_metric_and_explicit_definition(question):
    data = [table("sales", value_usd=[10, 40])]
    blocked = preflight(question, data)
    assert blocked.status == "blocked"
    assert blocked.clarification
    constraints = {
        **blocked.constraints,
        "source_id": "sales",
        "metric_column": "value_usd",
        "metric_confirmed": True,
    }
    assert preflight(question, data, constraints).status == "pass"
    assert preflight(question, data, {**constraints, "metric_confirmed": False}).status == "blocked"


def test_comparison_does_not_join_or_require_shared_schema():
    data = [table("a", x=[1, 2]), table("b", y=[1, 2, 3])]
    assert (
        preflight(
            "Compare row counts", data, {"source_mode": "compare", "operation": "count"}
        ).status
        == "pass"
    )
    assert (
        preflight(
            "Compare row counts", data[::-1], {"source_mode": "compare", "operation": "count"}
        ).status
        == "pass"
    )
    assert preflight("Count a", data, {"source_id": "a", "operation": "count"}).status == "pass"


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


def test_mixed_currency_column_and_unknown_metric():
    data = [table("a", value=[25, 150], currency=["USD", "EUR"])]
    assert preflight("average value", data).status == "blocked"
    assert preflight("average value", data, {"group_by": ["category"]}).status == "blocked"
    assert preflight("average value", data, {"group_by": ["currency"]}).status == "unverified"
    assert preflight("average mystery", [table("a", value=[1])]).status == "unverified"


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


def test_denominator_is_required():
    assert (
        preflight(
            "average per customer", [table("orders", amount=[10])], {"operation": "mean_per_entity"}
        ).status
        == "blocked"
    )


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


def test_ratio_and_unsupported_group_checks():
    data = [table("a", success=[1, 0, 1, 1])]
    spec = {
        "source_id": "a",
        "operation": "ratio",
        "column": "success",
        "denominator": {"kind": "row_count"},
        "output_column": "rate",
    }
    assert (
        verify("rate", data, DataResult(pd.DataFrame({"rate": [0.75]}), ["a"]), spec).status
        == "pass"
    )
    assert (
        verify("rate", data, DataResult(pd.DataFrame({"rate": [1]}), ["a"]), spec).status
        == "blocked"
    )
    assert (
        codes(
            verify(
                "rate",
                data,
                DataResult(pd.DataFrame({"rate": [0.75]}), ["a"]),
                {**spec, "group_by": ["x"]},
            )
        )["output"]
        == "unverified"
    )
