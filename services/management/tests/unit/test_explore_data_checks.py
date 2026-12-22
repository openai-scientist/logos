import pandas as pd
import pytest

from management.explore.data_checks import (
    DataResult,
    DataTable,
    GuardResult,
    compare_with_previous,
    preflight,
    verify,
)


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


@pytest.mark.parametrize(
    ("question", "column", "values", "correct", "wrong"),
    [
        ("What is the average value_usd?", "value_usd", [10, 20, 30], 20, 10),
        ("Trung bình amount là bao nhiêu?", "amount", [10, 20, 30], 20, 10),
        ("What is the sum of amount?", "amount", [10, 20, 30], 60, 30),
        ("Tổng amount là bao nhiêu?", "amount", [10, 20, 30], 60, 30),
        ("How many rows?", "amount", [10, 20, 30], 3, 2),
        ("Có bao nhiêu dòng?", "amount", [10, 20, 30], 3, 2),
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
    ["What is average revenue?", "Doanh thu trung bình là bao nhiêu?", "What is total cost?"],
)
def test_other_missing_metrics_are_blocked(question):
    assert preflight(question, [table("sales", value=[1, 2])], None).status == "blocked"


def test_natural_filter_and_group_checks():
    data = [table("sales", amount=[10, 20, 40], region=["east", "east", "west"])]
    for question, good, bad in [
        ("What is the sum of amount where region = 'east'?", {"total": [30]}, {"total": [70]}),
        (
            "What is the average amount by region?",
            {"region": ["east", "west"], "average": [15, 40]},
            {"region": ["east", "west"], "average": [10, 40]},
        ),
    ]:
        checked = preflight(question, data, None)
        assert checked.status == "pass"
        assert (
            codes(
                verify(
                    question, data, DataResult(pd.DataFrame(good), ["sales"]), checked.constraints
                )
            )["output"]
            == "pass"
        )
        assert (
            codes(
                verify(
                    question, data, DataResult(pd.DataFrame(bad), ["sales"]), checked.constraints
                )
            )["output"]
            == "blocked"
        )


def test_natural_entity_and_join_require_safety():
    sales = table("sales", customer_id=[1, 1], amount=[10, 20])
    customers = table("customers", customer_id=[1, 1], customer_name=["a", "b"])
    assert preflight("What is average revenue per customer?", [sales], None).status == "blocked"
    checked = preflight(
        "Join sales and customers on customer_id and sum amount", [sales, customers], None
    )
    assert codes(checked)["join_cardinality"] == "blocked"
    comparison = preflight("Compare row counts for each file separately", [sales, customers], None)
    assert comparison.status != "blocked"
    customers.frame["currency"] = ["EUR", "EUR"]
    sales.frame["currency"] = ["USD", "USD"]
    assert preflight("Compare row counts", [sales, customers], None).status != "blocked"
    customers.frame = customers.frame.iloc[:1]
    check = preflight(
        "Join sales and customers on customer_id and sum amount", [sales, customers], None
    )
    assert codes(check)["join_cardinality"] == "blocked"


def test_ambiguous_output_and_unknown_question_are_unverified():
    data = [table("sales", amount=[10, 20])]
    question = "What is the average amount?"
    c = preflight(question, data, None).constraints
    result = DataResult(pd.DataFrame({"first": [15], "second": [15]}), ["sales"])
    assert codes(verify(question, data, result, c))["output"] == "unverified"
    assert preflight("What is the average amount in 2024?", data, None).status == "unverified"
    nullable = [table("sales", amount=[10, None])]
    c = preflight(question, nullable, None).constraints
    result = DataResult(pd.DataFrame({"average": [10]}), ["sales"])
    assert codes(verify(question, nullable, result, c))["output"] == "unverified"


@pytest.mark.parametrize(
    "question",
    [
        "Compare mean value_usd for each file separately.",
        "So sánh trung bình value_usd của từng bảng riêng.",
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


@pytest.mark.parametrize(
    "question", ["Mean value_usd for sales_a.", "Trung bình value_usd của sales_a?"]
)
def test_targeted_single_source_ignores_distractor(question):
    a = table("a", value_usd=[10, 40])
    a.metadata["dataset_name"] = "sales_a"
    planet = table("planet", radius=[1, 2])
    for data in ([a, planet], [planet, a]):
        check = preflight(question, data, None)
        assert check.status == "pass"
        assert check.constraints["source_id"] == "a"
        assert (
            codes(
                verify(
                    question,
                    data,
                    DataResult(pd.DataFrame({"mean": [25]}), ["a"]),
                    check.constraints,
                )
            )["output"]
            == "pass"
        )


@pytest.mark.parametrize(
    "question",
    [
        "Count rows in the raw inner join on id.",
        "Đếm dòng sau khi nối inner theo id.",
    ],
)
@pytest.mark.parametrize("reverse", [False, True])
def test_explicit_raw_inner_join_count_allows_multiplicity(question, reverse):
    a = table("a", id=[1, 1, 2])
    b = table("b", id=[1, 1, 3])
    data = [b, a] if reverse else [a, b]
    check = preflight(question, data, None)
    assert check.status == "pass"
    assert (
        codes(
            verify(
                question,
                data,
                DataResult(pd.DataFrame({"count": [4]}), ["a", "b"]),
                check.constraints,
            )
        )["output"]
        == "pass"
    )
    assert (
        codes(
            verify(
                question,
                data,
                DataResult(pd.DataFrame({"count": [3]}), ["a", "b"]),
                check.constraints,
            )
        )["output"]
        == "blocked"
    )
    assert preflight("Sum amount after join on id.", data, None).status == "blocked"
    assert preflight("Count rows in the join on id.", data, None).status == "blocked"


@pytest.mark.parametrize(
    "question",
    [
        "Compare mean value_usd by file",
        "Compare average value_usd per dataset",
        "So sánh trung bình value_usd theo từng bộ dữ liệu",
        "So sánh trung bình value_usd theo bảng",
    ],
)
@pytest.mark.parametrize("reverse", [False, True])
def test_explicit_comparison_phrases_require_complete_correct_source_values(question, reverse):
    first = table("a", value_usd=[10, 40])
    second = table("b", value_usd=[30, 50])
    missing = table("c", radius=[3])
    data = [second, first] if reverse else [first, second]
    checked = preflight(question, data, None)
    assert checked.constraints["source_mode"] == "compare"
    assert preflight(question, [first, missing], None).status == "blocked"
    assert preflight(question, [missing, first], None).status == "blocked"
    partial = DataResult(pd.DataFrame({"mean": [25]}), ["a", "b"])
    assert codes(verify(question, data, partial, checked.constraints))["output"] == "blocked"
    correct = DataResult(pd.DataFrame({"source": ["b", "a"], "mean": [40, 25]}), ["a", "b"])
    assert codes(verify(question, data, correct, checked.constraints))["output"] == "pass"
    wrong = DataResult(pd.DataFrame({"source": ["b", "a"], "mean": [25, 40]}), ["a", "b"])
    assert codes(verify(question, data, wrong, checked.constraints))["output"] == "blocked"


def test_single_source_group_by_file_remains_column_grouping():
    data = [table("a", file=["a", "a", "b"], value_usd=[10, 20, 40])]
    for question in ("Compare mean value_usd by file", "So sánh trung bình value_usd theo file"):
        checked = preflight(question, data, None)
        assert checked.constraints["group_by"] == ["file"]
        assert checked.constraints.get("source_mode") != "compare"
        result = DataResult(pd.DataFrame({"file": ["a", "b"], "mean": [15, 40]}), ["a"])
        assert codes(verify(question, data, result, checked.constraints))["output"] == "pass"


def test_unrelated_and_filtered_comparison_is_not_silently_interpreted():
    data = [table("a", value_usd=[10]), table("b", value_usd=[20])]
    for question in ("Compare mean value_usd by file where region is west", "Describe file sizes"):
        checked = preflight(question, data, None)
        assert "comparison_column" not in checked.constraints
        assert checked.status == "unverified"


def _orders_and_customers():
    orders = pd.DataFrame({"order_id": ["o1", "o2"], "customer_id": ["c1", "c2"]})
    customers = pd.DataFrame({"customer_id": ["c1", "c2"], "customer_state": ["SP", "RJ"]})
    return [
        DataTable("a", orders, {"name": "olist_orders_dataset"}),
        DataTable("b", customers, {"name": "olist_customers_dataset"}),
    ]


@pytest.mark.parametrize(
    "question",
    [
        "Join orders to customers using customer_id. Which customer states have the highest late "
        "rates? Treat delivery on the estimated calendar date as on time.",
        "Join the two tables, then show the late rate per customer state.",
    ],
)
def test_a_stated_join_runs_as_unverified(question):
    checked = preflight(question, _orders_and_customers(), None)
    assert checked.status == "unverified"
    assert checked.constraints["join"]["left_key"] == "customer_id"


def test_a_third_table_does_not_hide_the_join():
    items = DataTable(
        "c", pd.DataFrame({"order_id": ["o1"], "price": [1.0]}), {"name": "olist_items"}
    )
    checked = preflight(
        "Join orders to customers using customer_id and count states.",
        [*_orders_and_customers(), items],
        None,
    )
    assert (checked.constraints["join"]["left"], checked.constraints["join"]["right"]) == ("a", "b")


def test_an_unsettled_join_asks_which_key():
    tables = _orders_and_customers()
    for table in tables:
        table.frame["region"] = "x"
    checked = preflight("Join the tables and show late rates.", tables, None)
    assert checked.status == "blocked"
    assert "customer_id" in checked.clarification and "region" in checked.clarification


def test_a_join_already_made_in_the_one_table_is_not_asked_about():
    joined = pd.DataFrame({"order_id": ["o1"], "customer_id": ["c1"], "customer_state": ["SP"]})
    checked = preflight(
        "Join orders to customers using customer_id and show late rates by state.",
        [DataTable("a", joined, {"name": "olist"})],
        None,
    )
    assert checked.status == "unverified"
    assert checked.clarification is None


def test_what_the_researcher_is_asked_is_in_english():
    tables = _orders_and_customers()
    for table in tables:
        table.frame["region"] = "x"
    for question in ("Join the tables and show late rates.", "Average profit"):
        asked = preflight(question, tables, None).clarification
        assert asked and asked.isascii()


def _followed_up(rows, previous=None):
    checked = GuardResult("pass")
    compare_with_previous(
        checked,
        previous or [{"customer_state": "AL", "late_percentage": 21.41, "eligible_orders": 397}],
        DataResult(pd.DataFrame(rows)),
    )
    return checked


def test_a_follow_up_that_changes_a_number_says_so():
    checked = _followed_up(
        [{"customer_state": "AL", "late_percentage": 23.93, "eligible_orders": 397}]
    )
    assert checked.status == "unverified"
    assert "late_percentage for AL is 23.93 here and 21.41 before" in checked.reasons[0]
    assert "eligible_orders" not in checked.reasons[0]


def test_a_follow_up_with_the_same_numbers_or_other_columns_is_quiet():
    assert _followed_up([{"customer_state": "AL", "late_percentage": 21.41}]).status == "pass"
    assert _followed_up([{"customer_state": "AL", "median_delay": 3.0}]).status == "pass"
    assert _followed_up([{"late_percentage": 5.0}]).status == "pass"
    repeated = [{"customer_state": "AL", "late_percentage": n} for n in (1.0, 2.0)]
    assert _followed_up(repeated).status == "pass"
