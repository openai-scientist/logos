import pandas as pd

from logos_dataset.combine import Part, combine
from logos_dataset.relations import _edges, _is_key, detect_relations


def test_olist_relations_form_a_combinable_chain():
    tables = {
        "items": pd.DataFrame(
            {
                "order_id": [1, 1, 2, 2, 3, 3],
                "product_id": [1, 2, 1, 2, 1, 2],
                "seller_id": [1, 1, 2, 2, 1, 2],
            }
        ),
        "orders": pd.DataFrame({"order_id": [1, 2, 3], "customer_id": [1, 2, 3]}),
        "customers": pd.DataFrame({"customer_id": [1, 2, 3], "zip_code": [10, 20, 10]}),
        "products": pd.DataFrame({"product_id": [1, 2], "category_name": ["a", "b"]}),
        "sellers": pd.DataFrame({"seller_id": [1, 2], "seller_city": ["a", "b"]}),
        "payments": pd.DataFrame({"order_id": [1, 1, 2, 3], "amount": [5, 6, 7, 8]}),
        "reviews": pd.DataFrame({"order_id": [1, 2, 2, 3], "rating": [5, 4, 3, 2]}),
        "geolocation": pd.DataFrame({"zip_code": [10, 10, 20, 20], "latitude": [1, 2, 3, 4]}),
        "categories": pd.DataFrame({"category_name": ["a", "b"], "english": ["a", "b"]}),
    }
    suggestion = detect_relations(tables)
    assert suggestion["primary"] == "items"
    resources = {r["name"]: r for r in suggestion["resources"]}
    assert {name for name, item in resources.items() if item["role"] == "lookup"} == {
        "orders",
        "customers",
        "products",
        "sellers",
        "categories",
    }
    assert resources["customers"]["via"] == "orders"
    assert resources["categories"]["via"] == "products"
    for name in ("payments", "reviews", "geolocation"):
        assert resources[name]["role"] == "aside"
        assert resources[name]["reason"]
    parts = [
        Part(r["role"], r["name"], tables[r["name"]], r["key"])
        for r in suggestion["resources"]
        if r["role"] == "lookup"
    ]
    _, report = combine(tables["items"], "items", parts)
    assert report["rows"] == 6


def test_stacks_and_incompatible_types():
    tables = {
        "jan": pd.DataFrame({"id": [1, 2], "value": [3, 4]}),
        "feb": pd.DataFrame({"value": [5], "id": [3]}),
        "other": pd.DataFrame({"id": ["x"], "value": ["text"]}),
    }
    result = detect_relations(tables)
    assert result["primary"] == "jan"
    assert result["stacks"] == [{"head": "jan", "resources": ["jan", "feb"]}]
    assert next(r for r in result["resources"] if r["name"] == "feb")["role"] == "stack"


def test_check_coverage_clashes_and_sample():
    tables = {
        "main": pd.DataFrame({"item_id": list(range(10)), "existing": range(10)}),
        "lookup": pd.DataFrame({"item_id": list(range(9)), "label": range(9)}),
        "clash": pd.DataFrame(
            {"item_id": list(range(10)), "existing": range(10), "extra": range(10)}
        ),
    }
    result = detect_relations(tables)
    entries = {r["name"]: r for r in result["resources"]}
    assert entries["lookup"]["confidence"] == "check"
    assert entries["lookup"]["role"] == "aside"
    assert "columns" in entries["clash"]["reason"]
    assert detect_relations({"a": tables["main"], "b": tables["lookup"]}, sampled=True)["sampled"]


def test_one_to_many_coverage_uses_the_many_side():
    tables = {
        "parents": pd.DataFrame({"parent_id": [1, 2, 3, 4, 5]}),
        "children": pd.DataFrame({"parent_id": [1, 1]}),
    }
    edge = next(e for e in _edges(tables, list(tables)) if e.source == "parents")
    assert edge.cardinality == "one-to-many"
    assert edge.coverage == 1.0


def test_invalid_key_types_are_not_considered():
    assert not _is_key(pd.Series([1.2, 2.0]))
    assert not _is_key(pd.Series(["2025-01-01", "2025-01-02"]))
    assert not _is_key(pd.Series(["a sentence", "another sentence"]))
    assert not _is_key(pd.Series([None, None, "one"]))
    assert _is_key(pd.Series(["home_goods", "office_goods"]))


def test_small_stack_is_primary_even_when_sample_keys_are_unique():
    tables = {
        "sales-2023": pd.DataFrame({"product_id": [1, 2], "sales": [10, 20]}),
        "sales-2024": pd.DataFrame({"product_id": [1, 2], "sales": [30, 40]}),
        "products": pd.DataFrame({"product_id": [1, 2], "name": ["a", "b"]}),
    }
    result = detect_relations(tables)
    roles = {r["name"]: r["role"] for r in result["resources"]}
    assert roles == {"sales-2023": "primary", "sales-2024": "stack", "products": "lookup"}
