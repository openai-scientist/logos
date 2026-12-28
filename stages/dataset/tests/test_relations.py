import pandas as pd

from logos_dataset.combine import Part, combine
from logos_dataset.relations import detect_relations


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
