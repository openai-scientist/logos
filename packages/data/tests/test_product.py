from logos_data.product import ProductDraft, seal_product, verify_product


def test_snapshot_hash_covers_content_dependencies_and_conditions():
    first = seal_product(
        ProductDraft(
            product_schema="test/1",
            result={"outcome": "produced", "content": {"question": "read again"}},
            inputs=[{"object_id": "dataset", "version": 2}],
            constraints=[{"type": "group_split", "columns": ["person"]}],
        ),
        product={"kind": "test", "id": "P", "version": 2},
        producer={"workspace_id": "W", "run_id": "R"},
    )
    assert verify_product(first)
    assert not verify_product({**first, "inputs": [{"object_id": "dataset", "version": 3}]})
    assert not verify_product({**first, "constraints": []})
    assert not verify_product({**first, "result": {"outcome": "stopped"}})
