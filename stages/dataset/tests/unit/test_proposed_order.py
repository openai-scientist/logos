"""A model proposes an order for a column's labels only by reading the column as ordinal and
listing each of its labels once, lowest first; anything else proposes no order."""

from logos_dataset.describe import proposed_order

LEVELS = ["Basic", "Secondary", "Degree"]


def _column(measure: str = "nominal") -> dict:
    return {
        "name": "Previous qualification",
        "measure": measure,
        "values": [{"value": x} for x in LEVELS],
    }


def test_an_ordinal_reading_that_lists_every_label_once_is_proposed():
    item = {"measure": "ordinal", "order": LEVELS}
    assert proposed_order(_column(), item) == LEVELS


def test_no_labels_a_label_left_out_or_another_measure_proposes_no_order():
    column = _column()
    assert proposed_order(column, {"measure": "ordinal", "order": []}) is None
    assert proposed_order(column, {"measure": "ordinal", "order": ["Basic"]}) is None
    assert proposed_order(column, {"measure": "ordinal", "order": LEVELS[:2]}) is None
    assert proposed_order(column, {"measure": "nominal", "order": []}) is None
    assert proposed_order(column, {"measure": "nominal", "order": LEVELS}) is None
    assert proposed_order(_column("ordinal"), {"measure": "ordinal", "order": LEVELS}) is None
