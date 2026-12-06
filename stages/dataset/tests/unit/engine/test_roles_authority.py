"""A role that removes a column from the screens is code's or the researcher's to give: the model
cannot type key, exposure, outcome or filter into the dictionary."""

import pytest

from tests.support import as_researcher, meanings, one_row, prepared


@pytest.fixture
def state(tmp_path):
    ctx, ws = prepared(tmp_path)
    meanings(ws)
    return ctx, ws


def _role(ws, column):
    return next(r for r in ws.get("dictionary") if r["column"] == column)["role"]


def test_the_model_cannot_make_a_repeated_column_a_key(state):
    ctx, ws = state
    refused = one_row(ctx, ws, column="Employment", role="key")
    assert "found no identifier" in refused["error"]
    assert _role(ws, "Employment") != "key"
    assert one_row(ctx, ws, column="ResponseId", role="key")[
        "ok"
    ]  # positive control: an identifier
    with as_researcher():
        assert one_row(ctx, ws, column="Employment", role="key")["ok"]
    assert _role(ws, "Employment") == "key"
