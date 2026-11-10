"""Every anomaly code writes carries a plain sentence a student reads next to its id and counts."""

from __future__ import annotations

import pandas as pd
import pytest

from logos_dataset import derived
from logos_dataset.anomalies import numeric_anomalies
from tests.support import confirmed, meanings, one_check, prepared, stated, with_codebook, with_row


@pytest.fixture
def state(tmp_path):
    return prepared(tmp_path)


def _by_id(ws) -> dict:
    return {a["id"]: a for a in ws.get("anomalies")}


def test_every_anomaly_code_writes_carries_a_text(state):
    ctx, ws = state
    meanings(ws)
    with_codebook(ws)
    for check in (
        {"kind": "range", "columns": ["Pay"], "params": {"min": 1000, "max": 1_000_000}},
        {"kind": "levels", "columns": ["Employment"], "params": {"allowed": ["Employed"]}},
        {"kind": "not_greater", "columns": ["WorkExp", "YearsCode"]},
        {"kind": "unique", "columns": ["Employment"]},
        {"kind": "not_missing", "columns": ["JobSat"]},
    ):
        quote = stated(ws, 1000, 1_000_000, "Employed")
        one_check(ctx, ws, source_mark="codebook", quote=quote, **check)
    confirmed(ctx, ws, "range:Pay")
    for column in ("WorkExp", "YearsCode", "Pay"):
        with_row(ws, column, type="numeric", role="other", unit="years")
    derived.refresh_order_candidates(ctx, ws)
    found = ws.get("anomalies")
    kinds = {a["kind"] for a in found}
    written = {"order_candidate", "structured_missingness", "text_variants"}
    assert set(derived.ANOMALY_KIND.values()) | written <= kinds
    assert [a["id"] for a in found if not str(a.get("text") or "").strip()] == []


def test_the_texts_of_a_validity_and_an_order_anomaly_show_their_counts(state, monkeypatch):
    ctx, ws = state
    meanings(ws)
    one_check(
        ctx,
        ws,
        kind="range",
        columns=["Pay"],
        params={"min": 1000, "max": 1_000_000},
        source_mark="model",
    )
    validity = _by_id(ws)["check:range:Pay"]
    failing = validity["counts"]["failing"]
    assert failing >= 5  # a count shown in full, not one the snapshot hides as small
    assert f"{failing} of the 600 rows checked" in validity["text"]
    assert "from 1000 to 1000000" in validity["text"]

    base = list(range(1, 41))
    frame = pd.DataFrame({"WorkExp": base, "Pay": [x - 1 if x <= 5 else x + 1 for x in base]})
    monkeypatch.setattr(derived.tables, "read_table", lambda _ctx, _id, _kept=None: frame)
    for column in frame.columns:
        with_row(ws, column, type="numeric", role="other", unit="years")
    derived.refresh_order_candidates(ctx, ws)
    order = _by_id(ws)["order:WorkExp+Pay"]
    assert "5 of the 40" in order["text"] and "WorkExp is usually lower" in order["text"]


def test_a_suspect_code_too_few_rows_hold_is_a_gap_that_names_no_value():
    item = {"column": "Pay", "value": 99123.0, "negative": False}
    found, gaps = numeric_anomalies({"suspect_codes": [{**item, "n_rows": None}]})
    assert found == [] and len(gaps) == 1
    assert "Pay" in gaps[0] and "99123" not in gaps[0]
    named, gaps = numeric_anomalies({"suspect_codes": [{**item, "n_rows": 7}]})  # positive control
    assert gaps == [] and named[0]["value"] == "99123" and "99123 in 7 rows" in named[0]["text"]
