"""A passage backs a rule of the column it speaks of; only the researcher confirms a time tier."""

import pytest

from logos_dataset import documents
from logos_dataset.handoff import build_snapshot
from logos_dataset.workspace import put, row_of
from tests.support import call, mapped, one_check, one_row, prepared, with_row

AT_INTAKE = "RemoteWork was recorded at intake, before any exposure could act."
AFTER = "JobSat was asked in the closing survey, after the work setting."
NO_NAME = "Everything here was asked at intake, before any exposure could act."
SCALE = "JobSat: job satisfaction, 1 to 5"


def _top(ws):
    """A bound that only the largest pay fails, so a rule on it can cut and a model may state it."""
    pay = next(v for v in ws.get("data_card")["variables"] if v["name"] == "Pay")
    return pay["summary"]["max"] - 1


def _about(column, top):
    return f"{column}: yearly money in USD, valid up to {top} in every wave."


def _other_first(top):
    return f"JobSat: valid up to {top}. Pay: valid up to 5."


def _own_first(top):
    return f"JobSat: valid up to 5. Pay: valid up to {top}."


def _two_columns(top):
    return f"Bonus, unlike Pay, ranges up to {top} in every wave."


def _with_guide(ws, kind="document"):
    top = _top(ws)
    lines = [_about("Pay", top), _about("Bonus", top), AT_INTAKE, AFTER, NO_NAME, SCALE]
    text = "\n".join([*lines, _other_first(top), _own_first(top), _two_columns(top)])
    records, _ = documents.stored([documents.Member("guide.txt", kind, text.encode())], 9999)
    put(ws, documents.DOCUMENTS, records)


@pytest.fixture
def state(tmp_path):
    ctx, ws = prepared(tmp_path)
    _with_guide(ws)
    return ctx, ws


def _researcher_answers(ws, *columns):
    """What the timing question of a later stage records: the researcher's answer on each column."""
    for column in columns:
        claim = row_of(ws, column).get("time_claim") or {}
        with_row(ws, column, time_claim={**claim, "source": "researcher"})


def _failing_rule(quote, top):
    return {
        "kind": "range",
        "columns": ["Pay"],
        "params": {"max": top},
        "id": "pay_range",
        "source_mark": "codebook",
        "quote": quote,
    }


def _cut(ctx, ws):
    return call(
        ctx,
        ws,
        "write_recipe_step",
        kind="set_invalid_missing",
        column="Pay",
        cites="check:pay_range",
        check_id="pay_range",
    )


def test_a_real_quote_about_another_column_cuts_nothing_and_is_a_finding(state):
    ctx, ws = state
    before = ws.get("cleaning_recipe")["hash"]
    top = _top(ws)
    outcome = one_check(ctx, ws, **_failing_rule(_about("Bonus", top), top))
    assert outcome["ok"] and "does not name Pay" in outcome["accepted"][0]["note"]
    stored = next(c for c in ws.get("data_checks")["checks"] if c["id"] == "pay_range")
    assert stored["source_mark"] == "model" and "evidence" not in stored
    assert next(a for a in ws.get("anomalies") if a["id"] == "check:pay_range")["kind"] == (
        "plausibility"
    )
    assert "check:pay_range" in [f["id"] for f in ws.get("findings")]
    assert "the values stay" in _cut(ctx, ws)["error"]
    assert ws.get("cleaning_recipe")["hash"] == before


def test_a_time_quote_that_is_not_in_the_documents_is_refused(state):
    ctx, ws = state
    invented = "RemoteWork was fixed long before every exposure could act."
    result = one_row(ctx, ws, column="RemoteWork", time_axis="before", time_quote=invented)
    assert "not in the documentation" in result["error"]
    assert row_of(ws, "RemoteWork").get("time_axis") is None


def test_only_confirmed_claims_order_columns_and_the_snapshot_publishes_them(state):
    ctx, ws = state
    mapped(ctx, ws)
    with_row(ws, "RemoteWork", time_axis="before")
    with_row(ws, "JobSat", time_axis="after")
    proposed = build_snapshot(ws)
    assert proposed.timeline.precedes("RemoteWork", "JobSat") is False
    assert proposed.pair_fitness[0].timing.status == "unknown"

    one_row(ctx, ws, column="RemoteWork", time_axis="before", time_quote=AT_INTAKE)
    one_row(ctx, ws, column="JobSat", time_axis="after", time_quote=AFTER)
    quoted = build_snapshot(ws)
    assert quoted.timeline.precedes("RemoteWork", "JobSat") is False
    assert quoted.pair_fitness[0].timing.status == "unknown"

    _researcher_answers(ws, "RemoteWork", "JobSat")
    snapshot = build_snapshot(ws)  # the order is asked after the hypotheses, in a later stage
    assert snapshot.timeline.precedes("RemoteWork", "JobSat") is False
    assert snapshot.pair_fitness[0].timing.status == "unknown"
    assert ctx.assumed == []  # the stage asks the researcher nothing about the order of the table
