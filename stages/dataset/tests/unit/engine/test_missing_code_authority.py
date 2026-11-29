"""A missing-code step cuts only the value its anomaly names, and only with an authority: a word the
file reader read as missing, or a suspect code that a rule from a codebook or the researcher rules
out. A key, and more of a column than a rule may cut, stay whatever the step says."""

import pytest

from logos_dataset.workspace import columns_of, put, put_anomalies, stated_limits
from tests.support import call, confirmed, one_check, prepared, stated


@pytest.fixture
def state(tmp_path):
    return prepared(tmp_path)


def _codes(ctx, ws, column, cites, *codes):
    return call(
        ctx,
        ws,
        "write_recipe_step",
        kind="set_missing_codes",
        column=column,
        cites=cites,
        codes=list(codes),
    )


def _hash(ws):
    return ws.get("cleaning_recipe")["hash"]


def _top_rule(ws, name, source):
    """A range on Pay up to one million: the six rows of two million fail it."""
    return {
        "kind": "range",
        "columns": ["Pay"],
        "params": {"max": 1_000_000},
        "id": name,
        "source_mark": source,
        **({"quote": stated(ws, 1_000_000)} if source == "codebook" else {}),
    }


def _suspect(ws, column, value, rows=6):
    anomaly = {
        "id": f"code:{column}:{value}",
        "kind": "suspect_code",
        "columns": [column],
        "value": value,
        "counts": {"n_rows": rows},
        "text": "t",
        "source": "code",
    }
    put_anomalies(ws, [anomaly])
    return anomaly["id"]


def test_a_missing_code_step_citing_a_failing_rule_is_refused_and_names_the_step_that_cuts(state):
    ctx, ws = state
    assert one_check(ctx, ws, **_top_rule(ws, "book", "codebook"))["ok"]
    confirmed(ctx, ws, "book")
    before = _hash(ws)
    found = _codes(ctx, ws, "Pay", "check:book", "999")
    assert "set_invalid_missing" in found["error"]
    assert _hash(ws) == before
    # positive control: the step the rule backs cuts the values that fail it
    cut = call(
        ctx,
        ws,
        "write_recipe_step",
        kind="set_invalid_missing",
        column="Pay",
        cites="check:book",
        check_id="book",
    )
    assert cut["ok"] and _hash(ws) != before


def test_a_suspect_code_is_cut_only_as_its_own_value_and_under_a_rule_that_rules_it_out(state):
    ctx, ws = state
    cited = _suspect(ws, "Pay", "2000000")
    before = _hash(ws)
    assert "2000000" in _codes(ctx, ws, "Pay", cited, "500")["error"]
    assert "the values stay" in _codes(ctx, ws, "Pay", cited, "2000000")["error"]
    assert one_check(ctx, ws, **_top_rule(ws, "guess", "model"))["ok"]
    assert "the values stay" in _codes(ctx, ws, "Pay", cited, "2000000")["error"]
    assert _hash(ws) == before
    assert one_check(ctx, ws, **_top_rule(ws, "book", "codebook"))["ok"]
    assert "the values stay" in _codes(ctx, ws, "Pay", cited, "2000000")["error"]
    assert _hash(ws) == before
    # positive control: the researcher's yes gives the step its authority
    confirmed(ctx, ws, "book")
    assert _codes(ctx, ws, "Pay", cited, "2000000.0")["ok"]
    assert _hash(ws) != before


def test_the_values_of_a_key_are_never_read_as_a_missing_code(state):
    ctx, ws = state
    cited = _suspect(ws, "ResponseId", "600", rows=1)
    found = _codes(ctx, ws, "ResponseId", cited, "600")
    assert "is a key" in found["error"]
    assert ws.get("cleaning_recipe")["steps"] == []


def _validity_reason(ws):
    from logos_dataset import items

    return items.check_cleaning_recipe(ws).reason or ""


def test_a_suspect_code_on_a_question_column_is_decided_before_the_outcome_is_met(state):
    ctx, ws = state
    put(ws, "question_map", [{"kind": "exposure", "column": "Pay", "coverage": "covered"}])
    other = next(c for c in columns_of(ws) if c != "Pay")
    outside = _suspect(ws, other, "999")
    assert outside not in _validity_reason(ws)  # control: off the question, feedback only
    cited = _suspect(ws, "Pay", "2000000")
    assert cited in _validity_reason(ws)
    # a reasonless entry is refused, and the doubt stays open
    bad = call(
        ctx,
        ws,
        "record_no_rule",
        entries=[{"kind": "leave_as_is", "columns": ["Pay"], "cites": cited, "reason": " "}],
    )
    assert bad["refused"]
    assert cited in _validity_reason(ws)
    done = call(
        ctx,
        ws,
        "record_no_rule",
        entries=[
            {
                "kind": "leave_as_is",
                "columns": ["Pay"],
                "cites": cited,
                "reason": "pay above a million exists in this firm",
            }
        ],
    )
    assert done["ok"]
    assert cited not in _validity_reason(ws)
    assert any("pay above a million" in line for line in stated_limits(ws))


def test_a_suspect_code_the_researcher_reads_as_missing_may_be_cut_and_one_they_keep_may_not(state):
    ctx, ws = state
    cited = _suspect(ws, "Pay", "2000000")
    before = _hash(ws)

    def said(status):
        answer = {
            "kind": "suspect_code",
            "column": "Pay",
            "answer": {"values": {"2000000": status}},
        }
        put(ws, "confirmations", {"answers": [answer], "asked": []})

    said("keep")
    assert "the values stay" in _codes(ctx, ws, "Pay", cited, "2000000")["error"]
    assert _hash(ws) == before
    # positive control: the researcher's reading as missing gives the step its authority
    said("missing")
    assert _codes(ctx, ws, "Pay", cited, "2000000.0")["ok"]
    assert _hash(ws) != before
