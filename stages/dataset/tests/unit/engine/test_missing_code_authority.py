"""A missing-code step cuts only the value its anomaly names, and only with an authority: a word the
file reader read as missing, or a suspect code that a rule from a codebook or the researcher rules
out. A key, and more of a column than a rule may cut, stay whatever the step says."""

import pytest
from logos_tables.recipe import RecipeStep

from logos_dataset.data.recipe import recipe_refusal
from logos_dataset.workspace import put_anomalies
from tests.fixtures import pair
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


def test_a_suspect_code_that_no_cell_holds_is_refused_and_not_stored(state):
    ctx, ws = state
    assert one_check(ctx, ws, **_top_rule(ws, "book", "codebook"))["ok"]
    confirmed(ctx, ws, "book")
    before = _hash(ws)
    found = _codes(ctx, ws, "Pay", _suspect(ws, "Pay", 1_500_000), "1500000")
    assert "would change nothing" in found["error"]
    assert _hash(ws) == before


def test_the_values_of_a_key_are_never_read_as_a_missing_code(state):
    ctx, ws = state
    cited = _suspect(ws, "ResponseId", "600", rows=1)
    found = _codes(ctx, ws, "ResponseId", cited, "600")
    assert "is a key" in found["error"]
    assert ws.get("cleaning_recipe")["steps"] == []


def test_a_word_cut_beyond_the_share_a_rule_may_cut_is_refused(state):
    ctx, ws = state
    word = {
        "id": "token_as_missing:Education:Other",
        "kind": "token_as_missing",
        "columns": ["Education"],
        "levels": ["Other"],
        "counts": {"n_rows": 150},
        "text": "t",
        "source": "code",
    }
    put_anomalies(ws, [word])
    before = _hash(ws)
    found = _codes(ctx, ws, "Education", word["id"], "Other")
    assert "more than the 5%" in found["error"]
    assert _hash(ws) == before


def _with_word() -> bytes:
    frame = pair.primary_frame()
    frame.loc[frame.index % 40 == 0, "Education"] = "None"
    return frame.to_csv(index=False).encode("utf-8")


def test_a_word_read_as_missing_is_confirmed_only_as_that_word(tmp_path):
    ctx, ws = prepared(tmp_path, primary=_with_word())
    word = next(a for a in ws.get("anomalies") if a["kind"] == "token_as_missing")
    assert word["columns"] == ["Education"] and word["levels"] == ["None"]
    assert "None" in _codes(ctx, ws, "Education", word["id"], "Other")["error"]
    assert ws.get("cleaning_recipe")["steps"] == []
    # positive control: the word the anomaly names is confirmed as missing
    assert _codes(ctx, ws, "Education", word["id"], "None")["ok"]


def test_the_pure_refusal_holds_a_missing_code_to_its_anomaly():
    def step(cites, *codes, column="x"):
        return RecipeStep(kind="set_missing_codes", column=column, cites=cites, codes=list(codes))

    known = {
        "v": {"kind": "validity", "columns": ["x"]},
        "w": {"kind": "token_as_missing", "columns": ["x"], "levels": ["NA"]},
        "s": {"kind": "suspect_code", "columns": ["x"], "value": "-99"},
    }
    ids = set(known)
    assert "set_invalid_missing" in recipe_refusal(step("v", "5"), ids, {}, known)
    assert "NA" in recipe_refusal(step("w", "5"), ids, {}, known)
    assert "-99" in recipe_refusal(step("s", "5"), ids, {}, known)
    assert "is a key" in recipe_refusal(step("w", "NA"), ids, {"x": "key"}, known)
    # positive controls: each anomaly's own value passes the checks code can make without a table
    assert recipe_refusal(step("w", "NA"), ids, {}, known) is None
    assert recipe_refusal(step("s", "-99.0"), ids, {}, known) is None
