"""A rule no passage backs (marked model or file) that fails on more than check_fail_share_max of
the rows it reads is not kept, by any of the three tools that store a rule; a codebook rule is."""

import pandas as pd
import pytest

from tests.support import call, one_check, one_row, prepared, stated

_FILLED = [float(i) for i in range(300)]


def _table(tmp_path, settings=None):
    """``half`` is empty on half of its 600 rows; ``full`` holds 0 to 299 twice, so a top of 200
    leaves out 198 rows (33%) and a top of 290 leaves out 18 (3%)."""
    frame = pd.DataFrame({"half": _FILLED + [None] * 300, "full": _FILLED + _FILLED})
    return prepared(
        tmp_path, validation=False, primary=frame.to_csv(index=False).encode(), settings=settings
    )


def _proposed(ws):
    return [c["id"] for c in ws.get("data_checks")["checks"] if c["origin"] == "proposed"]


def _present(column, mark, name):
    return {"kind": "not_missing", "columns": [column], "source_mark": mark, "id": name}


@pytest.mark.parametrize("mark", ["model", "file"])
def test_a_proposed_rule_most_rows_fail_is_not_kept_and_the_rest_of_its_batch_is(tmp_path, mark):
    ctx, ws = _table(tmp_path)
    result = call(
        ctx,
        ws,
        "propose_check",
        checks=[_present("half", mark, "wide"), _present("full", mark, "ok")],
    )
    assert [a["check_id"] for a in result["accepted"]] == ["ok"]
    [refusal] = result["refused"]
    assert refusal["entry"] == "wide"
    assert "300 of the 600 rows checked (50.0%)" in refusal["error"]
    assert f"a rule marked {mark} is not kept" in refusal["error"]
    assert _proposed(ws) == ["ok"]
    assert "wide" not in ws.get("data_checks")["runs"]


def test_the_share_that_is_not_kept_is_a_setting(tmp_path):
    ctx, ws = _table(tmp_path, settings={"check_fail_share_max": 0.6})
    assert one_check(ctx, ws, **_present("half", "model", "wide"))["ok"]
    assert _proposed(ws) == ["wide"]


def test_a_codebook_rule_most_rows_fail_is_kept_for_the_researcher(tmp_path):
    ctx, ws = _table(tmp_path)
    book = {
        "kind": "range",
        "columns": ["full"],
        "params": {"max": 200.0},
        "id": "book",
        "source_mark": "codebook",
        "quote": stated(ws, 200.0),
    }
    assert one_check(ctx, ws, **book)["ok"]
    assert _proposed(ws) == ["book"]
    guessed = {**book, "id": "guess", "source_mark": "model", "quote": None}
    assert "not kept" in str(one_check(ctx, ws, **guessed)["refused"])


def test_a_codebook_rule_its_passage_cannot_back_is_refused_with_the_reason_it_is_unbacked(
    tmp_path,
):
    ctx, ws = _table(tmp_path)
    quote = stated(ws, "various codes")
    result = one_row(ctx, ws, column="full", unique=True, rule_source="codebook", quote=quote)
    [refusal] = result["refused"]
    assert "does not say that each value is unique" in refusal["error"]
    assert "a rule marked model is not kept" in refusal["error"]


def test_a_levels_check_on_a_column_of_several_answers_reads_each_answer(tmp_path):
    cells = ["Copilot;ChatGPT", "ChatGPT", "Claude;Copilot", "Claude"]
    frame = pd.DataFrame({"tools": [cells[i % 4] for i in range(600)], "full": _FILLED * 2})
    ctx, ws = prepared(tmp_path, validation=False, primary=frame.to_csv(index=False).encode())
    held = next(v for v in ws.get("data_card")["variables"] if v["name"] == "tools")
    assert held["kind"] == "multi_response"  # control: the card lists the answers, not the cells
    answers = sorted(x["value"] for x in held["values"] if not x.get("missing"))
    assert answers == ["ChatGPT", "Claude", "Copilot"]
    check = {"kind": "levels", "columns": ["tools"], "params": {"allowed": answers}, "id": "each"}
    result = one_check(ctx, ws, **check, source_mark="file")
    assert result["ok"] and result["accepted"][0]["status"] == "pass"
    [stored] = [c for c in ws.get("data_checks")["checks"] if c["id"] == "each"]
    assert stored["params"]["delimiter"] == ";"
    # an answer the rule leaves out fails only the cells that hold it
    two = {**check, "id": "two", "params": {"allowed": ["ChatGPT", "Copilot"]}}
    [run] = one_check(
        ctx, ws, **two, source_mark="codebook", quote=stated(ws, "ChatGPT", "Copilot")
    )["accepted"]
    assert (run["rows_checked"], run["failing"]) == (600, 300)


def test_a_replacement_most_rows_fail_is_refused_and_the_old_check_stands(tmp_path):
    ctx, ws = _table(tmp_path)
    assert one_check(ctx, ws, **_present("full", "model", "top"))["ok"]
    result = call(ctx, ws, "replace_check", replaces="top", check=_present("half", "model", "wide"))
    assert "error" in result and "300 of the 600 rows checked" in result["error"]
    assert _proposed(ws) == ["top"]
    fine = {"kind": "range", "columns": ["full"], "params": {"max": 290.0}, "source_mark": "model"}
    assert call(ctx, ws, "replace_check", replaces="top", check=fine)["ok"]


def test_a_dictionary_rule_most_rows_fail_is_refused_and_the_row_keeps_its_rules(tmp_path):
    ctx, ws = _table(tmp_path)
    result = one_row(ctx, ws, column="full", max=200.0, rule_source="model")
    assert not result.get("accepted")
    assert "198 of the 600 rows checked (33.0%)" in str(result["refused"])
    row = next(r for r in ws.get("dictionary") if r["column"] == "full")
    assert row.get("max") is None
    assert one_row(ctx, ws, column="full", max=290.0, rule_source="model")["ok"]
    row = next(r for r in ws.get("dictionary") if r["column"] == "full")
    assert row["max"] == 290.0
