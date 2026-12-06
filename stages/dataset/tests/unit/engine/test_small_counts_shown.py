"""A count between 1 and the minimum cell minus 1 reaches no model; code keeps the true count."""

from __future__ import annotations

import copy
import json

import pytest
from logos_engine.harness import Actor
from logos_engine.harness.loop import _builtins, _ReadArgs

from logos_dataset import derived, describe, engine, handoff, mapping, review
from logos_dataset.handoff import build_data_card, build_snapshot
from logos_dataset.tools import confirm
from logos_dataset.workspace import (
    AGENT_VIEWS,
    NOT_READ_BACK,
    NOT_READ_YET,
    NOT_SPLIT,
    STATISTICS,
    ZERO_COUNTS,
    ZEROS_NOT_KNOWN,
    ZEROS_RAISED,
    put,
    put_anomalies,
    question_columns,
    stated_limits,
    statistics_scope,
    zero_counts_of,
    zero_key,
    zeros_raised,
    zeros_unassessed,
)
from tests.fakes import ScriptedLLM, host
from tests.fixtures import pair
from tests.support import mapped, prepared


@pytest.fixture
def state(tmp_path):
    return prepared(tmp_path)


def _read(monkeypatch, ctx, ws, name):
    monkeypatch.setattr(engine, "to_engine_spec", lambda harness: harness)
    read = next(t for t in _builtins(engine.build_spec(), ws, []) if t.name == "read_object")
    return json.loads(read.run(ctx, _ReadArgs(name=name))["value"])


def _anomaly(identifier: str, failing: int) -> dict:
    return {
        "id": identifier,
        "kind": "plausibility",
        "columns": ["Pay"],
        "counts": {"failing": failing, "rows_checked": 900},
        "text": "some rows break the rule",
        "source": "code",
    }


def test_read_object_withholds_a_small_count_of_an_anomaly_and_code_keeps_it(state, monkeypatch):
    ctx, ws = state
    put_anomalies(ws, [_anomaly("check:small", 3), _anomaly("check:large", 7)], "check:")
    shown = {a["id"]: a for a in _read(monkeypatch, ctx, ws, "anomalies")}
    assert shown["check:small"]["counts"] == {"failing": None, "rows_checked": 900}
    assert shown["check:large"]["counts"] == {"failing": 7, "rows_checked": 900}  # positive control
    stored = {a["id"]: a for a in ws.get("anomalies")}
    assert stored["check:small"]["counts"]["failing"] == 3


def test_read_object_refuses_the_object_that_holds_only_counts_for_code(state, monkeypatch):
    ctx, ws = state
    put(ws, "pair_complete", {"rows": 500, "columns": {"x": 498}}, Actor.code)
    monkeypatch.setattr(engine, "to_engine_spec", lambda harness: harness)
    read = next(t for t in _builtins(engine.build_spec(), ws, []) if t.name == "read_object")
    refused = read.run(ctx, _ReadArgs(name="pair_complete"))
    assert "value" not in refused and "pair_complete" not in refused["objects"]
    assert "profile" in refused["objects"]  # positive control: another object stays listed


@pytest.mark.parametrize(
    ("n_complete", "parts"),
    [(3, {"confirmation": 3}), (997, {"confirmation": 498, "reserve": 499})],
)
def test_read_object_withholds_the_counts_of_a_split_that_name_few_rows(
    state, monkeypatch, n_complete, parts
):
    ctx, ws = state
    split = {"kind": "none", "n_rows": 1000, "n_complete": n_complete, "sizes": parts}
    put(ws, "split", {**split, "parts": parts}, Actor.code)
    shown = _read(monkeypatch, ctx, ws, "split")
    assert (shown["n_complete"], shown["sizes"], shown["parts"]) == (None, {}, {})
    assert ws.get("split")["n_complete"] == n_complete


def test_read_object_keeps_the_counts_of_a_split_with_no_small_count(state, monkeypatch):
    ctx, ws = state
    parts = {"confirmation": 300, "reserve": 200}
    put(ws, "split", {"n_rows": 1000, "n_complete": 500, "sizes": parts, "parts": parts})
    shown = _read(monkeypatch, ctx, ws, "split")
    assert (shown["n_complete"], shown["parts"]) == (500, parts)  # positive control


def test_read_object_withholds_a_share_that_multiplies_back_into_a_small_count(state, monkeypatch):
    ctx, ws = state
    columns = {
        "few_empty": {
            "completeness": {"value": 0.996},
            "validity": {"value": 0.992, "checked": 500},
            "uniqueness": {"value": None, "reason": "few rows"},
        },
        "many_empty": {
            "completeness": {"value": 0.9},
            "validity": {"value": 0.9, "checked": 500},
            "uniqueness": {"value": 0.5},
        },
    }
    quality = {
        "rows": 500,
        "duplicate_rows": 3,
        "unit_candidates": [{"column": "u", "n_units": 40, "n_rows": 497}],
        "columns": columns,
    }
    put(ws, "profile", {"primary": quality}, Actor.code)
    shown = _read(monkeypatch, ctx, ws, "profile")["primary"]
    few, many = shown["columns"]["few_empty"], shown["columns"]["many_empty"]
    assert few["completeness"]["value"] is None and few["validity"]["value"] is None
    assert many == columns["many_empty"]  # positive control
    assert shown["duplicate_rows"] is None
    assert shown["unit_candidates"] == [{"column": "u", "n_units": 40}]
    assert ws.get("profile")["primary"]["duplicate_rows"] == 3


def test_read_object_shows_no_extreme_value_of_an_identifier(tmp_path):
    ctx, ws = prepared(tmp_path, away=True)
    mapped(ctx, ws)
    summary = {"n_valid": 100, "n_missing": 0, "min": 1001.0, "max": 9981.0, "median": 5000.0}
    variables = [
        {"name": "id", "kind": "identifier", "summary": summary},
        {"name": "age", "kind": "single", "summary": summary},
    ]
    put(ws, "data_card", {"variables": variables}, Actor.code)
    stats = {"min": 1002.0, "max": 9980.0, "median": 5000.0}  # the exploration rows
    read = {"n_zero": None, "n_of": 90, "statistics": {**dict.fromkeys(STATISTICS), **stats}}
    put(ws, ZERO_COUNTS, {"key": zero_key(ws), "columns": {"id": read, "age": read}}, Actor.code)
    identifier, measured = AGENT_VIEWS["data_card"](ws, ws.get("data_card"))["variables"]
    assert identifier["summary"]["min"] is None and identifier["summary"]["max"] is None
    assert measured["summary"]["min"] == 1002.0  # positive control: the exploration range shows


def test_a_value_only_the_confirmation_rows_hold_never_reaches_the_model(tmp_path):
    ctx, ws = prepared(tmp_path, away=True)
    mapped(ctx, ws)
    card = copy.deepcopy(ws.get("data_card"))
    pay = next(v for v in card["variables"] if v["name"] == "Pay")
    pay["summary"].update(max=94.8, median=50.0)  # the file's own: a confirmation row holds 94.8
    put(ws, "data_card", card, Actor.code)
    seen = {"n_zero": None, "n_of": 400, "statistics": {**dict.fromkeys(STATISTICS), "max": 92.8}}
    put(ws, ZERO_COUNTS, {"key": zero_key(ws), "columns": {"Pay": seen}}, Actor.code)
    stored = ws.get("data_card")
    view = json.dumps(AGENT_VIEWS["data_card"](ws, stored))
    prompt = json.dumps(describe.batch_request(ctx, None, stored, ["Pay"], "")["task"])
    assert "94.8" not in view and "94.8" not in prompt
    assert "92.8" in view  # positive control: the exploration value is read
    assert ws.get("data_card") == stored and "94.8" in json.dumps(stored)  # code keeps the file's


def _explored(ws, **columns) -> None:
    """Store what the exploration rows hold of the columns, for the stored mask of the run."""
    put(ws, ZERO_COUNTS, {"key": zero_key(ws), "columns": columns}, Actor.code)


def test_the_published_card_shows_no_extreme_value_of_an_identifier(tmp_path):
    ctx, ws = prepared(tmp_path, away=True)
    mapped(ctx, ws)
    card = ws.get("data_card")
    names = [v["name"] for v in card["variables"] if v["summary"].get("min") is not None][:2]
    next(v for v in card["variables"] if v["name"] == names[0])["kind"] = "identifier"
    put(ws, "data_card", card, Actor.code)
    seen = {"n_zero": None, "n_of": 400, "statistics": {**dict.fromkeys(STATISTICS), "min": 3.0}}
    _explored(ws, **dict.fromkeys(names, seen))
    published = {v["name"]: v for v in build_data_card(ws)["variables"]}
    assert published[names[0]]["summary"]["min"] is None
    assert published[names[1]]["summary"]["min"] == 3.0  # positive control: a measure keeps it


def test_the_snapshot_withholds_a_split_with_a_small_part_and_keeps_exact_parts_otherwise(state):
    _, ws = state
    few = {"kind": "none", "n_rows": 1000, "n_complete": 3, "inputs": derived.split_inputs(ws)}
    put(ws, "split", {**few, "sizes": {"confirmation": 3}, "parts": {"confirmation": 3}})
    split = build_snapshot(ws).split
    assert (split["n_complete"], split["sizes"], split["parts"]) == (None, {}, {})
    # execution and the recomputation compare the parts with the rows the draw gives
    parts = {"confirmation": 498, "reserve": 499}
    put(ws, "split", {**few, "n_complete": 997, "sizes": parts, "parts": parts})
    assert build_snapshot(ws).split["parts"] == parts


def test_a_level_count_does_not_rebuild_the_filled_rows_that_are_withheld(tmp_path):
    ctx, ws = prepared(tmp_path, away=True)
    mapped(ctx, ws)
    values = [{"value": "a", "count": 600}, {"value": "b", "count": 397}]
    wide = [{"value": "a", "count": 500}, {"value": "b", "count": 450}]
    variables = [
        {"name": "x", "summary": {"n_valid": 997, "n_missing": 3}, "values": values},
        {"name": "y", "summary": {"n_valid": 950, "n_missing": 50}, "values": wide},
    ]
    put(ws, "data_card", {"variables": variables}, Actor.code)
    _explored(
        ws,
        x={"n_of": 997, "missing": 3, "levels": {"a": 600, "b": 397}},
        y={"n_of": 950, "missing": 50, "levels": {"a": 500, "b": 450}},
    )
    few, many = AGENT_VIEWS["data_card"](ws, ws.get("data_card"))["variables"]
    assert [v["count"] for v in few["values"]] == [None, 397]
    assert many["values"] == wide  # positive control


def test_read_object_withholds_one_side_of_a_range_with_the_other(state, monkeypatch):
    ctx, ws = state
    counts = {"failing": 10, "below": 3, "above": 7}
    put_anomalies(ws, [{**_anomaly("check:r", 10), "counts": counts}], "check:")
    shown = {a["id"]: a for a in _read(monkeypatch, ctx, ws, "anomalies")}
    assert shown["check:r"]["counts"] == {"failing": 10, "below": None, "above": None}
    run = {"rows_checked": 500, "failing": 498, "below": 200, "above": 298, "status": "failed"}
    put(ws, "data_checks", {"checks": [], "runs": {"r": run}}, Actor.code)
    seen = _read(monkeypatch, ctx, ws, "data_checks")["runs"]["r"]
    assert (seen["failing"], seen["below"], seen["above"]) == (None, None, None)
    assert seen["rows_checked"] == 500  # positive control


def test_the_auditor_reads_the_same_views(state):
    ctx, ws = state
    put(ws, "data_card", {"variables": []}, Actor.code)
    split = {"kind": "none", "n_rows": 1000, "n_complete": 3, "sizes": {"confirmation": 3}}
    put(ws, "split", {**split, "parts": {"confirmation": 3}}, Actor.code)
    quality = {"rows": 500, "duplicate_rows": 3, "columns": {}}
    put(ws, "profile", {"primary": quality}, Actor.code)
    seen = review.reviewed(ws)
    assert (seen["split"]["n_complete"], seen["split"]["parts"]) == (None, {})
    assert seen["profile"]["primary"]["duplicate_rows"] is None
    assert review.readable(ws)["profile"]["primary"]["duplicate_rows"] is None
    assert seen["split"]["n_rows"] == 1000  # positive control


def _few_empty(ws) -> dict:
    """``Employment`` with 3 empty cells: its filled rows and its largest level are withheld."""
    card = copy.deepcopy(ws.get("data_card"))
    variable = next(v for v in card["variables"] if v["name"] == "Employment")
    variable["summary"].update(n_valid=597, n_missing=3)
    variable["values"][0]["count"] = 477
    put(ws, "data_card", card, Actor.code)
    return ws.get("data_card")


def test_describe_sends_no_level_count_that_adds_the_filled_rows_back(state):
    _, ws = state
    card = _few_empty(ws)
    llm = ScriptedLLM(describe=lambda c: {"variables": [{"name": "Employment"}]})
    describe.describe_batch(host(llm), llm, card, ["Employment"], "", describe.Log())
    prompt = json.dumps(llm.calls[0].messages)
    label = next(v for v in card["variables"] if v["name"] == "Employment")["values"][1]["value"]
    assert label in prompt  # positive control: the levels are still named
    assert "120" not in prompt and "477" not in prompt and "597" not in prompt  # no count of rows


@pytest.mark.parametrize(
    ("zeros", "of", "shown"),
    [(120, 900, 120), (3, 900, None), (897, 900, None), (0, 900, 0)],
    ids=["many", "few", "few_left", "none"],
)
def test_the_zero_count_of_a_column_reaches_the_agent_unless_it_names_few_rows(
    tmp_path, zeros, of, shown
):
    ctx, ws = prepared(tmp_path, away=True)
    mapped(ctx, ws)
    assert zero_key(ws) is not None
    put(
        ws,
        ZERO_COUNTS,
        {"key": zero_key(ws), "columns": {"Pay": {"n_zero": zeros, "n_of": of, "missing": 0}}},
        Actor.code,
    )
    card = copy.deepcopy(ws.get("data_card"))
    next(v for v in card["variables"] if v["name"] == "Pay")["summary"]["n_zero"] = 261  # the file
    put(ws, "data_card", card, Actor.code)
    read = AGENT_VIEWS["data_card"](ws, ws.get("data_card"))  # what read_object serves
    seen = next(v for v in read["variables"] if v["name"] == "Pay")["summary"]
    assert seen.get("n_zero") == shown  # never the file's 261: one scope, the exploration rows
    assert seen.get("n_zero_of") == of  # the filled cells of the explored rows stay shown
    assert seen["n_valid"] is not None  # positive control: the filled rows stay shown


@pytest.mark.parametrize("open_case", [False, True])
def test_zeros_nobody_read_are_a_limit_and_a_named_zero_removes_it(tmp_path, open_case):
    kind = "explore_dataset" if open_case else "explain"
    ctx, ws = prepared(tmp_path, away=True, kind=kind)
    if not open_case:
        mapped(ctx, ws)
    column = "YearsCode" if open_case else next(c for c in question_columns(ws) if _numeric(ws, c))
    card = copy.deepcopy(ws.get("data_card"))
    held = next(v for v in card["variables"] if v["name"] == column)
    held["measure"], held["summary"]["n_distinct"] = "scale", 9
    put(ws, "data_card", card, Actor.code)
    _explored(ws, **{column: {"n_zero": 40, "n_of": 300}})
    assert column in zeros_unassessed(ws)
    held["summary"]["n_distinct"] = 2  # a 0/1 flag holds 0 as a label, not as a value to doubt
    put(ws, "data_card", card, Actor.code)
    assert column not in zeros_unassessed(ws)
    held["summary"]["n_distinct"] = 9
    put(ws, "data_card", card, Actor.code)
    assert any(f"{column}: the 0s" in x for x in handoff.build_snapshot(ws).table_limits)
    held = ws.get("confirmations") or {}
    put(
        ws,
        "confirmations",
        {"answers": [], **held, "asked": [f"suspect_code:{column}:0"]},
        Actor.code,
    )
    assert column not in zeros_unassessed(ws)  # it was put to the researcher: raised, not unread
    assert column in zeros_raised(ws)  # and it stays a limit until they answer
    assert ZEROS_RAISED.format(column=column) in stated_limits(ws)
    # "not known" is an answer of the researcher, not a missing one, and the limit says so
    put(ws, "confirmations", {**held, "asked": [f"suspect_code:{column}:0"],
                              "not_known": [f"suspect_code:{column}:0"]}, Actor.code)  # fmt: skip
    limits = stated_limits(ws)
    assert ZEROS_NOT_KNOWN.format(column=column) in limits
    assert ZEROS_RAISED.format(column=column) not in limits
    answer = {"kind": "suspect_code", "column": column, "answer": {"values": {"0": "keep"}}}
    put(ws, "confirmations", {**held, "answers": [answer], "asked": []}, Actor.code)
    assert column not in zeros_unassessed(ws)  # positive control: a stored answer is a reading
    assert column not in zeros_raised(ws)
    assert not any(x.startswith(f"{column}: ") for x in stated_limits(ws))


def _numeric(ws, column: str) -> bool:
    return next(v for v in ws.get("data_card")["variables"] if v["name"] == column)["type"] == (
        "numeric"
    )


def test_the_zeros_counted_for_the_agent_are_those_of_the_exploration_rows(tmp_path):
    frame = pair.primary_frame()
    frame.loc[frame.index % 10 == 9, "Bonus"] = "0"  # 60 of 600 rows
    ctx, ws = prepared(tmp_path, away=True, primary=frame.to_csv(index=False).encode())
    mapped(ctx, ws)
    counted = zero_counts_of(ws)["Bonus"]
    assert 5 <= counted["n_zero"] < 60 and counted["n_of"] < 600  # a part of the rows, not the file
    seen = AGENT_VIEWS["data_card"](ws, ws.get("data_card"))
    shown = next(v for v in seen["variables"] if v["name"] == "Bonus")["summary"]
    assert (shown["n_zero"], shown["n_zero_of"]) == (counted["n_zero"], counted["n_of"])
    assert mapping._zeros(ws, "Bonus", 5)["cells_equal_to_0"] == counted["n_zero"]


@pytest.mark.parametrize(
    ("missing", "shown"),
    [(3, None), (50, 950), (98, None), (None, None)],
    ids=["few_empty", "many_empty", "few_empty_elsewhere", "empty_unknown"],
)
def test_few_empty_cells_in_the_explored_rows_withhold_the_count_that_gives_them_back(
    tmp_path, missing, shown
):
    ctx, ws = prepared(tmp_path, away=True)
    mapped(ctx, ws)
    card = copy.deepcopy(ws.get("data_card"))
    card["variables"] = [
        {
            "name": "x",
            "type": "numeric",
            "summary": {"n_valid": 900, "n_missing": 100},
            "values": [{"value": "a", "count": 1}, {"value": "b", "count": 1}],
        },
    ]
    put(ws, "data_card", card, Actor.code)
    read = {
        "n_zero": 60,
        "n_of": 1000 - (missing or 0),
        "missing": missing,
        "levels": {"a": 600, "b": 300},
    }
    if missing is None:
        del read["missing"]
    _explored(ws, x=read)
    view = AGENT_VIEWS["data_card"](ws, ws.get("data_card"))["variables"][0]
    assert view["summary"].get("n_zero_of") == (None if shown is None else 1000 - missing)
    assert [v["count"] for v in view["values"]] == ([None, 300] if shown is None else [600, 300])


def test_a_card_says_why_its_statistics_were_not_read(tmp_path):
    ctx, ws = prepared(tmp_path, away=True)
    assert statistics_scope(ws) == NOT_SPLIT
    mapped(ctx, ws)
    put(ws, ZERO_COUNTS, {"key": "stale", "columns": {}}, Actor.code)
    assert statistics_scope(ws) == NOT_READ_YET
    _explored(ws)
    assert statistics_scope(ws) == NOT_READ_BACK
    _explored(ws, Pay={"n_of": 400, "statistics": dict.fromkeys(STATISTICS)})
    assert statistics_scope(ws) == "exploration rows"  # positive control


def test_the_card_text_names_the_rows_its_statistics_were_read_in(tmp_path):
    ctx, ws = prepared(tmp_path, away=True)
    mapped(ctx, ws)
    card = copy.deepcopy(ws.get("data_card"))
    pay = next(v for v in card["variables"] if v["name"] == "Pay")
    pay["measure"] = "scale"
    put(ws, "data_card", card, Actor.code)
    stats = {**dict.fromkeys(STATISTICS, 5.0), "min": 1.0, "max": 9.0}
    _explored(ws, Pay={"n_of": 321, "n_zero": None, "missing": 0, "statistics": stats})
    text = handoff.build_data_card_markdown(ws)
    row = next(x for x in text.splitlines() if x.startswith("| Pay |") and "321" in x)
    assert "Statistics are read in: exploration rows" in text
    assert str(pay["summary"]["n_valid"]) not in row.split("|")[2]  # the rows read, not the file's


def test_a_zero_count_refuses_rows_that_are_not_the_stored_mask(tmp_path):
    frame = pair.primary_frame()
    frame.loc[frame.index % 10 == 9, "Bonus"] = "0"
    ctx, ws = prepared(tmp_path, away=True, primary=frame.to_csv(index=False).encode())
    mapped(ctx, ws)
    column = "Bonus"
    held = confirm._rows_holding(ctx, ws, column, "0")
    assert held is not None  # positive control: the stored mask counts the zeros
    split = {**ws.get("split"), "mask_digest": "0" * 64}
    put(ws, "split", split, Actor.code)
    assert confirm._rows_holding(ctx, ws, column, "0") is None  # another mask is refused
