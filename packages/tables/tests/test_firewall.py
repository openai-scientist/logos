import json

import pandas as pd
import pytest
from logos_contract.jobs import TableAsk, TableCall

from logos_tables import firewall, ops
from logos_tables.firewall import (
    WITHHELD,
    FirewallError,
    TableNames,
    answer_screened,
    check_answer,
    names_of,
    screened,
    screened_call,
)

TOKEN = "Zq7-cell-token-4417"


@pytest.fixture
def frame():
    n = 40
    return pd.DataFrame(
        {
            "name": [TOKEN] + [f"person{i}" for i in range(n - 1)],
            "setting": ["Remote", "Office", "Hybrid", "Remote"] * (n // 4),
            "pay": [100 + i for i in range(n)],
        }
    )


def _ask(*calls: TableCall) -> TableAsk:
    return TableAsk(filename="t.csv", calls=list(calls))


def test_a_clean_answer_passes_unchanged(frame):
    ask = _ask(TableCall(op="quality", args={"min_cell": 5}), TableCall(op="hash", args={}))
    raw = ops.answer_calls(frame, ask.calls)
    assert answer_screened(frame, ask) == raw
    assert not any(WITHHELD in json.dumps(a) for a in raw)


def test_the_unit_candidates_and_the_overlap_of_a_split_pass_the_firewall(frame):
    people = pd.DataFrame(
        {
            "subject": [f"p{i // 2}" for i in range(400)],
            "sex": ["f" if (i // 2) % 2 else "m" for i in range(400)],
            "year": [1950 + (i // 2) % 50 for i in range(400)],
            "score": [float(i) for i in range(400)],
        }
    )
    split = {"seed_sha256": "ab" * 32, "fractions": {"confirmation": 0.6, "reserve": 0.4}}
    ask = _ask(
        TableCall(op="quality", args={"min_cell": 5}),
        TableCall(op="complete", args={"groups": [["score"]], "split": split}),
    )
    raw = ops.answer_calls(people, ask.calls)
    assert raw[0]["quality"]["unit_candidates"][0]["column"] == "subject"
    assert raw[1]["overlap"] == {"units": 0, "copies": 0}
    assert answer_screened(people, ask) == raw


def test_the_rows_per_level_pass_the_firewall(frame):
    ask = _ask(TableCall(op="complete", args={"groups": [], "per_level": [str(frame.columns[0])]}))
    assert "per_level" in answer_screened(frame, ask)[0]


def test_the_rows_within_levels_pass_the_firewall(frame):
    within = {"setting": {"levels": ["Remote"]}}
    ask = _ask(TableCall(op="complete", args={"groups": [["pay"]], "within": within}))
    assert answer_screened(frame, ask)[0]["within"] == {"setting": {"rows": 20, "complete": 20}}


def test_a_cell_in_a_raw_answer_is_stopped(frame, monkeypatch):
    leaking = {"rows": 40, "first": TOKEN}
    monkeypatch.setitem(ops.OPS, "hash", lambda _frame, _args: leaking)
    ask = _ask(TableCall(op="quality", args={"min_cell": 5}), TableCall(op="hash", args={}))
    raw = ops.answer_calls(frame, ask.calls)
    # positive control: the token is in the raw answer, so a clean result below means a stop
    assert TOKEN in json.dumps(raw)
    names = names_of(frame, ask)
    assert TOKEN not in names.columns | names.levels
    with pytest.raises(FirewallError):
        check_answer(raw[1], ask, names)
    seen = answer_screened(frame, ask)
    assert TOKEN not in json.dumps(seen)
    assert seen[0] == raw[0]
    assert seen[1] == {"error": WITHHELD}


def test_a_negative_number_is_stopped():
    ask = _ask(TableCall(op="hash", args={}))
    (seen,) = screened([{"rows": -3}], ask, TableNames())
    assert seen == {"error": WITHHELD}


def test_a_level_under_min_cell_is_not_a_label(frame):
    rare = frame.assign(setting=["Rare"] + ["Remote"] * 39)
    ask = _ask(TableCall(op="missingness", args={"min_cell": 5}))
    assert "Rare" not in names_of(rare, ask).levels
    assert "Remote" in names_of(rare, ask).levels


def test_a_direct_call_passes_unchanged_and_stops_a_cell(frame, monkeypatch):
    args = {"min_cell": 5}
    raw = ops.OPS["quality"](frame, args)
    assert screened_call(frame, "quality", args) == raw
    leaking = {"quality": {"first": TOKEN}}
    monkeypatch.setattr(firewall, "_UNLISTED", {"exposure_scan": lambda _f, _a: leaking})
    # positive control: the token is in the raw answer of the operation
    assert TOKEN in json.dumps(firewall._UNLISTED["exposure_scan"](frame, {}))
    seen = screened_call(frame, "exposure_scan", {"outcomes": ["pay"], "min_cell": 5})
    assert seen == {"error": WITHHELD}


def test_a_direct_call_names_levels_only_for_the_operations_that_name_them(frame, monkeypatch):
    shown = {"quality": {"Remote": 1}}
    monkeypatch.setitem(ops.OPS, "relations", lambda _f, _a: shown)
    monkeypatch.setitem(ops.OPS, "hash", lambda _f, _a: shown)
    assert screened_call(frame, "relations", {"min_cell": 5}) == shown
    assert screened_call(frame, "hash", {}) == {"error": WITHHELD}


def test_a_direct_call_takes_the_larger_floor_of_the_default_and_the_request(frame, monkeypatch):
    rare = frame.assign(setting=["Rare"] * 3 + ["Remote"] * 37)
    monkeypatch.setitem(ops.OPS, "relations", lambda _f, _a: {"levels": ["Rare"]})
    assert screened_call(rare, "relations", {"min_cell": 1}) == {"error": WITHHELD}
    monkeypatch.setitem(ops.OPS, "relations", lambda _f, _a: {"levels": ["Remote"]})
    assert screened_call(rare, "relations", {"min_cell": 38}) == {"error": WITHHELD}
    assert screened_call(rare, "relations", {"min_cell": 5}) == {"levels": ["Remote"]}


def test_a_relations_answer_with_an_exposure_r2_passes_and_a_foreign_key_is_stopped():
    n = 200
    frame = pd.DataFrame(
        {"x": [float(i % 17) for i in range(n)], "g": ["u", "v", "w", "z"] * (n // 4)}
    )
    columns = [
        {"name": "x", "kind": "numeric", "levels": [], "missing": []},
        {"name": "g", "kind": "categorical", "levels": [], "missing": []},
    ]
    call = TableCall(
        op="relations",
        args={
            "columns": columns,
            "related": ["x", "g"],
            "exposure_fit": {"exposure": "x", "covariates": ["g"]},
            "min_cell": 5,
            "max_levels": 10,
        },
    )
    ask = _ask(call)
    [answer] = ops.answer_calls(frame, ask.calls)
    assert "r2" in answer["exposure_r2"]  # positive control: the new words are in the raw answer
    assert answer_screened(frame, ask) == [answer]
    names = names_of(frame, ask)
    with pytest.raises(FirewallError):
        check_answer({**answer, "exposure_r2": {"smuggled": 0.5}}, ask, names)
