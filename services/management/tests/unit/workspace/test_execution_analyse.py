"""What of the assistant's analysis may leave the sandbox (``execution.analyse``)."""

from __future__ import annotations

import pytest

from management.workspace.execution.analyse import _checked, _printed
from management.workspace.exposure import OPEN, STRICT

ITEM = {"label": "share yes", "estimate": 0.5, "n": 40}


def test_what_the_code_prints_comes_back_only_where_the_data_may_reach_the_model():
    assert "Nguyen" in _printed("name\nNguyen\n", "", OPEN, [], 5)
    assert "KeyError: 'Nguyen'" in _printed("", "KeyError: 'Nguyen'", OPEN, [], 5)

    assert "Nguyen" not in str(_printed("name\nNguyen\n", "KeyError: 'Nguyen'", STRICT, [], 5))
    line = '{"age": {"n": 40, "mean": 3.5}, "who": "Nguyen"}'
    shown = _printed(line, "", STRICT, ["age", "who"], 5)
    assert shown["age"] == {"n": 40, "mean": 3.5}
    assert "Nguyen" not in str(shown)
    # the data Workspace raised its smallest group: the same figure is withheld
    assert "3.5" not in str(_printed(line, "", STRICT, ["age", "who"], 50))


def test_a_label_or_a_note_cannot_carry_a_value_out():
    code = 'label = "share yes"; notes = "by group"'
    words = frozenset({"share", "yes", "1"})
    kept = _checked({"items": [ITEM], "notes": "by group"}, 5, code=code, words=words)
    assert kept["items"] == [{"label": "share yes", "n": 40, "estimate": 0.5}]
    assert kept["notes"] == "by group"
    # a note the code built from the data is not the code's own words
    assert _checked({"items": [ITEM], "notes": "Nguyen, 37"}, 5, code=code)["notes"] == ""
    with pytest.raises(ValueError, match="a label holds only"):
        _checked({"items": [{**ITEM, "label": "share Nguyen"}]}, 5, code=code, words=words)
    with pytest.raises(ValueError, match="a computed interval"):
        _checked({"items": [{**ITEM, "low": 0.5, "high": 0.5}]}, 5, code=code)
    with pytest.raises(ValueError, match="fewer than 5"):
        _checked({"items": [{**ITEM, "n": 4}]}, 5, code=code)
    # what interval() drew is said by the platform, whatever the code's notes claim
    call = {"draws": 1000, "units": 22, "rows": 28325, "level": 0.975}
    drew = _checked({"items": [ITEM], "intervals": [call, call, {"units": "x"}]}, 5)["intervals"]
    assert drew == ["interval(): 1000 bootstrap draws of 22 whole units, over 28325 rows, "
                    "for a 0.975 interval"]  # fmt: skip


def test_a_table_leaves_only_as_groups_and_a_curve_names_its_columns():
    rows = [{"fifth": 1, "share": 0.2, "n": 40}, {"fifth": 2, "share": None, "n": 41}]
    table = {"title": "share by fifth", "rows": rows, "x": "fifth", "y": "share"}
    kept = _checked({"items": [], "tables": [table]}, 5)["tables"][0]
    assert kept["rows"] == rows and (kept["x"], kept["y"]) == ("fifth", "share")
    with pytest.raises(ValueError, match="an item, a table or notes"):
        _checked({"items": []}, 5)
    # what was learnt is kept without a number made up to carry it
    assert _checked({"items": [], "notes": "a"}, 5, code="save(notes='a')")["notes"] == "a"
    with pytest.raises(ValueError, match="save each number as an item"):
        _checked({"items": [], "notes": "mean 3.2"}, 5, code="save(notes=f'mean {m}')")
    with pytest.raises(ValueError, match="fewer than 5"):
        _checked({"items": [], "tables": [{**table, "rows": [{**rows[0], "n": 4}]}]}, 5)
    with pytest.raises(ValueError, match="two columns"):
        _checked({"items": [], "tables": [{**table, "y": "rate"}]}, 5)
    # where the data may not reach the model, a cell cannot carry a value out either
    named = {**table, "rows": [{**rows[0], "who": "Nguyen"}]}
    words = frozenset({"share", "by", "fifth", "n", "who"})
    with pytest.raises(ValueError, match="only words of the code"):
        _checked({"items": [], "tables": [named]}, 5, words=words)


def test_an_analysis_stands_under_the_rows_it_read_and_one_never_run_is_said():
    from types import SimpleNamespace

    from management.workspace.execution.service import _carried_out

    fork = {"design": "d", "member": "H1", "part": "sealed", "name": "x", "kind": "agent"}
    done = {"design": "d", "fork": "a", "part": "development", "seq": 7, "result": {"items": []}}
    state = SimpleNamespace(
        analyses=[done], reading={"forks": [{**fork, "fork": "a"}, {**fork, "fork": "b"}]}
    )
    ran, left = _carried_out(state)
    assert ran.part == "development" and "analysis #7" in ran.why
    assert left.part == "sealed" and "**Not carried out**" in left.why
