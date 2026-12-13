"""What of the assistant's analysis may leave the sandbox (``execution.analyse``)."""

from __future__ import annotations

import pytest

from management.workspace.execution.analyse import _checked, _printed
from management.workspace.exposure import OPEN, STRICT

ITEM = {"label": "share yes", "estimate": 0.5, "n": 40}


def test_what_the_code_prints_comes_back_only_where_the_data_may_reach_the_model():
    assert "Nguyen" in _printed("name\nNguyen\n", "", OPEN, [])
    assert "KeyError: 'Nguyen'" in _printed("", "KeyError: 'Nguyen'", OPEN, [])

    assert "Nguyen" not in str(_printed("name\nNguyen\n", "KeyError: 'Nguyen'", STRICT, []))
    shown = _printed('{"age": {"n": 40, "mean": 3.5}, "who": "Nguyen"}', "", STRICT, ["age", "who"])
    assert shown["age"] == {"n": 40, "mean": 3.5}
    assert "Nguyen" not in str(shown)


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
