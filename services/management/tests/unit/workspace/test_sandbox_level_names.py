"""The names of a column's levels an agent's code may print: one held by enough rows is a word, a
rarer one could be a person's own value and is withheld."""

import pandas as pd
import pytest
from logos_agent import CellDisclosure, Withheld

from management.workspace.data.sandbox import levels


def test_a_level_held_by_min_cell_rows_is_a_word_and_a_rarer_one_is_withheld():
    frame = pd.DataFrame({"sex": ["male"] * 6 + ["Male "] * 5 + ["Nguyen Van A"], "age": range(12)})
    words = levels(frame, 5)
    assert words == ["Male ", "male"]
    disclosure = CellDisclosure(min_cell=5)
    shown = {"by_level": {"male": {"n": 6}, "Male ": {"n": 5}}}
    assert disclosure.check(shown, allowed=frozenset([*words, "by_level"])) == shown
    with pytest.raises(Withheld):
        disclosure.check(
            {"by_level": {"Nguyen Van A": {"n": 1}}}, allowed=frozenset([*words, "by_level"])
        )
