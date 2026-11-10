import pandas as pd

from logos_tables.harmonise import (
    normalise_text,
    validation_levels,
)


def test_normalise_text_quotes_spaces():
    text = "  I’m “in” the   ‘set’ "
    assert normalise_text(text) == "I'm \"in\" the 'set'"


def test_validation_levels_are_labels_of_levels_with_enough_rows_most_frequent_first():
    series = pd.Series(["b"] * 3 + ["a"] * 3 + ["c"] * 5 + ["rare"] + ["x; y"] * 4)
    assert validation_levels(series, min_cell=3, max_levels=3) == ["c", "x", "y"]
    assert validation_levels(series, min_cell=3, max_levels=10) == ["c", "x", "y", "a", "b"]
