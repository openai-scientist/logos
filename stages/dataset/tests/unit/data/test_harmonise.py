import pandas as pd

from logos_dataset.data.harmonise import normalise_text, pair_overlap, same_name_pairs


def test_normalise_text_quotes_spaces():
    text = "  I’m “in” the   ‘set’ "
    assert normalise_text(text) == "I'm \"in\" the 'set'"


def test_same_name_pairs_in_primary_order():
    a = pd.DataFrame(columns=["x", "y", "z"])
    b = pd.DataFrame(columns=["z", "x", "q"])
    assert same_name_pairs(a, b) == ["x", "z"]


def test_overlap_normalises_curly_apostrophe():
    primary = pd.Series(["Don’t know", "Yes", "No"])
    validation = pd.Series(["Don't know", "Yes", "Maybe"])
    assert pair_overlap(primary, validation) == round(2 / 3, 4)


def test_overlap_value_map_and_multi_select():
    primary = pd.Series(["Python;Go", "Rust"])
    validation = pd.Series(["Python;Golang", "Rust;C"])
    assert pair_overlap(primary, validation) == round(2 / 3, 4)
    assert pair_overlap(primary, validation, {"Go": "Golang"}) == 1.0


def test_overlap_numeric_pair_is_one():
    assert pair_overlap(pd.Series([1, 2]), pd.Series([3.5])) == 1.0
