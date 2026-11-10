from types import SimpleNamespace

import pandas as pd
import pytest

from logos_tables.masks import (
    TOKEN_ATTR,
    as_missing,
    column_cells,
    number_text,
    occurs,
    settled_mask,
    valid_mask,
)


class _Settings:
    numeric_share = 0.98
    text_codes_max = 5


def _table(fmt: str = "csv", user_missing: dict[str, list[str]] | None = None):
    return SimpleNamespace(source=SimpleNamespace(format=fmt), user_missing=user_missing or {})


@pytest.mark.parametrize("cell", ["inf", "-inf", "Infinity"])
def test_a_number_column_stays_numeric_when_a_text_file_holds_an_infinite_cell(cell):
    cells = column_cells(pd.Series(["1.5", "2.5", cell, "3.5"]), "x", _table(), _Settings())
    assert (cells.vtype, cells.n_valid, cells.text_codes) == ("numeric", 3, False)
    assert cells.numbers.tolist() == [1.5, 2.5, 3.5]


def test_a_word_beside_numbers_is_still_text_when_infinite_cells_are_set_aside():
    column = pd.Series(["1.5", "2.5", "inf", "unknown"])
    assert column_cells(column, "x", _table(), _Settings()).vtype == "string"


def test_a_column_of_only_infinite_cells_has_no_valid_cell():
    cells = column_cells(pd.Series(["inf", "-inf"]), "x", _table(), _Settings())
    assert cells.n_valid == 0


@pytest.mark.parametrize(("value", "text"), [(7.0, "7"), (-99.0, "-99"), (2.5, "2.5")])
def test_a_stored_number_is_written_without_a_trailing_zero(value, text):
    assert number_text(value) == text


def test_a_text_column_is_valid_where_it_is_not_empty_or_a_missing_token():
    column = pd.Series(["3", "NA", "", " ", "4"])
    assert valid_mask(column, "x", _table(), _Settings()).tolist() == [
        True,
        False,
        False,
        False,
        True,
    ]


def test_a_cell_of_spaces_or_a_token_with_spaces_is_missing_as_the_profile_reads_it():
    frame = pd.DataFrame({"x": [" ", " NA", "NA ", "yes", "no"], "n": [1, 2, 3, 4, 5]})
    out = as_missing(frame)
    assert out["x"].isna().tolist() == [True, True, True, False, False]
    assert out["n"].isna().sum() == 0
    assert out.attrs[TOKEN_ATTR] == {"x": {"NA": 2}}


def test_the_token_counts_are_shared_by_the_frames_made_from_the_table():
    # pandas copies the attributes of a frame at every operation; on a wide survey a copy of the
    # counts of every column was a third of the time of a whole screening
    frame = pd.DataFrame({"x": ["NA", "yes", "no"], "y": ["None", "a", "b"]})
    out = as_missing(frame)
    counts = out.attrs[TOKEN_ATTR]
    assert out.copy().attrs[TOKEN_ATTR] is counts
    assert out["x"].isna().attrs[TOKEN_ATTR] is counts
    assert counts == {"x": {"NA": 1}, "y": {"None": 1}}  # positive control: the counts are there


def test_a_word_kept_as_an_answer_stays_however_the_file_spaces_it():
    frame = pd.DataFrame({"x": [" None", "None ", "NA", "yes", "no"]})
    out = as_missing(frame, {"x": ["None"]})
    assert out["x"].isna().tolist() == [False, False, True, False, False]
    assert out.attrs[TOKEN_ATTR] == {"x": {"NA": 1}}


def test_a_code_the_file_named_is_not_valid_in_a_statistical_file():
    column = pd.Series(["1", "-99", "2"])
    table = _table("sav", {"x": ["-99"]})
    assert valid_mask(column, "x", table, _Settings()).tolist() == [True, False, True]


def test_a_float_column_is_valid_where_it_is_a_number_and_not_a_file_code():
    column = pd.Series([1.0, -99.0, None, 2.5])
    table = _table("sav", {"x": ["-99"]})
    assert valid_mask(column, "x", table, _Settings()).tolist() == [True, False, False, True]


def test_settled_mask_counts_blank_zero_as_valid_and_new_missing_levels_as_missing():
    column = pd.Series([None, "3", "I don't know", ""])
    valid = pd.Series([False, True, True, False])
    zero = SimpleNamespace(blank_means="0", missing_values=[])
    assert settled_mask(column, zero, valid).tolist() == [True, True, True, True]
    missing = SimpleNamespace(blank_means=None, missing_values=["I don't know"])
    assert settled_mask(column, missing, valid).tolist() == [False, True, False, False]


def test_settled_mask_counts_a_blank_written_as_na_as_zero_when_blank_means_is_set():
    column = pd.Series(["3", "NA", "", "-99"])
    valid = pd.Series([True, False, False, False])
    zero = SimpleNamespace(blank_means="0", missing_values=["NA", "-99"])
    assert settled_mask(column, zero, valid).tolist() == [True, True, True, False]
    kept = SimpleNamespace(blank_means=None, missing_values=["NA"])
    assert settled_mask(column, kept, valid).tolist() == [True, False, False, False]


def test_settled_mask_matches_a_missing_code_in_a_float_column():
    column = pd.Series([1.0, 99.0, None, 2.5])
    valid = pd.Series([True, True, False, True])
    coded = SimpleNamespace(blank_means=None, missing_values=["99"])
    assert settled_mask(column, coded, valid).tolist() == [True, False, False, True]
    text = pd.Series(["1", "99", None, "x"])
    assert settled_mask(text, coded, valid).tolist() == [True, False, False, True]


def test_a_text_code_matches_its_float_spelling():
    column = pd.Series(["-99.0", "-99", "45.0", "50"])
    valid = pd.Series(True, index=column.index)
    coded = SimpleNamespace(blank_means=None, missing_values=["-99"])
    assert settled_mask(column, coded, valid).tolist() == [False, False, True, True]


def test_occurs_finds_a_code_however_the_file_spells_the_number():
    assert occurs(pd.Series(["1", "-99.0"]), "-99")
    assert occurs(pd.Series([1.0, 99.0]), "99")
    assert not occurs(pd.Series(["1", "2"]), "99")
