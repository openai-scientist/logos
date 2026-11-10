"""An upload whose quote never closes is refused; a file the engines can read is not."""

import io

import pytest

from management.datasets.csv_inspection import InvalidCsv, inspect_csv


def _inspect(text: str, delimiter: str = ","):
    return inspect_csv(io.BytesIO(text.encode()), delimiter=delimiter)


@pytest.mark.parametrize(
    ("text", "line"),
    [
        ('age,score\n30,"1\n40,2\n50,3\n', 2),
        ('age,score\n30,1\n40,"2\n50,3\n', 3),
        ('age,score\n30,1\n40,2\n50,"3', 4),
        ('"age,score\n30,1\n40,2\n', 1),
    ],
)
def test_a_quote_that_never_closes_names_its_line_and_what_to_do(text, line):
    with pytest.raises(InvalidCsv) as refused:
        _inspect(text)
    message = str(refused.value)
    assert f"Line {line} " in message
    assert "never closed" in message and "upload" in message


def test_a_quote_that_never_closes_in_a_tab_file_is_refused():
    with pytest.raises(InvalidCsv, match="Line 2 "):
        _inspect('age\tscore\n30\t"1\n40\t2\n', delimiter="\t")


@pytest.mark.parametrize(
    ("text", "rows"),
    [
        ('age,note\n30,"a\nb"\n40,c\n', 2),
        ('age,note\n30,"a"b\n40,c\n', 2),
        ('age,note\n30,5" disk\n40,c\n', 2),
        ("age,score\n30,1\n40,2", 2),
        ("age,score\n30,1\n\n40,2\n", 2),
    ],
)
def test_a_file_the_engines_read_keeps_every_row(text, rows):
    assert _inspect(text).row_count == rows


def test_a_row_of_the_wrong_width_names_the_line_it_starts_on():
    with pytest.raises(InvalidCsv, match="Line 4 has 3 values but the header has 2 columns"):
        _inspect('age,note\n30,"a\nb"\n40,c,d\n')


@pytest.mark.parametrize("text", ["", '"'])
def test_a_file_with_nothing_to_read_is_refused(text):
    with pytest.raises(InvalidCsv):
        _inspect(text)
