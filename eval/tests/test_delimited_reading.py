"""The table the engines read is the table the independent recomputation reads (S5): each takes a
delimited text file apart by the same rule, with its own code."""

import sys
from pathlib import Path

import pytest
from logos_tables.reading import read_table

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "packages" / "recompute" / "src"))
from logos_recompute.core import read_table as recompute_table  # noqa: E402

COLUMNS = ["Study_Hours", "Sleep_Hours", "Exam_Score"]


@pytest.mark.parametrize(
    ("filename", "content", "columns"),
    [
        ("scores.csv", "Study_Hours,Sleep_Hours,Exam_Score\n3,7,70\n5,6,81\n", COLUMNS),
        ("scores.csv", "Study_Hours;Sleep_Hours;Exam_Score\n3,5;7;70\n5;6;81\n", COLUMNS),
        ("scores.tsv", "Study_Hours\tSleep_Hours\tExam_Score\n3\t7\t70\n5\t6\t81\n", COLUMNS),
        ("scores.csv", "hours;week,score\n3,70\n5,81\n", ["hours;week", "score"]),
    ],
)
def test_the_engines_and_the_recomputation_read_the_same_cells(
    tmp_path, filename, content, columns
):
    path = tmp_path / filename
    path.write_bytes(content.encode())
    ours = read_table(path, filename).frame
    theirs = recompute_table(path)
    assert list(ours.columns) == list(theirs.columns) == columns
    assert ours.astype(str).values.tolist() == theirs.astype(str).values.tolist()
