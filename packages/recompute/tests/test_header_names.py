"""The second path names the columns of a file as the Platform does on upload, so a header with a
tab or a space at the edge of a name, an empty name or a repeated one reads as the plan names it."""

from __future__ import annotations

from pathlib import Path

from logos_recompute.core import header_names, read_table


def test_a_name_with_a_tab_at_its_end_reads_as_the_trimmed_name(tmp_path: Path):
    path = tmp_path / "data.csv"
    path.write_text('Course;"Daytime/evening attendance\t";Target\n33;1;Dropout\n171;0;Graduate\n')
    frame = read_table(path)
    assert list(frame.columns) == ["Course", "Daytime/evening attendance", "Target"]
    assert frame["Daytime/evening attendance"].tolist() == ["1", "0"]
    assert len(frame) == 2


def test_empty_and_repeated_names_follow_the_platform_rule():
    assert header_names([" a ", "", "a", "a"]) == ["a", "column_1", "a__2", "a__3"]
