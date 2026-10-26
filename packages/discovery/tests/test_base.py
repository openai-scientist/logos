import pytest

from logos_discovery.sources.base import (
    clean_text,
    file_format,
    named_with_format,
    plain_query,
)


@pytest.mark.parametrize(
    ("filename", "declared", "expected"),
    [
        ("data.csv", None, "csv"),
        (None, "CSV", "csv"),
        ("download", "text/tab-separated-values", "tsv"),
        ("survey.TAB", None, "tsv"),
        ("x.xlsx", None, "xlsx"),
        (None, "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", "xlsx"),
        ("x.zsav", None, "zsav"),
        ("x.dta", "application/x-stata-14", "dta"),
        ("https://example.org/a/b.csv?download=1", None, "csv"),
        ("report.pdf", "PDF", None),
        ("old.xls", "XLS", None),
        ("table.parquet", None, None),
        (None, None, None),
    ],
)
def test_file_format(filename, declared, expected):
    assert file_format(filename, declared) == expected


def test_declared_format_wins_over_a_misleading_name():
    assert file_format("export.php", "CSV") == "csv"


def test_named_with_format_keeps_a_matching_extension_and_fixes_others():
    assert named_with_format("https://x.org/a/data.csv", "csv", "f") == "data.csv"
    assert named_with_format("Survey.tab", "tsv", "f") == "Survey.tsv"
    assert named_with_format("https://x.org/download", "csv", "fallback") == "download.csv"
    assert named_with_format("", "csv", "fallback") == "fallback.csv"


def test_clean_text_and_plain_query():
    assert clean_text("<b>Soil</b>  data\n here") == "Soil data here"
    assert (
        plain_query('income: "household" AND (survey)/2020') == "income household AND survey 2020"
    )


def test_a_zip_declared_as_csv_is_a_zip():
    assert file_format("https://www150.statcan.gc.ca/n1/tbl/csv/11100032-eng.zip", "CSV") == "zip"


def test_an_archive_other_than_zip_is_not_a_table():
    assert file_format("https://example.org/data/table.csv.gz", "CSV") is None
