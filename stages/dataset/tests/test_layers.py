"""Layer 1 is the file without loss: read back from its parquet, every cell equals the cell the
file holds, read by an independent reader."""

import csv
import io

import numpy as np
import openpyxl
import pandas as pd
import pyreadstat
import pytest

from logos_data.objects import Document
from logos_data.record import MemoryRecord
from logos_dataset.layers import ReadError, ingest, read_arff


def _tier1(record, version_id):
    return pd.read_parquet(io.BytesIO(record.tier1[version_id]))


def _same(value, cell) -> bool:
    if cell is None or cell == "":
        return pd.isna(value)
    if isinstance(cell, str) and not isinstance(value, str):
        return float(cell) == float(value)
    if isinstance(cell, int | float) and not isinstance(cell, bool):
        return float(cell) == float(value) if not pd.isna(value) else np.isnan(cell)
    return cell == value


def test_a_text_file_is_kept_cell_for_cell(tmp_path):
    path = tmp_path / "survey.csv"
    rows = [
        ["id", "price", "staff", "note", "code"],
        ["1", "1.50", "5191", "Málaga", "007"],
        ["2", "2.25", "5228.1", "", "12"],
        ["3", "", "5099", "a;b", "3"],
    ]
    with path.open("w", encoding="utf-8", newline="") as out:
        csv.writer(out, delimiter=";").writerows(rows)
    record = MemoryRecord()
    version = ingest(path, record).version
    stored = _tier1(record, version.id)
    assert version.reader_options["delimiter"] == ";"
    assert list(stored.columns) == rows[0]
    for i, row in enumerate(rows[1:]):
        for j, cell in enumerate(row):
            assert _same(stored.iat[i, j], cell), (i, j, cell, stored.iat[i, j])
    # "1.50" and "007" would change if stored as numbers: they stay text
    assert stored["price"].tolist()[0] == "1.50"
    assert stored["code"].tolist()[0] == "007"


def test_an_excel_file_is_kept_cell_for_cell(tmp_path):
    path = tmp_path / "mix.xlsx"
    frame = pd.DataFrame(
        {"cement": [540.0, 332.5, 198.6], "age": [28, 270, 7], "lab": ["A", None, "C"]}
    )
    frame.to_excel(path, index=False)
    record = MemoryRecord()
    version = ingest(path, record).version
    stored = _tier1(record, version.id)
    sheet = openpyxl.load_workbook(path).active
    cells = [[c.value for c in row] for row in sheet.iter_rows()]
    assert list(stored.columns) == cells[0]
    for i, row in enumerate(cells[1:]):
        for j, cell in enumerate(row):
            assert _same(stored.iat[i, j], cell), (i, j, cell, stored.iat[i, j])


def test_every_sheet_of_a_workbook_is_listed_and_none_is_joined(tmp_path):
    """The first sheet is the table; every sheet is listed with its shape, and the text of the
    others (a codebook, a second table) is kept as a document of the workbook, never joined."""
    path = tmp_path / "bank.xlsx"
    with pd.ExcelWriter(path) as book:
        pd.DataFrame({"id": [1, 2, 3], "y": ["yes", "no", "no"]}).to_excel(
            book, sheet_name="data", index=False
        )
        pd.DataFrame({"variable": ["y"], "meaning": ["subscribed a deposit"]}).to_excel(
            book, sheet_name="codebook", index=False
        )
        pd.DataFrame({"id": [1, 2], "branch": ["north", "south"]}).to_excel(
            book, sheet_name="branches", index=False
        )
    record = MemoryRecord()
    version = ingest(path, record).version
    assert (version.rows, version.columns) == (3, 2)
    listed = version.reader_options["sheets"]
    assert [(x["name"], x["rows"], x["columns"]) for x in listed] == [
        ("data", 3, 2), ("codebook", 1, 2), ("branches", 2, 2),
    ]  # fmt: skip
    assert listed[2]["header"] == ["id", "branch"]
    kept = {d.name: d.text for d in record.items(Document)}
    assert "subscribed a deposit" in kept["bank.xlsx: codebook"]
    assert "south" in kept["bank.xlsx: branches"]
    assert all(d.file_sha256 == version.raw_sha256 for d in record.items(Document))


def test_spss_user_missing_codes_stay_values_and_are_declared(tmp_path):
    path = tmp_path / "survey.sav"
    frame = pd.DataFrame({"q": [1.0, 2.0, 9.0, 1.0], "w": [0.5, 1.5, 2.5, np.nan]})
    pyreadstat.write_sav(
        frame,
        str(path),
        variable_value_labels={"q": {1.0: "yes", 2.0: "no", 9.0: "refused"}},
        missing_ranges={"q": [9.0]},
    )
    record = MemoryRecord()
    ingested = ingest(path, record)
    stored = _tier1(record, ingested.version.id)
    original, _ = pyreadstat.read_sav(str(path), user_missing=True)
    for name in original.columns:
        for i, cell in enumerate(original[name].tolist()):
            assert _same(stored[name].iat[i], cell), (name, i, cell)
    assert ingested.version.reader_options["declared_missing"] == {"q": ["9"]}
    assert ingested.version.reader_options["value_labels"]["q"]["9"] == "refused"


def test_a_stata_file_is_kept_cell_for_cell(tmp_path):
    path = tmp_path / "panel.dta"
    frame = pd.DataFrame(
        {"id": [1.0, 1.0, 2.0], "score": [3.25, np.nan, 4.0], "g": ["a", "b", "c"]}
    )
    pyreadstat.write_dta(frame, str(path))
    record = MemoryRecord()
    version = ingest(path, record).version
    stored = _tier1(record, version.id)
    original, _ = pyreadstat.read_dta(str(path), user_missing=True)
    for name in original.columns:
        for i, cell in enumerate(original[name].tolist()):
            assert _same(stored[name].iat[i], cell), (name, i, cell)


def test_a_column_is_whole_numbers_when_every_cell_is_written_as_one():
    from logos_dataset.layers import _column_format

    whole = ["1", "-1", "0", "9" * 18, "-" + "9" * 18]
    # another spelling, another alphabet, or more digits than surely fit in int64: kept as text
    other = ["-0", "01", "+1", " 1", "1 ", "1.0", "1e3", "١", "²", "1\n2", "9" * 19, "-" + "9" * 19,
             "a", "1_000", "--1", "-"]  # fmt: skip
    for cell in [*whole, *other]:
        for cells in ([cell], ["5", cell, "7"], [cell, ""]):
            assert (_column_format(cells) == "int") == (cell in whole), cells
    assert _column_format(["5", "", "7"]) == "int"
    assert _column_format(["", ""]) != "int"


def test_an_arff_table_keeps_numbers_categories_and_missing_cells(tmp_path):
    path = tmp_path / "credit.arff"
    raw = (b"@relation credit\n@attribute income numeric\n"
           b"@attribute outcome {yes,no}\n@data\n12.5,yes\n?,no\n3,?\n")
    path.write_bytes(raw)
    record = MemoryRecord()
    frame = _tier1(record, ingest(path, record).version.id)
    assert list(frame.columns) == ["income", "outcome"]
    assert frame["income"].iloc[0] == 12.5
    assert pd.isna(frame["income"].iloc[1])
    assert frame["outcome"].iloc[:2].tolist() == ["yes", "no"]
    assert pd.isna(frame["outcome"].iloc[2])
    assert path.read_bytes() == raw


def test_an_invalid_arff_file_is_a_read_error():
    with pytest.raises(ReadError, match="ARFF"):
        read_arff(b"not an ARFF table")
