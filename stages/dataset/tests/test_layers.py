"""Layer 1 is the file without loss: read back from its parquet, every cell equals the cell the
file holds, read by an independent reader."""

import csv

import numpy as np
import openpyxl
import pandas as pd
import pyreadstat
import pytest

from logos_data.objects import Document
from logos_data.record import JsonlRecord
from logos_dataset.layers import ReadError, ingest, read_arff


def _tier1(folder, version_id):
    return pd.read_parquet(folder / "tier1" / f"{version_id}.parquet")


def test_an_arff_table_keeps_numbers_categories_and_missing_cells(tmp_path):
    path = tmp_path / "credit.arff"
    raw = (b"@relation credit\n@attribute income numeric\n"
           b"@attribute outcome {yes,no}\n@data\n12.5,yes\n?,no\n3,?\n")
    path.write_bytes(raw)
    folder = tmp_path / "record"
    version = ingest(path, JsonlRecord(folder)).version
    frame = _tier1(folder, version.id)
    assert list(frame.columns) == ["income", "outcome"]
    assert frame["income"].iloc[0] == 12.5
    assert pd.isna(frame["income"].iloc[1])
    assert frame["outcome"].iloc[:2].tolist() == ["yes", "no"]
    assert pd.isna(frame["outcome"].iloc[2])
    assert path.read_bytes() == raw


def test_an_invalid_arff_file_is_a_read_error():
    with pytest.raises(ReadError, match="ARFF"):
        read_arff(b"not an ARFF table")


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
    folder = tmp_path / "record"
    version = ingest(path, JsonlRecord(folder)).version
    stored = _tier1(folder, version.id)
    assert version.reader_options["delimiter"] == ";"
    assert list(stored.columns) == rows[0]
    for i, row in enumerate(rows[1:]):
        for j, cell in enumerate(row):
            assert _same(stored.iat[i, j], cell), (i, j, cell, stored.iat[i, j])
    # "1.50" and "007" would change if stored as numbers: they stay text
    assert stored["price"].tolist()[0] == "1.50"
    assert stored["code"].tolist()[0] == "007"


def test_a_row_short_of_cells_is_read_with_them_empty_and_kept_as_short(tmp_path):
    path = tmp_path / "short.csv"
    path.write_text("a,b\n1,2\n3\n4,5,6\n", encoding="utf-8")
    version = ingest(path, JsonlRecord(tmp_path / "record")).version
    assert (version.rows, version.columns) == (3, 3)
    assert version.reader_options["short_rows"] == {"rows": 2, "first": [0, 1]}


def test_an_excel_file_is_kept_cell_for_cell(tmp_path):
    path = tmp_path / "mix.xlsx"
    frame = pd.DataFrame(
        {"cement": [540.0, 332.5, 198.6], "age": [28, 270, 7], "lab": ["A", None, "C"]}
    )
    frame.to_excel(path, index=False)
    folder = tmp_path / "record"
    version = ingest(path, JsonlRecord(folder)).version
    stored = _tier1(folder, version.id)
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
    record = JsonlRecord(tmp_path / "record")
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


def test_a_named_sheet_is_read_as_the_table_and_the_others_stay_documents(tmp_path):
    from logos_dataset.intake import build_intake
    from logos_dataset.layers import read_excel, sheet_names

    path = tmp_path / "bank.xlsx"
    with pd.ExcelWriter(path) as book:
        pd.DataFrame({"id": [1, 2, 3]}).to_excel(book, sheet_name="data", index=False)
        pd.DataFrame({"id": [1, 2], "branch": ["north", "south"]}).to_excel(
            book, sheet_name="branches", index=False
        )
    read = read_excel(path, "branches")
    assert list(read.frame.columns) == ["id", "branch"] and read.options["sheet"] == "branches"
    assert [name for name, _ in read.documents] == ["data"]
    with pytest.raises(ReadError, match="no sheet"):
        read_excel(path, "nowhere")
    data = path.read_bytes()
    assert sheet_names(data, "bank.xlsx") == ["data", "branches"]
    first, second = (build_intake(data, "bank.xlsx", sheet=s) for s in ("data", "branches"))
    assert len(first.frame) == 3 and len(second.frame) == 2
    assert first.output_sha256 != second.output_sha256


def test_spss_user_missing_codes_stay_values_and_are_declared(tmp_path):
    path = tmp_path / "survey.sav"
    frame = pd.DataFrame({"q": [1.0, 2.0, 9.0, 1.0], "w": [0.5, 1.5, 2.5, np.nan]})
    pyreadstat.write_sav(
        frame,
        str(path),
        variable_value_labels={"q": {1.0: "yes", 2.0: "no", 9.0: "refused"}},
        missing_ranges={"q": [9.0]},
    )
    folder = tmp_path / "record"
    ingested = ingest(path, JsonlRecord(folder))
    stored = _tier1(folder, ingested.version.id)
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
    folder = tmp_path / "record"
    version = ingest(path, JsonlRecord(folder)).version
    stored = _tier1(folder, version.id)
    original, _ = pyreadstat.read_dta(str(path), user_missing=True)
    for name in original.columns:
        for i, cell in enumerate(original[name].tolist()):
            assert _same(stored[name].iat[i], cell), (name, i, cell)


def test_an_excel_column_of_numbers_and_words_is_kept_and_checked(tmp_path):
    from logos_dataset.study import check

    path = tmp_path / "mixed.xlsx"
    values = [float(i % 7) + 0.5 for i in range(60)]
    cells = [*values[:50], *["?"] * 10]
    pd.DataFrame({"dose": cells, "x": range(60)}).to_excel(path, index=False)
    folder = tmp_path / "record"
    checked = check(path, JsonlRecord(folder))
    stored = _tier1(folder, checked.profile.columns[0].based_on[0])
    sheet = [[c.value for c in row] for row in openpyxl.load_workbook(path).active.iter_rows()]
    for i, row in enumerate(sheet[1:]):
        assert _same(stored["dose"].iat[i], row[0]), (i, row[0])
    words = [f for f in checked.findings if f.kind == "missing_word"]
    assert [(f.columns, f.counts["levels"]) for f in words] == [(["dose"], {"?": 10})]


def test_negative_zero_and_blank_rows_are_kept(tmp_path):
    path = tmp_path / "odd.csv"
    path.write_text("a,b\n-0,1\n,\n\n3,-0.0\n", encoding="utf-8")
    folder = tmp_path / "record"
    version = ingest(path, JsonlRecord(folder)).version
    stored = _tier1(folder, version.id)
    assert version.rows == 4
    assert stored["a"].tolist()[0] == "-0" and stored["b"].tolist()[3] == "-0.0"
    assert stored.iloc[1:3].isna().all().all()


def test_a_header_with_numbers_as_names_is_a_header(tmp_path):
    path = tmp_path / "years.csv"
    path.write_text("id,2019,2020\n1,5.5,6.25\n2,7.5,8.0\n3,1.5,2.5\n", encoding="utf-8")
    version = ingest(path, JsonlRecord(tmp_path / "record")).version
    assert version.reader_options["header"] is True
    assert version.rows == 3


def test_an_excel_number_beyond_int64_is_read(tmp_path):
    path = tmp_path / "big.xlsx"
    pd.DataFrame({"big": [1e20, 2.0, 3.0], "x": [1, 2, 3]}).to_excel(path, index=False)
    folder = tmp_path / "record"
    version = ingest(path, JsonlRecord(folder)).version
    stored = _tier1(folder, version.id)
    sheet = [[c.value for c in row] for row in openpyxl.load_workbook(path).active.iter_rows()]
    for i, row in enumerate(sheet[1:]):
        assert _same(stored["big"].iat[i], row[0]), (i, row[0])


def _format_cell_by_cell(cells):
    """How a column was first told whole numbers from other text: one cell at a time."""
    from logos_dataset.layers import _INT64_DIGITS, _INTEGER

    present = [c for c in cells if c != ""]
    return bool(present) and all(
        _INTEGER.fullmatch(c) and len(c.lstrip("-")) <= _INT64_DIGITS and str(int(c)) == c
        for c in present
    )


def test_whole_numbers_are_told_at_once_as_cell_by_cell():
    import time

    from logos_dataset.layers import _column_format

    edge = ["1", "-1", "0", "-0", "01", "+1", " 1", "1 ", "1.0", "1e3", "١", "²", "", "1\n2",
            "9" * 18, "9" * 19, "-" + "9" * 18, "-" + "9" * 19, "a", "1_000", "--1",
            "-"]  # fmt: skip
    for cell in edge:
        for cells in ([cell], ["5", cell, "7"], [cell, ""], ["", ""]):
            assert (_column_format(cells) == "int") == _format_cell_by_cell(cells), cells
    many = [str(i) for i in range(-200_000, 200_000)]
    start = time.perf_counter()
    assert _column_format(many) == "int"
    at_once = time.perf_counter() - start
    start = time.perf_counter()
    assert _format_cell_by_cell(many)
    assert at_once * 2 < time.perf_counter() - start


def test_the_cells_of_a_text_file_are_kept_as_written_in_little_memory():
    import tracemalloc

    from logos_dataset.layers import read_text

    rows = [[f"r{i}", str(i % 7), f"{i / 3:.4f}", "yes" if i % 2 else ""] for i in range(40_000)]
    data = ("a,b,c,d\n" + "\n".join(",".join(r) for r in rows) + "\n").encode()
    tracemalloc.start()
    read = read_text(data, ".csv")
    kept, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert list(read.texts) == rows and read.texts == rows and len(read.texts) == len(rows)
    assert read.texts[3] == rows[3]
    # a string of its own for each cell costs some fifty bytes beyond its text: the cells kept,
    # with the table read, stay within a few times the text of the file
    assert kept < 6 * len(data), kept / len(data)
