"""Layer 1 is the file without loss: read back from its parquet, every cell equals the cell the
file holds, read by an independent reader."""

import csv

import numpy as np
import openpyxl
import pandas as pd
import pyreadstat
import pytest

from logos_data.record import JsonlRecord
from logos_dataset.layers import ReadError, ingest


def _tier1(folder, version_id):
    return pd.read_parquet(folder / "tier1" / f"{version_id}.parquet")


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
        ["1", "1.50", "5191", "Hà Nội", "007"],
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


def test_a_ragged_text_file_is_refused(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("a,b\n1,2\n3\n", encoding="utf-8")
    with pytest.raises(ReadError):
        ingest(path, JsonlRecord(tmp_path / "record"))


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
