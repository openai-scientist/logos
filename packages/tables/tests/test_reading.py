import io
import zipfile
import zlib
from pathlib import Path

import pandas as pd
import pytest

from logos_tables.reading import TableError, read_dataset, read_table

BIG_DATA = "a,b\n" + "1,2\n" * 6000  # larger than every companion below


def _zip(tmp_path, members: dict[str, bytes | str]):
    path = tmp_path / "z.zip"
    with zipfile.ZipFile(path, "w") as archive:
        for name, content in members.items():
            archive.writestr(name, content)
    return path


@pytest.mark.parametrize(
    ("name", "text", "delimiter"), [("d.csv", "a,b\n1,2\n", ","), ("d.tsv", "a\tb\n1\t2\n", "\t")]
)
def test_delimiter_is_the_one_the_platform_accepts(tmp_path, name, text, delimiter):
    path = tmp_path / name
    path.write_text(text, "utf-8")
    table = read_table(path, name)
    assert table.source.delimiter == delimiter and list(table.frame.columns) == ["a", "b"]
    assert len(table.source.sha256) == 64


def test_csv_cells_are_text_and_na_stays_visible(tmp_path):
    path = tmp_path / "c.csv"
    path.write_text("a,b\n2,NA\n", "utf-8")
    table = read_table(path, "c.csv")
    assert table.frame["a"].iloc[0] == "2" and table.frame["b"].iloc[0] == "NA"


def test_a_one_column_csv_with_semicolons_stays_one_column(tmp_path):
    path = tmp_path / "one.csv"
    path.write_text("note;kind\na;b\nc;d\ne;f\n", "utf-8")
    table = read_table(path, "one.csv")
    assert list(table.frame.columns) == ["note;kind"] and len(table.frame) == 3


def test_header_names_are_trimmed(tmp_path):
    path = tmp_path / "h.csv"
    path.write_text("age, gender\n1,f\n", "utf-8")
    assert list(read_table(path, "h.csv").frame.columns) == ["age", "gender"]


def test_csv_falls_back_to_cp1252(tmp_path):
    path = tmp_path / "e.csv"
    path.write_bytes("name,city\nJosé,Zürich\n".encode("cp1252"))
    table = read_table(path, "e.csv")
    assert table.source.encoding == "cp1252" and table.frame["name"].iloc[0] == "José"


def test_duplicate_and_empty_names_are_renamed_with_a_gap(tmp_path):
    path = tmp_path / "n.csv"
    path.write_text("a,a,,b\n1,2,3,4\n", "utf-8")
    table = read_table(path, "n.csv")
    assert list(table.frame.columns) == ["a", "a__2", "column_2", "b"]
    assert len(table.gaps) == 2


def test_unreadable_file_names_the_file_and_format(tmp_path):
    path = tmp_path / "bad.sav"
    path.write_bytes(b"not a sav file")
    with pytest.raises(TableError, match=r"bad\.sav could not be read as sav"):
        read_table(path, "bad.sav")


def test_unknown_extension_is_refused(tmp_path):
    path = tmp_path / "a.docx"
    path.write_bytes(b"x")
    with pytest.raises(TableError, match="not a supported file type"):
        read_table(path, "a.docx")


def test_xlsx_uses_the_fullest_sheet_and_names_it_in_a_gap(xlsx_file):
    table = read_table(xlsx_file, "book.xlsx")
    assert table.source.sheet == "Data" and list(table.frame.columns) == ["x", "y"]
    assert table.gaps == ["workbook has 2 sheets; used Data"]
    assert table.frame["x"].iloc[0] == "1"


def test_parquet_is_read_back_as_it_was_written(tmp_path):
    path = tmp_path / "t.parquet"
    pd.DataFrame({"a": ["1", "2"]}).to_parquet(path)
    assert list(read_table(path, "t.parquet").frame["a"]) == ["1", "2"]


def test_sav_keeps_labels_value_labels_user_missing_and_measures(sav_file):
    table = read_table(sav_file, "survey.sav")
    assert table.labels["age"] == "Age in years" and table.label_sources["age"] == "file"
    assert table.value_labels["group"] == {"1": "control", "2": "treated"}
    assert table.user_missing["sat"] == ["-99"]
    assert table.measures == {"age": "scale", "sat": "ordinal", "group": "nominal"}
    assert table.frame["age"].dtype.kind == "f"  # numbers stay numbers


def test_stata_tagged_missing_values_are_missing_and_listed_as_codes(tagged_dta):
    table = read_table(tagged_dta, "tagged.dta")
    assert table.frame["x"].dtype.kind == "f"
    assert table.frame["x"].isna().tolist() == [False, False, True, True, False]
    assert table.user_missing["x"] == [".a", ".b"]


def test_zip_picks_the_largest_data_member_and_reports_the_others(tmp_path):
    path = _zip(tmp_path, {"small.csv": "a\n1\n", "big.csv": "a,b\n" + "1,2\n" * 20})
    table = read_table(path, "z.zip")
    assert table.source.member == "big.csv" and len(table.frame) == 20
    assert any("2 data files" in gap for gap in table.gaps)


@pytest.mark.parametrize("name", ["../evil.csv", "/abs/evil.csv", "a/../../evil.csv"])
def test_zip_with_unsafe_paths_is_refused(tmp_path, name):
    path = _zip(tmp_path, {name: "a,b\n1,2\n"})
    with pytest.raises(TableError, match="unsafe path"):
        read_table(path, "z.zip")


def test_zip_with_too_many_members_is_refused(tmp_path):
    path = _zip(tmp_path, {f"f{i}.csv": "a\n1\n" for i in range(21)})
    with pytest.raises(TableError, match="at most 20"):
        read_table(path, "z.zip")


def test_encrypted_zip_member_is_refused(tmp_path):
    path = _zip(tmp_path, {"a.csv": "a\n1\n"})
    data = bytearray(path.read_bytes())
    # set the "encrypted" bit in the local header and in the central directory entry
    data[6] |= 1
    data[data.rindex(b"PK\x01\x02") + 8] |= 1
    path.write_bytes(bytes(data))
    with pytest.raises(TableError, match="encrypted"):
        read_table(path, "z.zip")


def test_a_zip_with_only_a_workbook_or_parquet_has_no_data_file(tmp_path):
    path = _zip(tmp_path, {"book.xlsx": b"x", "t.parquet": b"x"})
    with pytest.raises(TableError, match="has no data file"):
        read_table(path, "z.zip")


def test_macosx_and_dot_files_are_not_data(tmp_path):
    path = _zip(
        tmp_path,
        {
            "__MACOSX/big.csv": "a\n" + "1\n" * 100,
            "x/__MACOSX/big.csv": "a\n" + "1\n" * 100,
            ".hidden.csv": "a\n" + "1\n" * 100,
            "d.csv": "a\n1\n",
        },
    )
    assert read_table(path, "z.zip").source.member == "d.csv"


def test_a_data_member_over_the_unpacked_limit_is_refused_before_reading(tmp_path, monkeypatch):
    path = _zip(tmp_path, {"d.csv": "a\n" + "1\n" * 1000})
    called = []
    monkeypatch.setattr("logos_tables.reading._read_one", lambda *a: called.append(a))
    with pytest.raises(TableError, match="unpacked"):
        read_table(path, "z.zip", max_unpacked_bytes=100)
    assert not called


def test_the_member_is_streamed_not_read_whole(tmp_path, monkeypatch):
    def no_read(self, *args, **kwargs):
        raise AssertionError("archive.read loads the member into memory")

    monkeypatch.setattr(zipfile.ZipFile, "read", no_read)
    table = read_table(_zip(tmp_path, {"d.csv": "a\n1\n2\n"}), "z.zip")
    assert list(table.frame["a"]) == ["1", "2"]


@pytest.mark.parametrize("error", [zlib.error("bad data"), EOFError("truncated")])
def test_zip_decompression_errors_are_table_errors(tmp_path, monkeypatch, error):
    def broken(archive, member, target):
        raise error

    monkeypatch.setattr("logos_tables.reading._extract", broken)
    with pytest.raises(TableError, match="could not be read as zip"):
        read_table(_zip(tmp_path, {"d.csv": "a\n1\n"}), "z.zip")


def test_csv_is_not_read_whole_into_bytes(tmp_path, monkeypatch):
    path = tmp_path / "c.csv"
    path.write_text("a,b\n1,2\n", "utf-8")

    def no_bytes(self):
        raise AssertionError("read_bytes holds a full copy of the file")

    monkeypatch.setattr(Path, "read_bytes", no_bytes)
    assert list(read_table(path, "c.csv").frame["a"]) == ["1"]


def test_companions_are_returned_only_when_asked(tmp_path):
    path = _zip(tmp_path, {"d.csv": "a,b\n" + "1,2\n" * 20, "book.csv": "variable,label\na,A\n"})
    assert read_table(path, "z.zip").companions == {}
    found = read_table(path, "z.zip", companions=True).companions
    assert list(found) == ["book.csv"] and list(found["book.csv"]["label"]) == ["A"]


def test_a_workbook_in_a_zip_is_a_companion_never_the_data(tmp_path):
    book = io.BytesIO()
    pd.DataFrame({"variable": ["a", "b"], "label": ["A", "B"]}).to_excel(book, index=False)
    path = _zip(tmp_path, {"data.csv": "a,b\n1,2\n", "codebook.xlsx": book.getvalue()})
    table = read_table(path, "z.zip", companions=True)
    assert table.source.member == "data.csv" and list(table.companions) == ["codebook.xlsx"]


def test_only_the_head_of_a_companion_that_names_no_column_is_read(tmp_path, monkeypatch):
    from logos_tables import reading

    path = _zip(tmp_path, {"d.csv": BIG_DATA, "other.csv": "x,y\n" + "1,2\n" * 1500})
    calls = []
    real = reading._read_table

    def spy(target, ext, nrows=None):
        calls.append((target.name, nrows))
        return real(target, ext, nrows)

    monkeypatch.setattr(reading, "_read_table", spy)
    table = read_table(path, "z.zip", companions=True)
    candidate = [n for name, n in calls if name.startswith("candidate_")]
    assert candidate and all(n is not None for n in candidate)
    assert table.companions == {}


def test_a_long_companion_that_names_a_column_is_read_whole(tmp_path):
    book = "variable,label\na,A\n" + "".join(f"v{i},L{i}\n" for i in range(1500))
    path = _zip(tmp_path, {"d.csv": BIG_DATA, "book.csv": book})
    found = read_table(path, "z.zip", companions=True).companions
    assert len(found["book.csv"]) == 1501


def test_read_dataset_names_the_file_when_it_cannot_be_read(tmp_path):
    path = tmp_path / "bad.sav"
    path.write_bytes(b"not a sav file")
    with pytest.raises(TableError, match=r"bad\.sav could not be read as sav"):
        read_dataset(path, "bad.sav")
