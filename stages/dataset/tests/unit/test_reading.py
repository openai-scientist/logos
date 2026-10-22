import io
import zipfile
import zlib
from pathlib import Path

import pandas as pd
import pytest
from logos_engine import StepError

from logos_dataset.codebook import find_codebook
from logos_dataset.jsonsafe import to_jsonable
from logos_dataset.reading import read_dataset
from tests.fixtures import make


def test_csv_is_read_as_text_and_keeps_na_visible(so_csv):
    loaded = read_dataset(so_csv, "so.csv")
    assert loaded.source.format == "csv" and loaded.source.delimiter == ","
    assert loaded.source.encoding == "utf-8" and len(loaded.source.sha256) == 64
    assert "NA" in set(loaded.frame["JobSat"]) and loaded.frame["JobSat"].iloc[0] == "2"


@pytest.mark.parametrize(
    ("name", "text", "delimiter"), [("d.csv", "a,b\n1,2\n", ","), ("d.tsv", "a\tb\n1\t2\n", "\t")]
)
def test_delimiter_is_the_one_the_platform_accepts(tmp_path, name, text, delimiter):
    path = tmp_path / name
    path.write_text(text, "utf-8")
    loaded = read_dataset(path, name)
    assert loaded.source.delimiter == delimiter and list(loaded.frame.columns) == ["a", "b"]


def test_a_one_column_csv_with_semicolons_stays_one_column(tmp_path):
    # The Platform reads a CSV with commas only, so this file has one column there.
    path = tmp_path / "one.csv"
    path.write_text("note;kind\na;b\nc;d\ne;f\n", "utf-8")
    loaded = read_dataset(path, "one.csv")
    assert list(loaded.frame.columns) == ["note;kind"] and len(loaded.frame) == 3


def test_header_names_are_trimmed_as_the_platform_trims_them(tmp_path):
    path = tmp_path / "h.csv"
    path.write_text("age, gender\n1,f\n", "utf-8")
    assert list(read_dataset(path, "h.csv").frame.columns) == ["age", "gender"]


def test_csv_falls_back_to_cp1252(tmp_path):
    path = tmp_path / "e.csv"
    path.write_bytes("name,city\nJosé,Zürich\n".encode("cp1252"))
    loaded = read_dataset(path, "e.csv")
    assert loaded.source.encoding == "cp1252" and loaded.frame["name"].iloc[0] == "José"


def test_duplicate_and_empty_names_are_renamed_with_a_gap(tmp_path):
    path = tmp_path / "n.csv"
    path.write_text("a,a,,b\n1,2,3,4\n", "utf-8")
    loaded = read_dataset(path, "n.csv")
    assert list(loaded.frame.columns) == ["a", "a__2", "column_2", "b"]
    assert len(loaded.gaps) == 2


def test_unreadable_file_names_the_file_and_format(tmp_path):
    path = tmp_path / "bad.sav"
    path.write_bytes(b"not a sav file")
    with pytest.raises(StepError, match=r"bad\.sav could not be read as sav") as caught:
        read_dataset(path, "bad.sav")
    assert caught.value.code == "VALIDATION_ERROR"


def test_unknown_extension_is_refused(tmp_path):
    path = tmp_path / "a.docx"
    path.write_bytes(b"x")
    with pytest.raises(StepError, match="not a supported file type"):
        read_dataset(path, "a.docx")


def test_xlsx_uses_the_fullest_sheet_and_names_it_in_a_gap(xlsx_file):
    loaded = read_dataset(xlsx_file, "book.xlsx")
    assert loaded.source.sheet == "Data" and list(loaded.frame.columns) == ["x", "y"]
    assert loaded.gaps == ["workbook has 2 sheets; used Data"]
    assert loaded.frame["x"].iloc[0] == "1"


def test_sav_keeps_labels_value_labels_user_missing_and_measures(sav_file):
    loaded = read_dataset(sav_file, "survey.sav")
    assert loaded.labels["age"] == "Age in years" and loaded.label_sources["age"] == "file"
    assert loaded.value_labels["group"] == {"1": "control", "2": "treated"}
    assert loaded.user_missing["sat"] == ["-99"]
    assert loaded.measures == {"age": "scale", "sat": "ordinal", "group": "nominal"}
    assert loaded.frame["age"].dtype.kind == "f"  # numbers stay numbers


def test_zip_picks_the_largest_data_member_and_applies_the_codebook(so_zip):
    loaded = read_dataset(so_zip, "so.zip")
    assert loaded.source.member == "survey/so_survey.csv"
    assert loaded.source.codebook == "survey/codebook.csv"
    assert loaded.labels["JobSat"] == "How satisfied are you — with your job"
    assert loaded.labels["YearsCode"] == "Years of coding"
    assert loaded.label_sources["YearsCode"] == "codebook"
    assert "Email" not in loaded.labels
    match = loaded.codebook_match
    assert match["matched"] == 4 and "Email" in match["unmatched"]
    assert any("2 data files" in gap for gap in loaded.gaps)


def test_a_file_label_wins_over_a_codebook_label(tmp_path):
    sav = make.write_sav(tmp_path / "s.sav").read_bytes()
    book = pd.DataFrame({"qname": ["age", "group"], "label": ["Codebook age", "Codebook group"]})
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("s.sav", sav)
        archive.writestr("book.csv", book.to_csv(index=False))
    path = tmp_path / "z.zip"
    path.write_bytes(buffer.getvalue())
    loaded = read_dataset(path, "z.zip")
    assert loaded.labels["age"] == "Age in years" and loaded.label_sources["age"] == "file"


@pytest.mark.parametrize(
    "name",
    ["../evil.csv", "/abs/evil.csv", "a/../../evil.csv"],
)
def test_zip_with_unsafe_paths_is_refused(tmp_path, name):
    path = tmp_path / "z.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(name, "a,b\n1,2\n")
    with pytest.raises(StepError, match="unsafe path"):
        read_dataset(path, "z.zip")


def test_zip_with_too_many_members_is_refused(tmp_path):
    path = tmp_path / "z.zip"
    with zipfile.ZipFile(path, "w") as archive:
        for i in range(21):
            archive.writestr(f"f{i}.csv", "a\n1\n")
    with pytest.raises(StepError, match="at most 20"):
        read_dataset(path, "z.zip")


def test_encrypted_zip_member_is_refused(tmp_path):
    path = tmp_path / "z.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("a.csv", "a\n1\n")
    data = bytearray(path.read_bytes())
    # set the "encrypted" bit in the local header and in the central directory entry
    data[6] |= 1
    data[data.rindex(b"PK\x01\x02") + 8] |= 1
    path.write_bytes(bytes(data))
    with pytest.raises(StepError, match="encrypted"):
        read_dataset(path, "z.zip")


def test_to_jsonable_removes_nan_and_inf():
    out = to_jsonable({"a": float("nan"), "b": [float("inf"), 1.5], "c": (float("-inf"),)})
    assert out == {"a": None, "b": [None, 1.5], "c": [None]}


@pytest.mark.parametrize("token", ["NA", "N/A", "nan", "", "  "])
def test_a_missing_token_in_the_sub_question_cell_leaves_the_question_alone(token):
    book = pd.DataFrame(
        {"qname": ["Q1", "Q2"], "question": ["First", "Second"], "sub": [token, "part"]}
    )
    match = find_codebook({"book.csv": book}, ["Q1", "Q2"])
    assert match.labels == {"Q1": "First", "Q2": "Second — part"}


# -- codebook with odd headers, zip member rule, unpacked size -----------------------------


DATA = "age,sex\n" + "1,m\n2,f\n" * 50  # larger than the small codebooks below


def _zip(tmp_path, members: dict[str, bytes | str]):
    path = tmp_path / "z.zip"
    with zipfile.ZipFile(path, "w") as archive:
        for name, content in members.items():
            archive.writestr(name, content)
    return path


def test_a_codebook_with_empty_and_repeated_headers_is_still_read(tmp_path):
    book = "variable,label,,\nage,Age in years,x,y\nsex,Sex,x,y\n"
    path = _zip(tmp_path, {"data.csv": DATA, "book.csv": book})
    loaded = read_dataset(path, "z.zip")
    assert loaded.source.codebook == "book.csv" and loaded.labels["age"] == "Age in years"


def test_a_codebook_that_fails_is_a_warning_not_a_failed_upload(tmp_path, monkeypatch):
    def boom(*_):
        raise RuntimeError("bad table")

    monkeypatch.setattr("logos_dataset.reading.find_codebook", boom)
    path = _zip(tmp_path, {"data.csv": DATA, "book.csv": "variable,label\nage,Age\n"})
    loaded = read_dataset(path, "z.zip")
    assert loaded.source.codebook is None and not loaded.labels
    assert loaded.warnings == ["codebook book.csv not used: bad table"]


def test_a_workbook_in_a_zip_is_a_codebook_candidate_never_the_data(tmp_path):
    book = tmp_path / "codebook.xlsx"
    pd.DataFrame({"variable": ["a", "b"], "label": ["A label", "B label"]}).to_excel(
        book, index=False
    )
    path = _zip(tmp_path, {"data.csv": "a,b\n1,2\n", "codebook.xlsx": book.read_bytes()})
    assert book.stat().st_size > len("a,b\n1,2\n")
    loaded = read_dataset(path, "z.zip")
    assert loaded.source.member == "data.csv" and loaded.source.codebook == "codebook.xlsx"
    assert loaded.labels["a"] == "A label"


def test_a_zip_with_only_a_workbook_or_parquet_has_no_data_file(tmp_path):
    path = _zip(tmp_path, {"book.xlsx": b"x", "t.parquet": b"x"})
    with pytest.raises(StepError, match="has no data file"):
        read_dataset(path, "z.zip")


def test_macosx_and_dot_files_are_not_data(tmp_path):
    path = _zip(
        tmp_path,
        {
            "__MACOSX/big.csv": "a\n" + "1\n" * 100,
            ".hidden.csv": "a\n" + "1\n" * 100,
            "d.csv": "a\n1\n",
        },
    )
    assert read_dataset(path, "z.zip").source.member == "d.csv"


def test_a_data_member_over_the_unpacked_limit_is_refused_before_reading(tmp_path, monkeypatch):
    path = _zip(tmp_path, {"d.csv": "a\n" + "1\n" * 1000})
    called = []
    monkeypatch.setattr("logos_dataset.reading._read_one", lambda *a: called.append(a))
    with pytest.raises(StepError, match="unpacked") as caught:
        read_dataset(path, "z.zip", max_unpacked_bytes=100)
    assert caught.value.code == "VALIDATION_ERROR" and not called


def test_the_member_is_streamed_not_read_whole(tmp_path, monkeypatch):
    def no_read(self, *args, **kwargs):
        raise AssertionError("archive.read loads the member into memory")

    monkeypatch.setattr(zipfile.ZipFile, "read", no_read)
    loaded = read_dataset(_zip(tmp_path, {"d.csv": "a\n1\n2\n"}), "z.zip")
    assert list(loaded.frame["a"]) == ["1", "2"]


@pytest.mark.parametrize("error", [zlib.error("bad data"), EOFError("truncated")])
def test_zip_decompression_errors_are_validation_errors(tmp_path, monkeypatch, error):
    def broken(archive, member, target):
        raise error

    monkeypatch.setattr("logos_dataset.reading._extract", broken)
    with pytest.raises(StepError, match="could not be read as zip") as caught:
        read_dataset(_zip(tmp_path, {"d.csv": "a\n1\n"}), "z.zip")
    assert caught.value.code == "VALIDATION_ERROR"


def test_csv_is_not_read_whole_into_bytes(tmp_path, monkeypatch):
    path = tmp_path / "c.csv"
    path.write_text("a,b\n1,2\n", "utf-8")

    def no_bytes(self):
        raise AssertionError("read_bytes holds a full copy of the file")

    monkeypatch.setattr(Path, "read_bytes", no_bytes)
    assert list(read_dataset(path, "c.csv").frame["a"]) == ["1"]


def test_a_nested_macosx_folder_is_skipped_like_the_platform_skips_it(tmp_path):
    path = _zip(tmp_path, {"x/__MACOSX/big.csv": "a\n" + "1\n" * 100, "d.csv": "a\n1\n"})
    assert read_dataset(path, "z.zip").source.member == "d.csv"


def test_only_the_head_of_a_non_codebook_candidate_is_read(tmp_path, monkeypatch):
    from logos_dataset import reading

    path = _zip(tmp_path, {"d.csv": "a,b\n1,2\n3,4\n", "other.csv": "x,y\n" + "1,2\n" * 1500})
    calls = []
    real = reading._read_table

    def spy(target, ext, nrows=None):
        calls.append((target.name, nrows))
        return real(target, ext, nrows) if nrows is not None else real(target, ext)

    monkeypatch.setattr(reading, "_read_table", spy)
    loaded = read_dataset(path, "z.zip")
    candidate = [n for name, n in calls if name.startswith("candidate_")]
    assert candidate and all(n is not None for n in candidate)
    assert loaded.source.codebook is None
