import io
import zipfile

import pandas as pd
import pytest
from logos_engine import StepError

from logos_dataset.codebook import find_codebook
from logos_dataset.jsonsafe import to_jsonable
from logos_dataset.reading import read_dataset
from tests.fixtures import make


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


def test_a_zip_the_table_reader_refuses_is_a_validation_error(tmp_path):
    path = _zip(tmp_path, {"../evil.csv": "a,b\n1,2\n"})
    with pytest.raises(StepError, match="unsafe path") as caught:
        read_dataset(path, "z.zip")
    assert caught.value.code == "VALIDATION_ERROR"


def test_a_data_member_over_the_unpacked_limit_is_a_validation_error(tmp_path):
    path = _zip(tmp_path, {"d.csv": "a\n" + "1\n" * 1000})
    with pytest.raises(StepError, match="unpacked") as caught:
        read_dataset(path, "z.zip", max_unpacked_bytes=100)
    assert caught.value.code == "VALIDATION_ERROR"
