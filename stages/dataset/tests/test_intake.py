"""The Intake keeps every cell of the raw file: a cell its column cannot type stays as text in the
ledger and is marked unreadable, never missing; a declared missing code keeps its value; the typed
table and the ledger give back every cell of the raw file."""

import pandas as pd
import pyreadstat
import pytest

from logos_dataset.intake import (
    NOT_A_NUMBER,
    ROUND_TRIP_DIFFERS,
    Intake,
    IntakeError,
    build_intake,
    mismatches,
    reconstructs,
)
from logos_dataset.rebuild import readable_from_bytes

CSV = (
    b"id,score,city\n"
    b"1,10,hanoi\n"
    b"2,12,hue\n"
    b"3,007,hanoi\n"
    b'4,"1,5",hue\n'
    b"5,N/A,hanoi\n"
    b"6,15,hue\n"
    b"7,,hanoi\n"
    b"8,20,hue\n"
)


def test_a_cell_the_column_cannot_type_keeps_its_text_and_is_not_missing():
    intake = build_intake(CSV, "scores.csv")
    assert intake.types["score"] == "integer"
    assert str(intake.frame["score"].dtype) == "Int64"
    kept = {(e["row"], e["text"], e["reason"]) for e in intake.exceptions}
    assert kept == {
        (2, "007", ROUND_TRIP_DIFFERS),
        (3, "1,5", NOT_A_NUMBER),
        (4, "N/A", NOT_A_NUMBER),
    }
    assert all(e["column"] == "score" for e in intake.exceptions)
    assert [intake.state(r, "score") for r in (2, 3, 4)] == ["unreadable"] * 3
    # only the empty cell of the file is missing
    assert intake.state(6, "score") == "missing"
    assert intake.missing("score") == 1
    assert intake.state(0, "score") == "value"


def test_the_intake_gives_back_every_cell_of_the_raw_file():
    intake = build_intake(CSV, "scores.csv")
    readable = readable_from_bytes(CSV, "scores.csv")
    assert intake.texts() == readable.texts
    assert mismatches(intake, readable) == 0
    assert reconstructs(intake, CSV, "scores.csv")


def test_a_stored_intake_reads_back_whole_and_still_gives_back_the_raw_file():
    intake = build_intake(CSV, "scores.csv")
    again = Intake.load(intake.table_bytes(), intake.ledger_bytes())
    assert again.output_sha256 == intake.output_sha256
    assert again.exceptions == intake.exceptions
    assert reconstructs(again, CSV, "scores.csv")
    # a raw file that changed since is not given back
    assert not reconstructs(again, CSV.replace(b"hanoi", b"hcm"), "scores.csv")


def test_an_intake_that_loses_a_cell_is_refused(monkeypatch):
    import logos_dataset.intake as module

    monkeypatch.setattr(module, "mismatches", lambda intake, readable: 1)
    with pytest.raises(IntakeError):
        module.build_intake(CSV, "scores.csv")


def test_a_declared_missing_code_keeps_its_value_and_is_marked(tmp_path):
    path = tmp_path / "survey.sav"
    frame = pd.DataFrame({"age": [21.0, 34.0, 99.0, 45.0], "income": [1.0, 2.0, 3.0, -9.0]})
    pyreadstat.write_sav(frame, str(path), missing_ranges={"age": [99], "income": [-9]})
    intake = build_intake(path.read_bytes(), "survey.sav")
    assert intake.coded_missing == {"age": ["99"], "income": ["-9"]}
    assert intake.frame["age"].tolist()[2] == 99
    assert intake.state(2, "age") == "coded_missing"
    assert intake.state(3, "income") == "coded_missing"
    assert intake.state(0, "age") == "value"
    assert intake.missing("age") == 0
    assert reconstructs(intake, path.read_bytes(), "survey.sav")
