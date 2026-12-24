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
    # "007" is a number written another way: read as 7, its text kept to write the file back
    assert intake.frame["score"].iloc[2] == 7 and intake.state(2, "score") == "value"
    assert [intake.state(r, "score") for r in (3, 4)] == ["unreadable"] * 2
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


def test_a_number_written_another_way_is_read_as_a_number_and_written_back_as_it_was():
    raw = b"x,y\n0.3,1\n0.30,2\n-999,3\n1.25,4\n"
    intake = build_intake(raw, "floats.csv")
    assert intake.types["x"] == "float"
    assert intake.frame["x"].tolist() == [0.3, 0.3, -999.0, 1.25]
    assert [intake.state(r, "x") for r in range(4)] == ["value"] * 4
    assert {e["text"] for e in intake.exceptions if e["value_kept"]} == {"0.30"}
    assert intake.texts() == readable_from_bytes(raw, "floats.csv").texts
    assert reconstructs(intake, raw, "floats.csv")


def test_every_numeric_cell_of_a_table_with_codes_decimals_and_two_units_keeps_its_value():
    """intake-empties-numeric-cells: a number written another way (Airfoil ``0.00266337``,
    ``71.30``, ``2.66E-3``), the code -999 and values in another unit are numbers; only a cell
    that is no number is left empty, its text in the ledger."""
    rows = [("0.00266337", "71.3", "-999", "812"), ("2.66E-3", "71.30", "12", "0.812"),
            ("0.0310000", "-999", "7", "795"), ("1e2", "39.60", "-999", "0.795"),
            ("0.5", "31.7", "3", "805 mm")]  # fmt: skip
    names = ["thickness", "speed", "count", "length"]
    raw = "\n".join([",".join(names), *(",".join(r) for r in rows)]).encode() + b"\n"
    intake = build_intake(raw, "air.csv", header=True)
    for j, name in enumerate(names):
        for i, row in enumerate(rows):
            if row[j] == "805 mm":
                assert intake.state(i, name) != "value"
                continue
            assert float(intake.frame[name].iloc[i]) == float(row[j]), (name, row[j])
            assert intake.state(i, name) == "value"
    (kept_as_text,) = [e for e in intake.exceptions if not e["value_kept"]]
    assert kept_as_text["text"] == "805 mm"
    assert reconstructs(intake, raw, "air.csv", header=True)


SEMICOLON = (
    b"fixed acidity;volatile acidity;alcohol;quality\n"
    b"7,4;0,7;9,4;5\n"
    b"7,8;0,88;9,8;5\n"
    b"11,2;0,28;9,8;6\n"
    b"7,4;0,045;10;5\n"
    b"6,3;;12,5;7\n"
)


def test_a_decimal_comma_column_is_read_as_numbers_and_its_text_kept_in_the_ledger():
    intake = build_intake(SEMICOLON, "wine.csv", header=True)
    assert intake.types == {
        "fixed acidity": "float",
        "volatile acidity": "float",
        "alcohol": "float",
        "quality": "integer",
    }
    assert intake.frame["fixed acidity"].tolist() == [7.4, 7.8, 11.2, 7.4, 6.3]
    assert intake.frame["volatile acidity"].tolist()[:4] == [0.7, 0.88, 0.28, 0.045]
    assert intake.frame["alcohol"].tolist() == [9.4, 9.8, 9.8, 10.0, 12.5]
    assert intake.state(4, "volatile acidity") == "missing"
    # each cell written with a comma keeps its number; its text goes to the ledger
    rewritten = {(e["row"], e["column"]): e["text"] for e in intake.exceptions}
    assert rewritten[(4, "alcohol")] == "12,5"
    assert all(e["value_kept"] and e["reason"] == ROUND_TRIP_DIFFERS for e in intake.exceptions)
    assert [intake.state(r, "alcohol") for r in range(5)] == ["value"] * 5
    assert reconstructs(intake, SEMICOLON, "wine.csv", header=True)


def test_a_column_of_whole_numbers_with_some_decimal_commas_keeps_every_value():
    raw = (
        b"free sulfur dioxide;total sulfur dioxide;quality;note\n"
        b"11;34;5;dry\n"
        b"25;67;5;sweet\n"
        b"48,5;54;5;dry\n"
        b"17;60;6;sweet\n"
        b"13;40,5;6;dry\n"
    )
    intake = build_intake(raw, "wine.csv", header=True)
    assert intake.types["free sulfur dioxide"] == "float"
    assert intake.types["total sulfur dioxide"] == "float"
    assert intake.forms["quality"] == "int"
    assert intake.forms["note"] == "text"
    assert intake.frame["free sulfur dioxide"].tolist() == [11.0, 25.0, 48.5, 17.0, 13.0]
    assert intake.frame["total sulfur dioxide"].tolist() == [34.0, 67.0, 54.0, 60.0, 40.5]
    assert all(e["value_kept"] for e in intake.exceptions)
    assert reconstructs(intake, raw, "wine.csv", header=True)


def test_whole_numbers_with_thousands_commas_are_not_read_as_decimals():
    raw = b'id;amount\n1;"1,500"\n2;300\n3;12\n4;7\n'
    intake = build_intake(raw, "amounts.csv", header=True)
    assert intake.forms["amount"] == "int"


def test_a_column_of_whole_numbers_with_a_thousands_comma_reads_no_decimal_comma():
    raw = b'id;amount\n1;"1,500"\n2;"2,5"\n3;12\n4;7\n5;9\n'
    intake = build_intake(raw, "amounts.csv", header=True)
    assert intake.forms["amount"] == "int"
    # "1,500" is never one and a half: both commas stay as text in the ledger
    assert intake.frame["amount"].dropna().tolist() == [12, 7, 9]
    assert reconstructs(intake, raw, "amounts.csv", header=True)


def test_whole_numbers_past_a_floats_precision_stay_whole_beside_a_decimal_comma():
    raw = b"id;n\n9007199254740993;1\n9007199254740995;2\n12,5;3\n"
    intake = build_intake(raw, "ids.csv", header=True)
    assert intake.forms["id"] == "int"
    assert intake.frame["id"].tolist()[:2] == [9007199254740993, 9007199254740995]
    assert reconstructs(intake, raw, "ids.csv", header=True)


def test_thousands_written_with_a_comma_are_not_read_as_decimals():
    raw = b'id,amount\n1,"1,500"\n2,"2,300"\n3,"12,000"\n'
    intake = build_intake(raw, "amounts.csv", header=True)
    assert intake.forms["amount"] == "text"
