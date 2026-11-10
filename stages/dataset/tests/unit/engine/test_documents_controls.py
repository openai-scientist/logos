"""Which documentation a model may read, and what a passage has to say to back a rule."""

import io
import zipfile

import pandas as pd
import pytest

from logos_dataset import documents
from logos_dataset.workspace import put
from tests.support import prepared

TAB_ROWS = "\n".join(f"{i}\t{i * 2}\t{i * 3}" for i in range(30))


@pytest.fixture
def ws(tmp_path):
    return prepared(tmp_path, validation=False)[1]


def _variables(ws, *names):
    card = ws.get("data_card")
    put(ws, "data_card", {**card, "variables": [{"name": n, "label": None} for n in names]})


def _read(name, content, kind="document"):
    return documents.stored([documents.Member(name, kind, content)], 99999)


def _xlsx(frame):
    out = io.BytesIO()
    frame.to_excel(out, index=False)
    return out.getvalue()


@pytest.mark.parametrize(
    ("name", "content"),
    [
        ("responses.csv", b"id,age\n1,30\n2,40\n"),
        ("responses.xlsx", _xlsx(pd.DataFrame({"id": [1, 2], "age": [30, 40]}))),
        ("raw_answers.txt", TAB_ROWS.encode()),
    ],
    ids=["csv", "xlsx", "tabbed_text"],
)
def test_documentation_that_may_hold_rows_is_a_gap_and_no_text(name, content):
    records, gaps = _read(name, content)
    assert records == [] and "may hold data rows" in gaps[0]


def test_prose_with_a_few_commas_is_still_read():
    text = "Age, in years.\nIncome is yearly, before tax, in USD.\nNotes follow here.\n" * 3
    records, gaps = _read("guide.txt", text.encode())
    assert len(records) == 1 and gaps == []


def _zip(tmp_path, **members):
    path = tmp_path / "data.zip"
    with zipfile.ZipFile(path, "w") as archive:
        for name, content in members.items():
            archive.writestr(name.replace("__", "."), content)
    return path


def test_a_long_codebook_keeps_only_its_names_and_labels(tmp_path):
    rows = "variable,label,answer\n" + "".join(
        f"{v},what {v} holds,secret{i}\n" for i in range(6) for v in ("Age", "Pay")
    )
    path = _zip(tmp_path, book__csv=rows)
    members, _ = documents.members_of_zip(path, "book.csv", 99999, ["Age", "Pay"])
    records, _ = documents.stored(members, 99999)
    assert "what Age holds" in records[0]["text"] and "secret" not in records[0]["text"]


def test_a_codebook_of_one_row_per_variable_stays_whole(tmp_path):
    rows = "variable,label,valid\nAge,age in years,18 to 99\nPay,yearly pay,0 to 1000\n"
    path = _zip(tmp_path, book__csv=rows)
    members, _ = documents.members_of_zip(path, "book.csv", 99999, ["Age", "Pay"])
    records, _ = documents.stored(members, 99999)
    assert "18 to 99" in records[0]["text"]


def test_a_member_that_cannot_be_opened_is_a_gap(tmp_path, monkeypatch):
    path = _zip(tmp_path, README__txt="plain notes")

    def broken(self, *args, **kwargs):
        raise zipfile.BadZipFile("bad CRC")

    monkeypatch.setattr(zipfile.ZipFile, "open", broken, raising=True)
    members, gaps = documents.members_of_zip(path, None, 99999, [])
    assert members == [] and "could not be read" in gaps[0]


def _stating(ws, quote, **rule):
    records, _ = _read("guide.txt", quote.encode())
    put(ws, documents.DOCUMENTS, records)
    return documents.quote_refusal(ws, quote, 5, **rule)


@pytest.mark.parametrize(
    ("quote", "rule"),
    [
        ("Temperature: from -10 to 40", {"low": 10}),
        ("Temperature: from 5 to 10", {"low": -5}),
        ("Age: valid 18 to 99; 999 = refused", {"high": 999}),
        ("Refused answers: refused = 999, Age 18 to 99", {"high": 999}),
        ("Question Q18 asks the age", {"low": 18}),
        ("codes are 1,2,3 in this column", {"high": 123}),
    ],
)
def test_a_number_in_another_role_does_not_state_a_bound(ws, quote, rule):
    assert "does not state" in _stating(ws, quote, **rule)


@pytest.mark.parametrize(
    ("quote", "rule"),
    [
        ("Temperature: from -10 to 40", {"low": -10, "high": 40}),
        ("Age valid range 18-99 here", {"low": 18, "high": 99}),
        ("Scale: 1 = strongly disagree, 5 = strongly agree", {"low": 1, "high": 5}),
        ("Salary from 1,000 to 1,000,000", {"low": 1000, "high": 1000000}),
    ],
)
def test_a_bound_the_passage_states_passes(ws, quote, rule):
    assert _stating(ws, quote, **rule) is None


def test_a_mention_inside_the_name_of_another_column_is_that_columns(ws):
    _variables(ws, "Age", "Age Group")
    quote = "Age Group ranges from 1 to 5"
    records, _ = _read("guide.txt", quote.encode())
    put(ws, documents.DOCUMENTS, records)
    assert documents.rule_note(ws, quote, ["Age"], "so", low=1, high=5) is not None
    assert documents.rule_note(ws, quote, ["Age Group"], "so", low=1, high=5) is None


def test_a_label_gives_evidence_but_not_the_tier(ws):
    card = ws.get("data_card")
    column = card["variables"][0]["name"]
    label = "Age of the respondent"
    variables = [
        {**v, "label": label, "label_source": "file"} if v["name"] == column else v
        for v in card["variables"]
    ]
    put(ws, "data_card", {**card, "variables": variables})
    claim = documents.claim_of(ws, column, label)
    assert claim["source"] == "model" and claim["evidence"]["quote"] == label
