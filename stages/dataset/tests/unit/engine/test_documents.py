"""The documentation of a dataset, and the rule that a codebook mark stands on a real passage."""

import io
import json
import zipfile
from pathlib import Path

import pandas as pd
import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from logos_dataset import documents, engine
from logos_dataset.prelude import _plan, _read_documents
from logos_dataset.tools.reading import reading_tools
from logos_dataset.workspace import put, row_of
from tests.support import as_researcher, call, input_file, one_check, one_row, prepared

TEXT = "Salary: yearly pay in USD, valid from 1,000 to 1,000,000.\nJobSat satisfaction: Low, High."


def _with_text(ws, text=TEXT):
    records, _ = documents.stored([documents.Member("guide.txt", "document", text.encode())], 9999)
    put(ws, documents.DOCUMENTS, records)


@pytest.fixture
def state(tmp_path):
    ctx, ws = prepared(tmp_path)
    _with_text(ws)
    return ctx, ws


def _pdf(*pages: str) -> bytes:
    """A PDF whose pages hold these lines of text."""
    writer = PdfWriter()
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    for text in pages:
        page = writer.add_blank_page(612, 792)
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
        )
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode())
        page[NameObject("/Contents")] = writer._add_object(stream)
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def test_a_pdf_keeps_its_pages_and_the_locator_comes_from_code(tmp_path):
    ctx, ws = prepared(tmp_path)
    member = documents.Member("book.pdf", "document", _pdf("Cover page text", "Age valid 18 to 99"))
    records, gaps = documents.stored([member], 9999)
    put(ws, documents.DOCUMENTS, records)
    assert gaps == []
    assert documents.evidence_of(ws, "Age valid 18 to 99") == {
        "quote": "Age valid 18 to 99",
        "locator": "book.pdf, page 2",
    }


def test_a_file_that_gives_no_text_is_a_gap_and_no_document():
    members = [
        documents.Member("broken.pdf", "document", b"not a pdf"),
        documents.Member("blank.txt", "document", b"  \n "),
    ]
    records, gaps = documents.stored(members, 9999)
    assert records == []
    assert [g.split()[0] for g in gaps] == ["broken.pdf", "blank.txt"]


def test_text_past_the_limit_is_cut_and_said(tmp_path):
    records, gaps = documents.stored([documents.Member("a.txt", "document", b"x" * 50)], 20)
    assert records[0]["chars"] == 20 and "first 20 characters" in gaps[0]


def _zip_with(tmp_path, entries: dict[str, bytes]):
    path = tmp_path / "bundle.zip"
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in entries.items():
            archive.writestr(name, data)
    return path


_ROWS = 40


@pytest.mark.parametrize(
    ("name", "body"),
    [
        (
            "pipes.txt",
            "\n".join(f"{i}|Male|Toronto|{30000 + i}|Yes" for i in range(_ROWS)),
        ),
        (
            "fixed.txt",
            "\n".join(f"{i:<8}{20 + i % 40:<8}{30000 + i:<10}" for i in range(_ROWS)),
        ),
        ("fixed.dat", "\n".join(f"{i:<8}Male    {30000 + i:<10}" for i in range(_ROWS))),
        (
            "quoted.txt",
            "\n".join(
                f'{i},Male,"Toronto, ON",{30000 + i}' if i % 3 == 0 else f"{i},Female,Boston,{i}"
                for i in range(_ROWS)
            ),
        ),
        (
            "lines.jsonl",
            "\n".join(f'{{"id": {i}, "city": "Toronto, ON"}}' for i in range(_ROWS)),
        ),
        ("rows.txt", "\n".join(f'{{"id": {i}, "sex": "Male"}}' for i in range(_ROWS))),
        ("array.json", json.dumps([{"id": i, "sex": "Male"} for i in range(_ROWS)])),
        ("array.txt", json.dumps([{"id": i, "sex": "Male"} for i in range(_ROWS)])),
        (
            "small.md",
            "| 1 | Male | 41 |\n| 2 | Female | 37 |\n| 3 | Male | 29 |\n| 4 | Male | 33 |",
        ),
        ("one_column.txt", "\n".join(["Male", "Female"] * 20)),
        ("wide.xlsm", "not read at all"),
    ],
)
def test_a_table_of_data_rows_never_becomes_a_document(name, body):
    records, gaps = documents.stored([documents.Member(name, "document", body.encode())], 99999)
    assert records == []
    assert len(gaps) == 1 and "may hold data rows" in gaps[0] and name in gaps[0]


def test_rows_inside_a_document_are_left_out_and_said_and_the_text_stays():
    table = "\n".join(f"{i},Male,{30000 + i},Yes" for i in range(30))
    prose = (
        "The survey asked each respondent about their pay in the last year.\n"
        "Education, health, income, region, age, and sex were asked in the first wave.\n"
        "Gender: 1=Male, 2=Female, 9=Refused.\n"
    )
    body = f"{prose}{table}\nA second page starts with this sentence about the sample."
    (record,), gaps = documents.stored([documents.Member("g.txt", "document", body.encode())], 9999)
    assert "30000" not in record["text"] and "Male," not in record["text"].replace("1=Male, ", "")
    assert "first wave" in record["text"]  # positive control: the prose stays
    assert "2=Female" in record["text"]  # a line of value labels is no row
    assert "second page" in record["text"]
    assert any("30 lines" in g and "g.txt" in g for g in gaps)


def test_a_markdown_codebook_stays_when_its_rows_name_columns_of_the_table():
    body = (
        "This codebook lists the variables of the file.\n"
        "| Column | Meaning | Valid |\n"
        "| age | Age in years | 18-99 |\n"
        "| sex | Sex of the respondent | 1, 2 |\n"
        "| pay | Pay in the last year | 0-1000000 |\n"
    )
    member = documents.Member("book.md", "document", body.encode())
    (record,), _ = documents.stored([member], 9999, ["age", "sex", "pay"])
    assert "Age in years" in record["text"]
    # positive control: the same file with no such columns has no column to name
    (other,), _ = documents.stored([member], 9999, ["income"])
    assert "Age in years" not in other["text"]


_ALIGNED_BOOK = (
    "This codebook lists the variables of the file.\n"
    "age      Age of the respondent      years\n"
    "sex      Sex of the respondent      code\n"
    "pay      Yearly pay before tax      dollars\n"
)


@pytest.mark.parametrize(
    ("row", "shown"),
    [
        ("| {name} | Question number {n} about work | numeric |", "about work"),
        ("| {name} | Answer to the item | 1, 2, 3 |", "Answer to the item"),
    ],
)
def test_a_codebook_keyed_by_short_names_stays(row, shown):
    names = [f"Q{n}" for n in range(1, 9)]
    lines = [row.format(name=name, n=n) for n, name in enumerate(names, 1)]
    member = documents.Member("book.md", "document", "\n".join(lines).encode())
    (record,), gaps = documents.stored([member], 9999, names)
    assert shown in record["text"] and gaps == []
    # positive control: the same file with no such columns reads as a table of rows
    assert documents.stored([member], 9999, ["income"])[0] == []


def test_a_codebook_aligned_with_spaces_stays_when_its_rows_name_columns():
    member = documents.Member("book.txt", "document", _ALIGNED_BOOK.encode())
    (record,), _ = documents.stored([member], 9999, ["age", "sex", "pay"])
    assert "Age of the respondent" in record["text"]
    # positive control: the same file with no such columns has no column to name
    (other,), _ = documents.stored([member], 9999, ["income"])
    assert "Age of the respondent" not in other["text"]


@pytest.mark.parametrize(
    ("line", "columns"),
    [
        ("0, 2020, 10, x0", ["2020", "2021"]),
        ("2021, 7, 12, y1", ["2020", "2021"]),
        ("age, 30, 41, 52", ["age"]),
        ("age      30      41", ["age"]),
        ("Student      New York City      34      52000", ["student"]),
        ("Student      Boston      34", ["student"]),
        ("2020 | New York | Senior engineer | Boston", ["2020"]),
        ("male | employed | Boston", ["male"]),
        ("male | New York | employed", ["male"]),
        ("q1 | years | numeric", ["q1"]),
    ],
)
def test_a_row_of_data_that_holds_a_column_name_does_not_stay(line, columns):
    prose = "The survey asked each respondent about their pay in the last year.\n"
    member = documents.Member("g.txt", "document", (prose + line).encode())
    (record,), gaps = documents.stored([member], 9999, columns)
    assert line not in record["text"] and "survey asked" in record["text"]
    assert any("1 lines" in g for g in gaps)


def test_a_page_break_survives_the_removal_of_rows():
    body = f"First page says something long enough.{documents.PAGE_BREAK}1,2,3,4\n2,3,4,5"
    (record,), _ = documents.stored([documents.Member("g.txt", "document", body.encode())], 9999)
    assert record["text"].count(documents.PAGE_BREAK) == 1


def test_a_long_format_xlsx_codebook_is_read_by_its_names_and_labels(tmp_path):
    frame = pd.DataFrame(
        {
            "variable": ["age", "sex", "sex", "pay"],
            "label": ["Age in years", "Sex", "Sex", "Pay"],
            "value": ["", "1", "2", ""],
        }
    )
    buffer = io.BytesIO()
    frame.to_excel(buffer, index=False)
    path = _zip_with(tmp_path, {"data.csv": b"age\n1\n", "cb.xlsx": buffer.getvalue()})
    found, gaps = documents.members_of_zip(path, "cb.xlsx", 10_000_000, ["age", "sex", "pay"])
    assert gaps == []
    records, unread = documents.stored(found, 99999)
    assert unread == [] and "Age in years" in records[0]["text"]
    assert records[0]["kind"] == "codebook"


def test_a_one_row_per_variable_xlsx_codebook_is_read_as_a_workbook(tmp_path):
    frame = pd.DataFrame({"variable": ["age", "pay"], "label": ["Age in years", "Pay"]})
    buffer = io.BytesIO()
    frame.to_excel(buffer, index=False)
    path = _zip_with(tmp_path, {"data.csv": b"age\n1\n", "cb.xlsx": buffer.getvalue()})
    found, _ = documents.members_of_zip(path, "cb.xlsx", 10_000_000, ["age", "pay"])
    records, unread = documents.stored(found, 99999)
    assert unread == [] and "Pay" in records[0]["text"]  # positive control of the path as it was


def test_a_zip_gives_its_texts_and_its_codebook_but_no_other_table(tmp_path):
    path = _zip_with(
        tmp_path,
        {
            "data.csv": b"age\n1\n",
            "book.csv": b"variable,label\nage,Age in years\n",
            "other.csv": b"age,secret\n41,row of data\n",
            "notes.md": b"# Notes on the sample",
            "__MACOSX/._notes.md": b"junk",
        },
    )
    found, gaps = documents.members_of_zip(path, "book.csv", 1000, [])
    assert gaps == []
    assert {(m.filename, m.kind) for m in found} == {
        ("book.csv", "codebook"),
        ("notes.md", "document"),
    }


def test_a_zip_member_above_the_limit_is_a_gap(tmp_path):
    path = _zip_with(tmp_path, {"data.csv": b"a\n1\n", "notes.txt": b"x" * 50})
    found, gaps = documents.members_of_zip(path, None, 10, [])
    assert found == [] and "too large" in gaps[0]


def test_a_documentation_source_is_read_as_a_document_and_not_as_a_table(tmp_path):
    ctx, ws = prepared(tmp_path)
    ctx.params["extra_sources"] = [
        {"artifact_id": "in-doc", "role": "documentation", "filename": "guide.txt"}
    ]
    ctx.inputs = [*ctx.inputs, input_file(tmp_path, "in-doc", "guide.txt", TEXT.encode())]
    planned = _plan(ctx)
    assert [p.id for p, _ in planned] == ["primary"]
    assert all(p.filename != "guide.txt" for p, _ in planned)


def _read_with_documentation(tmp_path, monkeypatch, **files: bytes):
    """Run the prelude's reading of documents on documentation sources of these sizes; returns the
    workspace and the names of the files whose bytes were read."""
    ctx, ws = prepared(tmp_path, settings={"document_max_bytes": 100})
    ctx.params["extra_sources"] = [
        {"artifact_id": f"in-{name}", "role": "documentation", "filename": name} for name in files
    ]
    ctx.inputs = [
        *ctx.inputs,
        *(input_file(tmp_path, f"in-{name}", name, data) for name, data in files.items()),
    ]
    read: list[str] = []
    original = Path.read_bytes

    def spy(self):
        read.append(self.name)
        return original(self)

    monkeypatch.setattr(Path, "read_bytes", spy)
    _read_documents(ctx, ws, _plan(ctx))
    return ws, read


def test_a_documentation_source_above_the_limit_is_a_gap_and_is_not_read(tmp_path, monkeypatch):
    ws, read = _read_with_documentation(tmp_path, monkeypatch, **{"big.txt": b"x " * 300})
    assert "big.txt" not in read
    assert documents.documents_of(ws) == []
    gaps = ws.get("data_card")["gaps"]
    assert any("big.txt was not read as documentation: it is too large" in g for g in gaps)


def test_a_documentation_source_within_the_limit_is_read(tmp_path, monkeypatch):
    """Positive control of the test above: only the size differs."""
    ws, read = _read_with_documentation(
        tmp_path, monkeypatch, **{"small.txt": b"Pay: valid up to 50", "big.txt": b"x " * 300}
    )
    assert "small.txt" in read and "big.txt" not in read
    assert [d["filename"] for d in documents.documents_of(ws)] == ["small.txt"]


def test_a_quote_not_in_the_documentation_is_refused_and_a_copied_one_is_kept(state):
    ctx, ws = state
    invented = "Salary is valid from 1,000 to 1,000,000 in every wave."
    refused = one_row(
        ctx, ws, column="Pay", min=1000, max=1_000_000, rule_source="codebook", quote=invented
    )
    assert "not in the documentation" in refused["error"]
    assert "rule_evidence" not in row_of(ws, "Pay")

    # Spacing and case differ, as when a PDF breaks a line: the passage is still found.
    copied = "yearly pay in usd,   valid from 1,000\nto 1,000,000"
    assert one_row(
        ctx, ws, column="Pay", min=1000, max=1_000_000, rule_source="codebook", quote=copied
    )["ok"]
    assert row_of(ws, "Pay")["source_mark"] == "codebook"
    assert row_of(ws, "Pay")["rule_evidence"] == {"quote": copied, "locator": "guide.txt"}


@pytest.mark.parametrize(
    ("rule", "quote", "fragment"),
    [
        ({"min": 2000}, "yearly pay in USD, valid from 1,000", "does not state 2000"),
        ({"min": 1000}, None, "needs quote"),
        ({"min": 1000}, "1,000", "too short"),
    ],
)
def test_a_quote_must_state_the_rule_it_backs(state, rule, quote, fragment):
    ctx, ws = state
    result = one_row(ctx, ws, column="Pay", rule_source="codebook", quote=quote, **rule)
    assert fragment in result["error"]


def test_a_codebook_quote_cannot_launder_a_bound_the_model_set_before(state):
    ctx, ws = state
    assert one_row(ctx, ws, column="Pay", min=7, rule_source="model")["ok"]
    result = one_row(
        ctx,
        ws,
        column="Pay",
        max=1_000_000,
        rule_source="codebook",
        quote="valid from 1,000 to 1,000,000",
    )
    assert "does not state 7" in result["error"]
    assert row_of(ws, "Pay")["source_mark"] == "model"


def test_a_later_rule_without_a_codebook_drops_the_evidence(state):
    ctx, ws = state
    one_row(
        ctx,
        ws,
        column="Pay",
        min=1000,
        rule_source="codebook",
        quote="yearly pay in USD, valid from 1,000",
    )
    assert "rule_evidence" in row_of(ws, "Pay")
    with as_researcher():  # a codebook rule that fails is the researcher's to change
        assert one_row(ctx, ws, column="Pay", min=1000, rule_source="model")["ok"]
    assert "rule_evidence" not in row_of(ws, "Pay")


def test_a_check_marked_codebook_keeps_its_quote_and_the_table_op_does_not_see_it(state):
    ctx, ws = state
    # a rule of levels has to name values the file holds, as the file spells them
    quote = "JobSat satisfaction runs from 1 (low) to 10 (high)."
    _with_text(ws, f"{TEXT}\n{quote}")
    assert one_check(
        ctx,
        ws,
        kind="levels",
        columns=["JobSat"],
        params={"allowed": ["1", "10"]},
        source_mark="codebook",
        id="sat",
        quote=quote,
    )["ok"]
    stored = next(c for c in ws.get("data_checks")["checks"] if c["id"] == "sat")
    assert stored["evidence"] == {"quote": quote, "locator": "guide.txt"}


def test_levels_of_a_check_must_stand_in_its_quote(state):
    ctx, ws = state
    result = one_check(
        ctx,
        ws,
        kind="levels",
        columns=["JobSat"],
        params={"allowed": ["Low", "Medium"]},
        source_mark="codebook",
        id="sat",
        quote="JobSat satisfaction: Low, High.",
    )
    assert "levels Medium" in str(result)


def test_without_documentation_the_mark_codebook_is_refused(tmp_path):
    ctx, ws = prepared(tmp_path)
    result = one_row(ctx, ws, column="Pay", min=1, rule_source="codebook", quote=TEXT)
    assert "no codebook" in result["error"]


def test_source_statements_marked_codebook_carry_their_passage(state):
    ctx, ws = state
    args = {
        "measurement": "self_report",
        "design": "cross_section",
        "sampling": "census",
        "source": "codebook",
    }
    assert "needs quote" in call(ctx, ws, "set_source_attributes", **args)["error"]
    quoted = "yearly pay in USD"
    assert call(ctx, ws, "set_source_attributes", quote=quoted, **args)["ok"]
    assert ws.get("source_attributes")["evidence"]["locator"] == "guide.txt"


def test_read_document_reads_and_finds_and_changes_nothing(state):
    ctx, ws = state
    assert reading_tools()[0].tool.mutates is False
    shown = call(ctx, ws, "read_document")
    assert shown["text"].startswith("Salary") and shown["documents"][0]["id"] == "doc1"
    found = call(ctx, ws, "read_document", query="jobsat SATISFACTION")
    assert found["matches"] == 1 and "Low, High" in found["passages"][0]
    assert "no document" in str(call(ctx, ws, "read_document", document="doc9"))


def test_the_text_is_hidden_from_read_object(monkeypatch):
    monkeypatch.setattr(engine, "to_engine_spec", lambda harness: harness)
    assert documents.DOCUMENTS in engine.build_spec().hidden
