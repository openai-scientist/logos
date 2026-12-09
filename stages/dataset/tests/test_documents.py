"""Source documents in the core: the text of TXT, Markdown, HTML and PDF files (a scan is refused),
reading by position and searching by phrase with the lines that are rows of the data withheld, and
the entries taken from a document, each with a quote code finds in it."""

import io

import pytest
from pypdf import PdfWriter

from logos_data.objects import NumberWarning
from logos_data.params import Params
from logos_data.record import MemoryRecord
from logos_dataset.cleaning import Cleaning, CleaningError
from logos_dataset.dictionary import (
    ROW_WITHHELD,
    add_document,
    add_extract,
    explains,
    extract_text,
    meanings,
    read_passage,
    search_document,
)
from tests.bank_like import checked_bank

TEXT = (
    "Attribute information.\n"
    "job: type of job (categorical: 'admin.','blue-collar','technician','services','unknown')\n"
    "marital: 'married','single','divorced'\n"
    "pdays: days since the last contact (numeric; 999 means client was not previously contacted)\n"
    "duration: last contact duration, in seconds. The duration is not known before a call.\n"
)


def pdf(words: str) -> bytes:
    """A one page PDF that holds ``words`` as text."""
    stream = f"BT /F1 12 Tf 20 100 Td ({words}) Tj ET".encode()
    bodies = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 200] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out, offsets = b"%PDF-1.4\n", []
    for number, body in enumerate(bodies, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (number, body)
    table = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(bodies) + 1)
    out += b"".join(b"%010d 00000 n \n" % at for at in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(bodies) + 1,
        table,
    )
    return out


def scanned_pdf() -> bytes:
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


@pytest.fixture(scope="module")
def bank(tmp_path_factory):
    return checked_bank(tmp_path_factory.mktemp("bank"))


def _work(bank):
    record, version = bank
    copy = type(record)()
    copy.lines = list(record.lines)
    copy.raws = dict(record.raws)
    copy.tier1 = dict(record.tier1)
    return copy, Cleaning(copy, version)


def test_the_text_of_each_kind_of_file():
    assert "999 = never" in extract_text("a.txt", b"pdays: 999 = never")
    assert "été" in extract_text("a.md", "# L'été".encode("utf-8-sig"))
    html = (
        b"<html><head><style>p{}</style><script>var x = 'hidden'</script></head>"
        b"<body><h1>Bank</h1><p>pdays: <b>999</b> means never</p></body></html>"
    )
    assert extract_text("a.HTML", html) == "Bank\npdays: 999 means never"
    assert "pdays 999 means never" in extract_text("a.pdf", pdf("pdays 999 means never"))


@pytest.mark.parametrize(
    ("name", "data", "why"),
    [
        ("scan.pdf", scanned_pdf(), "scanned PDF"),
        ("broken.pdf", b"not a pdf", "could not be read"),
        ("empty.txt", b"  \n", "no text"),
        ("table.xlsx", b"x", "a document is one of"),
    ],
)
def test_a_file_without_text_is_refused_with_why(name, data, why):
    with pytest.raises(CleaningError, match=why):
        extract_text(name, data)


def test_a_line_that_is_a_row_of_the_data_is_withheld_and_a_codebook_is_not(bank):
    record, cleaning = _work(bank)
    row = ";".join(f'"{v}"' for v in cleaning.frame.iloc[3])
    doc = add_document(record, "readme.txt", f"{TEXT}An example record:\n{row}\nEnd.\n", "upload")
    text, _, end, withheld = read_passage(doc, 0, 0, cleaning.frame, Params())
    assert withheld == 1 and ROW_WITHHELD in text and row not in text
    assert end == len(doc.text) and TEXT in text and text.endswith("End.\n")
    # a few characters of the line are judged as the whole line
    at = doc.text.index(row)
    piece, *_, held = read_passage(doc, at + 3, 12, cleaning.frame, Params())
    assert held == 1 and piece == ROW_WITHHELD
    passages, matches, held = search_document(doc, "example RECORD", cleaning.frame, Params())
    assert matches == 1 and held == 1 and row not in passages[0][1]
    # without data there is no row to hold back
    assert row in read_passage(doc, 0, 0, None, Params())[0]


def test_a_read_is_cut_at_the_workspace_limit():
    doc = add_document(MemoryRecord(), "long.txt", "word " * 100, "upload")
    text, start, end, _ = read_passage(doc, 10, 0, None, Params(document_read_chars=20))
    assert (start, end, len(text)) == (10, 30, 20)


def test_an_entry_needs_a_quote_of_the_document_and_a_meaning_is_then_sourced(bank):
    record, cleaning = _work(bank)
    doc = add_document(record, "names.txt", TEXT, "upload")
    asked = {"document_sha256": doc.sha256, "by": "agent:assistant"}
    with pytest.raises(CleaningError, match="not in the document"):
        add_extract(
            record, cleaning, kind="column_meaning", content="The job", columns=["job"],
            role="measure", quote="job: the occupation of the client", **asked,
        )  # fmt: skip
    assert meanings(cleaning) == []
    made, meant = add_extract(
        record, cleaning, kind="column_meaning", content="Type of job", columns=["job"],
        role="measure", quote="job:  Type of job", **asked,
    )  # fmt: skip
    assert [m.sourced for m in meant] == [True] and meanings(cleaning) == meant
    assert made.start == TEXT.index("job: type of job")
    with pytest.raises(CleaningError, match="does not hold the code"):
        add_extract(
            record, cleaning, kind="code", content="Never contacted", columns=["pdays"],
            code="999", quote="days since the last contact", **asked,
        )  # fmt: skip
    sampled, _ = add_extract(
        record, cleaning, kind="sampling", content="A random 10 percent", **asked,
        quote="Attribute information.",
    )  # fmt: skip
    assert [(w.about, w.numbers) for w in record.items(NumberWarning)] == [(sampled.id, ["10"])]
    code, _ = add_extract(
        record, cleaning, kind="code", content="999: not contacted before", columns=["pdays"],
        code="999", quote="999 means client was not previously contacted", **asked,
    )  # fmt: skip
    coded = [f for f in cleaning.findings() if explains(code, f)]
    assert coded and all(f.columns == ["pdays"] for f in coded)
