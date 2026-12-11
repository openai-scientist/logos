"""Document preview extraction does not guess a category from the extension."""

from pathlib import Path

from management.projects.classification import extract


def test_extracts_born_digital_pdf_preview():
    fixture = Path(__file__).resolve().parents[4] / "papers" / "fixtures" / "tiny.pdf"
    assert extract("pdf", fixture.read_bytes()).strip()


def test_plain_text_preview_is_bounded():
    assert len(extract("text", b"a" * 100000)) == 12000
