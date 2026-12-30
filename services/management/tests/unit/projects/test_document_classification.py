"""Document preview extraction does not guess a category from the extension."""

from pathlib import Path

from management.projects.classification import extract


def test_extracts_born_digital_pdf_preview():
    fixture = Path(__file__).resolve().parents[4] / "papers" / "fixtures" / "tiny.pdf"
    assert extract("pdf", fixture.read_bytes()).strip()
