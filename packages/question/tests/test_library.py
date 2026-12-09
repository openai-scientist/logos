"""The project's library: the DOI a PDF prints, a quote checked against the file's own text,
and the review's flow counting what came from the library."""

import pytest

from logos_data.record import MemoryRecord
from logos_dataset.dictionary import extract_text
from logos_question import library, review

BY = "person:dat"


def test_the_doi_a_paper_prints_is_found_without_its_closing_mark():
    assert library.doi_in("see https://doi.org/10.1234/ABC.5).") == "10.1234/abc.5"
    assert library.doi_in("no identifier here") is None


def test_a_library_card_checks_its_quote_against_the_file_text():
    text = "Working students had lower grades. doi:10.1234/x"
    kept = library.card_from_file(file_id="f1", text=text, title="t", quote="had lower grades",
                                  included=True, reason="r", by=BY)  # fmt: skip
    assert kept.quote_checked and kept.doi == "10.1234/x" and kept.file == "f1"
    made_up = library.card_from_file(file_id="f1", text=text, title="t", quote="higher grades",
                                     included=True, reason="r", by=BY)  # fmt: skip
    assert not made_up.quote_checked
    with pytest.raises(ValueError, match="no text"):
        library.card_from_file(file_id="f1", text="  ", title="t", quote="q", included=True,
                               reason="r", by=BY)  # fmt: skip


def test_the_flow_counts_the_studies_from_the_library():
    record = MemoryRecord()
    review.write_protocol(record, include=["any"], by=BY)
    review.screen(record, library.card_from_file(file_id="f1", text="a b", title="t", quote="a",
                                                 included=True, reason="r", by=BY,
                                                 criterion="any"))  # fmt: skip
    assert review.prisma(record)["from_library"] == 1


def test_an_unreadable_pdf_is_refused_by_the_extraction_the_data_stage_uses():
    with pytest.raises(ValueError, match="could not be read"):
        extract_text("paper.pdf", b"not a pdf")
