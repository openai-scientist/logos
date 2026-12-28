"""One note per paper read writes every record of it, under the same checks as before."""

from logos_data.record import MemoryRecord
from logos_question import studies
from logos_question.literature import screening
from logos_question.literature.note import PaperAppraisal, PaperFinding, PaperNote
from logos_question.literature.note import note_paper as write
from logos_question.objects import (
    EvidenceFinding,
    FoundPaper,
    FullText,
)

BY = "agent:a"


def note_paper(record, *, by=BY, **fields):
    return write(record, PaperNote(**fields), by=by)


def _record():
    record = MemoryRecord()
    studies.write_protocol(record, include=["students"], exclude=["no grades"], by="person:t",
                          staged=True, kind="scoping")  # fmt: skip
    studies.log_search(record, queries=["students"], found=3, errors=[], by="person:t", records=[
        FoundPaper(id=i, title=i, abstract="Working students had lower grades.")
        for i in ("p1", "p2", "p3")
    ])  # fmt: skip
    record.append(
        FullText(
            paper="p1",
            url="https://example.org/p1",
            by=BY,
            text="Results\nStudents working 20 hours had 0.3 lower GPA.",
        )
    )
    # fmt: skip
    return record


def _rounds(record, paper):
    current = screening.decisions(record)
    return {r: current[(paper, r)].outcome for r in screening.ROUNDS if (paper, r) in current}


def test_a_paper_read_in_full_and_kept_is_screened_carded_extracted_and_appraised_at_once():
    record = _record()
    found = PaperFinding(
        quote="Students working 20 hours had 0.3 lower GPA.",
        claim="Work hours lower grades",
        direction="supports",
        effect="-0.3",
    )
    made = note_paper(record, paper_id="p1", read="full_text", keep=True, criterion="include_1",
                      reason="students and grades", by=BY, findings=[found], stance="supports",
                      appraisal=PaperAppraisal(design="cohort", risk_of_bias="some concerns",
                                               applies="partly", reason="one campus"))  # fmt: skip
    assert _rounds(record, "p1") == {"title": "pass", "abstract": "pass", "full_text": "pass"}
    (finding,) = record.items(EvidenceFinding)
    assert finding.evidence_depth == "full_text" and made["card"] == finding.card
    assert studies.appraisals(record)[finding.card].design == "cohort"


def test_the_part_of_a_note_that_does_not_hold_is_left_out_and_the_rest_is_kept():
    record = _record()
    wrong = PaperFinding(quote="a passage not in the paper", claim="x", direction="null")
    right = PaperFinding(
        quote="Working students had lower grades.", claim="Work lowers grades", direction="supports"
    )
    made = note_paper(record, paper_id="p3", keep=True, reason="r", findings=[wrong, right])
    (finding,) = record.items(EvidenceFinding)
    assert made["findings"] == [finding.id] and made["read"] == "abstract"
    (left,) = made["not_saved"]
    assert left["what"] == "finding 'x'" and "word for word" in left["why"]


def test_a_text_fetched_ahead_and_not_opened_is_no_ground_for_a_full_text_decision():
    record = MemoryRecord()
    record.append(FullText(paper="p", url="u", text="Results", by="agent:a", ahead=True))
    assert "p" in studies.fetched_texts(record) and "p" not in studies.full_texts(record)
    record.append(FullText(paper="p", url="u", text="Results", by="agent:a"))
    assert studies.full_texts(record)["p"].text == "Results"
