"""One note per paper read writes every record of it, under the same checks as before."""

import pytest

from logos_data.record import MemoryRecord
from logos_question import review
from logos_question.literature import screening
from logos_question.literature.note import PaperAppraisal, PaperFinding, note_paper
from logos_question.objects import EvidenceFinding, ExtractionLimit, FoundPaper, FullText

BY = "agent:a"


def _record():
    record = MemoryRecord()
    review.write_protocol(record, include=["students"], exclude=["no grades"], by="person:t",
                          staged=True, kind="scoping")  # fmt: skip
    review.log_search(record, queries=["students"], found=3, errors=[], by="person:t", records=[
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
    current = screening.decisions(record, review.protocol(record).id)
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
    assert review.appraisals(record)[finding.card].design == "cohort"


def test_a_paper_set_aside_after_its_abstract_leaves_the_title_round_pending():
    record = _record()
    note_paper(record, paper_id="p2", read="abstract", keep=False, criterion="exclude_1",
               reason="no grades", by=BY)  # fmt: skip
    assert _rounds(record, "p2") == {"title": "pending", "abstract": "exclude"}


def test_a_note_that_does_not_hold_writes_nothing_and_says_why():
    record = _record()
    before = len(list(record.items()))
    wrong = PaperFinding(quote="a passage not in the paper", claim="x", direction="null")
    for kw, why in ((dict(keep=True, criterion="nope"), "line of the protocol"),):
        with pytest.raises(ValueError, match=why):
            note_paper(record, paper_id="p3", read="abstract", reason="r", by=BY, **kw)
    assert len(list(record.items())) == before
    with pytest.raises(ValueError, match="word for word"):
        note_paper(record, paper_id="p3", read="abstract", keep=True, criterion="include_1",
                   reason="r", by=BY, findings=[wrong])  # fmt: skip


def test_a_paper_with_nothing_usable_for_the_question_says_why():
    record = _record()
    note_paper(record, paper_id="p3", read="abstract", keep=True, criterion="include_1",
               reason="r", by=BY, no_finding="it reports no grade")  # fmt: skip
    (limit,) = record.items(ExtractionLimit)
    assert limit.reason == "it reports no grade"


def test_a_text_fetched_ahead_and_not_opened_is_no_ground_for_a_full_text_decision():
    record = MemoryRecord()
    record.append(FullText(paper="p", url="u", text="Results", by="agent:a", ahead=True))
    assert "p" in review.fetched_texts(record) and "p" not in review.full_texts(record)
    record.append(FullText(paper="p", url="u", text="Results", by="agent:a"))
    assert review.full_texts(record)["p"].text == "Results"
