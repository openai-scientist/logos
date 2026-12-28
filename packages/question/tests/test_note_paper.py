"""One note per paper read writes every record of it, under the same checks as before."""

import pytest

from logos_data.record import MemoryRecord
from logos_question import studies
from logos_question.literature import screening, work
from logos_question.literature.note import PaperAppraisal, PaperFinding, PaperNote
from logos_question.literature.note import note_paper as write
from logos_question.objects import (
    EvidenceFinding,
    ExtractionLimit,
    FoundPaper,
    FullText,
    Protocol,
    ScreeningDecision,
    UnreadText,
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


def test_a_paper_set_aside_after_its_abstract_leaves_the_title_round_pending():
    record = _record()
    note_paper(record, paper_id="p2", read="abstract", keep=False, criterion="exclude_1",
               reason="no grades", by=BY)  # fmt: skip
    assert _rounds(record, "p2") == {"title": "pending", "abstract": "exclude"}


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


def test_a_criterion_that_is_no_line_yet_is_added_to_the_criteria_and_an_unknown_id_is_not():
    record = _record()
    note_paper(record, paper_id="p2", keep=True, reason="students")
    made = note_paper(record, paper_id="p3", keep=False, reason="r", criterion="not in English")
    assert made["criterion"] == "exclude_2"
    assert studies.protocol(record).exclude == ["no grades", "not in English"]
    assert _rounds(record, "p2")["abstract"] == "pass", "a line added sets no decision aside"
    with pytest.raises(ValueError, match="exclude_2"):
        note_paper(record, paper_id="p3", keep=False, reason="r", criterion="exclude_9")


def test_a_reason_given_with_no_line_stays_on_its_paper_and_changes_no_criteria():
    record = _record()
    made = note_paper(record, paper_id="p2", keep=False, reason="an opinion piece with no data")
    assert made["criterion"] == "" and record.count(Protocol) == 1
    assert work.progress(record)["coverage"]["relevance"]["excluded_by_protocol"] == 1
    assert studies.prisma(record)["excluded_by_reason"] == {"an opinion piece with no data": 1}


def test_a_paper_is_decided_before_any_criteria_and_one_set_aside_early_can_come_back():
    record = MemoryRecord()
    studies.log_search(record, queries=["q"], found=1, errors=[], by=BY,
                      records=[FoundPaper(id="p", title="p", abstract="Grades fell.")])  # fmt: skip
    note_paper(record, paper_id="p", keep=False, read="title", reason="not about students")
    assert studies.statuses(record)["p"] == "excluded"
    note_paper(record, paper_id="p", keep=True, reason="its abstract is about students")
    assert _rounds(record, "p") == {"title": "pass", "abstract": "pass"}


def test_a_kept_paper_whose_full_text_cannot_be_read_carries_the_reason():
    record = _record()
    record.append(UnreadText(paper="p2", why="a.org: HTTP 403", by=BY))
    note_paper(record, paper_id="p2", keep=True, reason="r")
    (row,) = [d for d in record.items(ScreeningDecision) if d.round == "full_text"]
    assert (row.outcome, row.reason) == ("unavailable", "a.org: HTTP 403")


def test_a_paper_with_nothing_usable_for_the_question_says_why():
    record = _record()
    note_paper(record, paper_id="p3", read="abstract", keep=True, criterion="include_1",
               reason="r", by=BY, no_finding="it reports no grade")  # fmt: skip
    (limit,) = record.items(ExtractionLimit)
    assert limit.reason == "it reports no grade"


def test_a_text_fetched_ahead_and_not_opened_is_no_ground_for_a_full_text_decision():
    record = MemoryRecord()
    record.append(FullText(paper="p", url="u", text="Results", by="agent:a", ahead=True))
    assert "p" in studies.fetched_texts(record) and "p" not in studies.full_texts(record)
    record.append(FullText(paper="p", url="u", text="Results", by="agent:a"))
    assert studies.full_texts(record)["p"].text == "Results"
