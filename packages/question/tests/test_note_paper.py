"""One note per paper read writes every record of it, under the same checks as before."""

from logos_data.record import MemoryRecord
from logos_question import handoff, studies, synthesis
from logos_question.literature import screening
from logos_question.literature.note import PaperAppraisal, PaperFinding, PaperNote
from logos_question.literature.note import note_paper as write
from logos_question.objects import (
    EvidenceFinding,
    FoundPaper,
    FullText,
    Gap,
    PublishedSize,
    Survey,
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


def test_the_review_owes_an_answer_until_a_result_gives_it_or_it_was_looked_for_in_vain():
    """142 studies: one search was made and nothing more was asked of the review."""
    record = _record()
    assert studies.owed(record) == ["closest", "size", "explains"]
    found = PaperFinding(quote="Students working 20 hours had 0.3 lower GPA.",
                         claim="Work hours lower grades", direction="supports",
                         effect="0.3 lower", answers=["closest", "size"])  # fmt: skip
    note_paper(record, paper_id="p1", read="full_text", keep=True, reason="nearest",
               findings=[found])  # fmt: skip
    assert studies.owed(record) == ["explains"]
    assert any("not looked for to the end" in x for x in handoff._literature_limits(record))
    studies.not_found(record, need="explains", searched="work hours mechanism, OpenAlex", by=BY)
    assert studies.owed(record) == [] and studies.scoped(record) is None
    assert studies.looked_for(record) == {"explains": "work hours mechanism, OpenAlex"}
    said = "\n".join(handoff._literature_limits(record))
    assert "work hours mechanism, OpenAlex" in said and "to the end" not in said
    # the nearest one found may still not be the same comparison: both are said
    studies.not_found(record, need="closest", searched="nobody compared these two", by=BY)
    assert "nobody compared these two" in "\n".join(handoff._literature_limits(record))
    (row,) = synthesis.matrix(record)["findings"]
    assert row["answers"] == ["closest", "size"]


def test_a_size_stays_told_when_the_same_paper_gives_another_result():
    """A live study: 1.85% for a system kitchen was hidden by the paper's next result."""
    record = _record()
    quote = "Students working 20 hours had 0.3 lower GPA."
    size = PaperFinding(quote=quote, claim="Work lowers grades", direction="supports",
                        effect="0.3 lower", answers=["size"])  # fmt: skip
    cause = PaperFinding(quote=quote, claim="They are tired", direction="supports",
                         answers=["explains"])  # fmt: skip
    note_paper(record, paper_id="p1", read="full_text", keep=True, reason="nearest",
               findings=[size, cause])  # fmt: skip
    told = studies.known_before(record)
    assert len(told) == 2 and "Work lowers grades Size: 0.3 lower." in told[0]


def test_who_chooses_the_question_is_told_the_closest_study_and_what_this_one_adds():
    """The person of five live studies of six was told of no earlier study; the review had them."""
    record = _record()
    assert studies.closest(record) == []
    # a live card said nobody had looked, a minute after a search and five papers opened
    assert "found: 3, opened: 1" in studies.closest_said(record)
    assert "Nobody has looked" in studies.closest_said(MemoryRecord())
    found = PaperFinding(quote="Students working 20 hours had 0.3 lower GPA.",
                         claim="Work lowers grades", direction="supports",
                         effect="0.3 lower", answers=["closest"])  # fmt: skip
    note_paper(record, paper_id="p1", read="full_text", keep=True, reason="nearest",
               findings=[found])  # fmt: skip
    (told,) = studies.closest(record)
    assert told["found"] == "Work lowers grades (0.3 lower)" and "this_study_adds" not in told
    (finding,) = record.items(EvidenceFinding)
    why = {"known": "k", "established_by": [finding.id], "open_problem": "o",
           "supporting_evidence": [finding.id],
           "contribution": "Hours were drawn here."}  # fmt: skip
    record.append(Gap(kind="method", text="t", proposed_by=BY, based_on=[finding.card],
                      justification=why))  # fmt: skip
    assert studies.closest(record)[0]["this_study_adds"] == "Hours were drawn here."
    # a live card told what a trial offered and left out that it found nothing for the grades
    nothing = PaperFinding(quote="Working students had lower grades.", claim="No gain in grades",
                           direction="null", answers=["explains"])  # fmt: skip
    note_paper(record, paper_id="p3", keep=True, reason="r", findings=[nothing])
    assert [s["found"] for s in studies.closest_said(record)] == [
        "Work lowers grades (0.3 lower)", "No gain in grades"]  # fmt: skip
    # a live card gave a range and left out the one study of it that pointed the other way
    other = next(f for f in record.items(EvidenceFinding) if f.claim == "No gain in grades")
    record.append(Survey(
        asked="q", question="q", by=BY, settled="s", unit="points", trust="weak",
        sizes=[PublishedSize(finding=other.id, study="p3", low=0, high=0, low_from="0",
                             high_from="0", how="h")]))  # fmt: skip
    assert studies.closest_said(record)[0]["found"] == "No gain in grades"
