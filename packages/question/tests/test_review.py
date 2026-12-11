"""The review: criteria before screening, a search log and a PRISMA flow code counts, and an
appraisal of every kept study a person confirms."""

import pytest

from logos_data.record import MemoryRecord
from logos_question import review
from logos_question.objects import FoundPaper, SourceCard

AGENT, PERSON = "agent:question", "person:dat"


def _card(included=True, criterion="students in higher education", **extra):
    return SourceCard(
        title=extra.pop("title", "Work and grades"), quote="q", quote_checked=True,
        included=included, reason="screened", criterion=criterion, proposed_by=AGENT, **extra,
    )  # fmt: skip


def test_no_study_is_screened_before_the_criteria_and_each_names_its_line():
    record = MemoryRecord()
    with pytest.raises(ValueError, match="before screening"):
        review.screen(record, _card())
    review.write_protocol(
        record, include=["students in higher education"], exclude=["no outcome on grades"],
        queries=["student work grades"], by=PERSON,
    )  # fmt: skip
    with pytest.raises(ValueError, match="protocol line"):
        review.screen(record, _card(criterion="looks relevant"))
    review.screen(record, _card())
    with pytest.raises(ValueError, match="needs a reason"):
        review.write_protocol(record, include=["any student"], by=PERSON)
    changed = review.write_protocol(record, include=["any student"], by=PERSON, reason="too few")
    assert changed.version == 2 and review.protocol(record) == changed


def test_the_prisma_flow_is_counted_from_the_record():
    record = MemoryRecord()
    review.write_protocol(record, include=["students"], exclude=["no grades"], by=PERSON)
    review.log_search(
        record, queries=["a"], found=7, records=_found("p1", "p2", "p3"), errors=[], by=AGENT
    )
    review.log_search(record, queries=["b"], found=4, records=_found("p3", "p4"),
                      errors=["crossref"], by=AGENT)  # fmt: skip
    review.screen(record, _card(criterion="students", paper="p1"))
    review.screen(record, _card(False, "no grades", title="Other", paper="p2"))
    flow = review.prisma(record)
    assert flow["identified"] == 11 and flow["duplicates"] == 7
    assert flow["screened"] == 2 and flow["not_screened"] == 2
    assert flow["included"] == 1 and flow["citable"] == 1
    assert flow["excluded_by_reason"] == {"no grades": 1} and flow["excluded_by"] == {"agent": 1}
    assert flow["failed_sources"] == ["crossref"]


def _found(*ids):
    return [FoundPaper(id=i, title=f"Study {i}", abstract="Working students") for i in ids]


def test_every_paper_found_keeps_a_status_on_the_record():
    record = MemoryRecord()
    review.write_protocol(record, include=["students"], exclude=["no grades"], by=PERSON)
    review.log_search(record, queries=["a"], found=3, records=_found("p1", "p2", "p3"),
                      errors=[], by=AGENT)  # fmt: skip
    review.screen(record, _card(criterion="students", paper="p1"))
    review.screen(record, _card(False, "no grades", title="Other", paper="p2"))
    assert review.found(record)["p3"].title == "Study p3"
    assert review.statuses(record) == {
        "p1": review.INCLUDED, "p2": review.EXCLUDED, "p3": review.NOT_SCREENED,
    }  # fmt: skip
    review.screen(record, _card(False, "no grades", paper="p1"))  # screened again: set aside
    assert review.statuses(record)["p1"] == review.EXCLUDED


def test_an_agents_appraisal_waits_for_a_person():
    record = MemoryRecord()
    review.write_protocol(record, include=["students"], by=PERSON)
    kept = review.screen(record, _card(criterion="students"))
    fields = dict(design="cross-sectional survey", risk_of_bias="some concerns", applies="partly",
                  why="US students, not Vietnamese")  # fmt: skip
    with pytest.raises(ValueError, match="no kept study"):
        review.appraise(record, card="sourcecard-x", by=AGENT, **fields)
    review.appraise(record, card=kept.id, by=AGENT, **fields)
    assert review.unappraised(record) == [kept.id]
    review.confirm(record, kept.id, PERSON)
    assert review.unappraised(record) == []


def test_a_study_screened_again_has_only_its_latest_card():
    # a kept card with no checked quote, then set aside: only the set-aside card counts
    from logos_question.cards import current

    record = MemoryRecord()
    review.write_protocol(record, include=["students"], exclude=["no grades"], by=PERSON)
    first = review.screen(
        record, _card(criterion="students", doi="10.1/X").model_copy(update={"quote": ""})
    )
    again = review.screen(record, _card(False, "no grades", doi="10.1/x"))
    other = review.screen(record, _card(criterion="students", title="Other study"))
    assert again.based_on == [first.id]
    assert {c.id for c in current(record)} == {again.id, other.id}
