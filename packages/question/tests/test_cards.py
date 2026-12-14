from logos_data.record import MemoryRecord
from logos_question.cards import RETRACTED, card, citable, uncited
from logos_question.objects import FoundPaper

ABSTRACT = "Students working more than 15 hours a week had a lower GPA in the first year."


def _paper(**extra):
    return FoundPaper(id="p1", title="Work and grades", abstract=ABSTRACT, doi="10.1/x", **extra)


def test_a_quote_found_word_for_word_is_checked():
    kept = card(
        _paper(),
        included=True,
        reason="on topic",
        by="agent:q",
        quote="working more than 15  HOURS a week",
    )
    assert kept.quote_checked and kept.doi == "10.1/x"


def test_a_quote_typed_with_plain_dashes_and_quote_marks_is_word_for_word():
    printed = "OA articles received more citations than non\u2010OA ones \u201cin year one\u201d."
    kept = card(
        _paper().model_copy(update={"abstract": printed}),
        included=True,
        reason="on topic",
        by="agent:q",
        quote='more citations than non-OA ones "in year one"',
    )
    assert kept.quote_checked


def test_a_paraphrase_is_no_quote():
    kept = card(
        _paper(),
        included=True,
        reason="on topic",
        by="agent:q",
        quote="students who work a lot get worse grades",
    )
    assert not kept.quote_checked


def test_a_full_text_the_researcher_added_is_read_instead_of_the_abstract():
    kept = card(
        _paper(),
        included=True,
        reason="on topic",
        by="agent:q",
        quote="the effect vanished after adjustment",
        text="... the effect vanished after adjustment ...",
    )
    assert kept.quote_checked


def test_a_retracted_study_is_set_aside():
    out = card(_paper(retracted=True), included=True, reason="on topic", by="agent:q")
    assert not out.included and out.reason == RETRACTED


def test_only_kept_cards_with_checked_quotes_are_citable():
    record = MemoryRecord()
    good = record.append(
        card(_paper(), included=True, reason="on topic", by="agent:q", quote="lower GPA")
    )
    record.append(card(_paper(), included=True, reason="on topic", by="agent:q", quote="made up"))
    assert citable(record) == [good]
    assert uncited(record, [good.id, "card-invented"]) == ["card-invented"]


def test_a_gap_rests_on_citable_cards_and_a_new_gap_on_the_screened_search():
    from logos_question.cards import gap_problems
    from logos_question.objects import Gap

    record = MemoryRecord()
    good = record.append(
        card(_paper(), included=True, reason="on topic", by="agent:q", quote="lower GPA")
    )
    dropped = record.append(card(_paper(), included=False, reason="other population", by="a"))
    gap = Gap(kind="context", text="No Vietnamese study", proposed_by="agent:q")
    assert gap_problems(gap, record) == ["a context gap cites the studies it rests on"]
    assert gap_problems(gap.model_copy(update={"based_on": [good.id]}), record) == []
    assert gap_problems(gap.model_copy(update={"based_on": [dropped.id]}), record) != []
    new = Gap(kind="new", text="Nobody asked it", proposed_by="agent:q", based_on=[dropped.id])
    assert gap_problems(new, record) == []


def test_a_quote_from_the_full_text_is_checked_against_it():
    from logos_data.record import MemoryRecord
    from logos_question.cards import card, recheck

    record = MemoryRecord()
    made = record.append(
        card(_paper(), included=True, reason="on topic", by="agent:q", quote="in chapter three")
    )
    assert not made.quote_checked
    full = "The results, as reported in chapter three, hold for all cohorts."
    again = recheck(record, made.id, full)
    assert again.quote_checked and again.based_on == [made.id] and again.version == 2
    assert not recheck(record, again.id, full, quote="not in the text").quote_checked
