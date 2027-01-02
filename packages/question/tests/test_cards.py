import pytest

from logos_data.reads import as_written
from logos_data.record import MemoryRecord
from logos_question.cards import RETRACTED, card, citable, uncited
from logos_question.objects import FoundPaper

ABSTRACT = "Students working more than 15 hours a week had a lower GPA in the first year."


def _paper(**extra):
    return FoundPaper(id="p1", title="Work and grades", abstract=ABSTRACT, doi="10.1/x", **extra)


@pytest.mark.parametrize(("abstract", "text", "quote"), [
    (ABSTRACT, None, "working more than 15  HOURS a week"),
    ("OA articles received more citations than non\u2010OA ones \u201cin year one\u201d.", None,
     'more citations than non-OA ones "in year one"'),
    # a full text the researcher added is read instead of the abstract
    (ABSTRACT, "... the effect vanished after adjustment ...",
     "the effect vanished after adjustment"),
])  # fmt: skip
def test_a_quote_is_checked_word_for_word_whatever_its_case_spaces_and_dashes(
    abstract, text, quote
):
    paper = _paper().model_copy(update={"abstract": abstract})
    kept = card(paper, included=True, reason="on topic", by="agent:q", quote=quote,
                **({"text": text} if text else {}))  # fmt: skip
    assert kept.quote_checked and kept.doi == "10.1/x"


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


SOURCE = (
    "Results. In the trial of 48 patients, serum albumin rose from 3.1 to 3.4 g/dL [12] in the "
    "late\u2010evening snack group (p < 0.05), and did not change with ordinary food. Discussion."
)


@pytest.mark.parametrize(
    ("copy", "kept"),
    [
        # a lost footnote mark and hyphen: the source's own words are kept, not the copy's
        ("serum albumin rose from 3.1 to 3.4 g/dL in the late evening snack group (p<0.05)",
         "serum albumin rose from 3.1 to 3.4 g/dL [12] in the late\u2010evening snack group "
         "(p < 0.05"),
        ("serum albumin rose from 3.1 to 3.9 g/dL in the late evening snack group", None),
        ("serum albumin rose from -3.1 to 3.4 g/dL [12] in the late evening snack group", None),
        ("the snack clearly helped these patients to keep their albumin", None),
        ("", None),
    ],
)  # fmt: skip
def test_a_near_copy_is_kept_in_the_words_of_the_source_and_never_with_another_number(copy, kept):
    assert as_written(copy, SOURCE) == kept
