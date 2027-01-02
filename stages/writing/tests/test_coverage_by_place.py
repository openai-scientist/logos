"""Every result of the record has a place in the paper: a sentence that prints it or a table
that shows it. A result is said in full once, where it is reported; the sections that sum up or
discuss it name it in their own words, so no Results sentence comes back word for word."""

from __future__ import annotations

from logos_writing.paper import (
    DraftParagraph,
    Paper,
    Sentence,
    SentencePlan,
    WrittenSection,
    coverage_gaps,
)

from .test_paper import _frame

RESULT = SentencePlan(role="evidence", keys=["A1", "A1.ci", "H1.verdict"], statements=["F1"])


def test_codes_full_result_sentence_stands_in_the_results_only():
    frame = _frame()
    assert frame.core_of(RESULT, "results-2")
    for elsewhere in ("conclusion-1", "discussion-2", "introduction-3"):
        assert frame.core_of(RESULT, elsewhere) is None


def _paper(*sections: tuple[str, list[str]]) -> Paper:
    return Paper(
        title="",
        abstract="",
        keywords=[],
        sections=[
            WrittenSection(
                section_id=sid,
                heading=sid,
                paragraphs=[
                    DraftParagraph(
                        paragraph_id=f"{sid}-1", sentences=[Sentence(text=t) for t in texts]
                    )
                ],
            )
            for sid, texts in sections
        ],
    )


def test_a_result_with_no_sentence_and_no_table_is_told():
    frame = _frame()
    frame.shown = {}
    found = coverage_gaps(_paper(("results", ["Nothing is printed here at all."])), frame)
    assert any("A1 has no place in the paper" in g for g in found)
    frame.shown = {"tab:main": {"A1", "A2", "A3", "A4", "SA"}}
    found = coverage_gaps(_paper(("results", ["Nothing is printed here at all."])), frame)
    assert not any("has no place" in g for g in found)


def test_a_sentence_said_word_for_word_in_two_sections_is_told():
    said = "The gain of the first-semester model was {{A1}} (95% interval {{A1.ci}})."
    frame = _frame()
    found = coverage_gaps(_paper(("results", [said]), ("conclusion", [said])), frame)
    assert any("conclusion-1.s1 repeats results-1.s1" in g for g in found)
