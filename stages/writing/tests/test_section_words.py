"""The words a section is written in follow its plan: a plan with more paragraphs than the
venue's usual range holds is given the room they need, so a section the record gives much to say
is never sent back for a length it cannot meet."""

from types import SimpleNamespace

from logos_writing.craft import Limits
from logos_writing.paper import DraftParagraph, Sentence, section_too_long, section_words


def _frame(words=(150, 400)):
    spec = SimpleNamespace(words=words)
    profile = SimpleNamespace(section=lambda sid: spec if sid == "limitations" else None)
    return SimpleNamespace(profile=profile, limits=Limits())


def _paragraphs(count: int, words_each: int) -> list[DraftParagraph]:
    text = " ".join(["word"] * (words_each - 1)) + " end."
    return [
        DraftParagraph(paragraph_id=f"limitations-{n}", sentences=[Sentence(text=text)])
        for n in range(1, count + 1)
    ]


def test_a_plan_the_usual_range_holds_keeps_that_range():
    assert section_words("limitations", 2, _frame()) == (150, 400)
    assert section_words("unknown", 2, _frame()) is None


def test_a_plan_of_more_paragraphs_than_the_range_holds_is_given_room_for_them():
    # Nine limitations, one paragraph each, at the middle of a paragraph's limits (80 to 220).
    assert section_words("limitations", 9, _frame()) == (150, 9 * 150)


def test_nine_paragraphs_of_usual_size_are_not_too_long_and_padded_ones_still_are():
    frame = _frame()
    assert section_too_long("limitations", _paragraphs(9, 120), frame) == []
    over = section_too_long("limitations", _paragraphs(9, 200), frame)
    assert over == ["the section has 1800 words; write 150-1350"]
    # With two paragraphs the venue's range stands, and the same words are too many.
    assert section_too_long("limitations", _paragraphs(2, 300), frame) == [
        "the section has 600 words; write 150-400"
    ]


def test_a_revision_is_told_how_long_its_section_is_and_may_be():
    """The Results of the first paper on three studies went back five times for a length their
    writer had not been told."""
    from logos_writing.steps.revision import _length_told

    told = _length_told("limitations", _paragraphs(2, 100), _frame())
    assert told == {"now": 200, "least": 150, "most": 400}
    # one the check let through a little over its range is not asked to shrink
    assert _length_told("limitations", _paragraphs(2, 225), _frame())["most"] == 450
    assert _length_told("unknown", _paragraphs(1, 5), _frame()) is None


def test_a_problem_whose_sentence_only_moved_is_not_new():
    """A revision that added a sentence was sent back for the repeats its section already had,
    each under the number its sentence had moved to."""
    from logos_writing.steps.revision import _added, _unnumbered

    stood = _unnumbered(["results-7.s3: says again what results-6.s3 said"])
    moved = "results-7.s4: says again what results-6.s3 said"
    second = "results-7.s5: says again what results-6.s1 said"
    assert _added([moved], stood) == []
    assert _added([moved, second], stood) == [second]
    assert _added(["results-8.s1: says again what results-6.s1 said"], stood) != []
