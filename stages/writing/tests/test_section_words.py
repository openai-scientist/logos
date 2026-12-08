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
