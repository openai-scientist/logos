"""Two rivals of one kind (two confounders) read the same in the kind's words, so the line of the
selection names each by its own statement, or by its place when the statement is too long."""

from logos_hypothesis.evidence.rivals import line

SHORT = "Prior academic preparation may relate to both credited units and dropout."
GENERIC = "A cause of both that no column of the table measures may produce the relation."
LONG = "x " * 100


def _record(*statements):
    return {
        "rivals": [
            {"kind": "confounder", "statement": s, "columns": [], "distinguishable": False}
            for s in statements
        ]
    }


def test_two_rivals_of_one_kind_each_say_their_own_words():
    said = line(_record(SHORT, GENERIC))
    assert SHORT.rstrip(".") in said and GENERIC.rstrip(".") in said


def test_a_rival_too_long_to_show_is_named_by_its_place():
    said = line(_record(LONG, LONG))
    assert "the first one" in said and "the second one" in said


def test_a_rival_alone_of_its_kind_keeps_the_kind_words():
    said = line(_record(SHORT))
    assert SHORT.rstrip(".") not in said
