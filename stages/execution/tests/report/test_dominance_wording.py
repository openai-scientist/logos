"""The wording grid of a dominance text: no word that states a cause, the blocks whose order the
data cannot show are said to be indistinguishable, and the unexplained share is always stated."""

import pytest

from logos_execution.report.dominance import dominance_text, uncertain_pairs, wording_problem
from logos_execution.report.render import _dominance_line


def block(name, weight, low, high):
    return {"name": name, "weight": weight, "ci_low": low, "ci_high": high}


CLEAR = {
    "n_rows": 400,
    "r2": 0.4,
    "blocks": [block("design", 0.3, 0.25, 0.35), block("person", 0.1, 0.05, 0.15)],
}
OVERLAP = {
    "n_rows": 400,
    "r2": 0.4,
    "blocks": [block("design", 0.22, 0.12, 0.3), block("person", 0.18, 0.1, 0.26)],
}


def test_only_blocks_with_overlapping_intervals_are_uncertain():
    assert uncertain_pairs(CLEAR["blocks"]) == []
    assert uncertain_pairs(OVERLAP["blocks"]) == [("design", "person")]


def test_a_correct_text_passes_and_states_the_unexplained_share():
    text = dominance_text(CLEAR)
    assert wording_problem(text, uncertain=False) is None
    assert "unexplained share is 0.6" in text and "cannot be told apart" not in text


def test_an_uncertain_rank_is_said_to_be_indistinguishable():
    text = dominance_text(OVERLAP)
    assert "design and person cannot be told apart" in text
    assert wording_problem(text, uncertain=True) is None


def test_an_uncertain_rank_without_the_phrase_is_refused():
    text = dominance_text(CLEAR)  # the same text, but a rank is not reliable
    assert "cannot be told apart" in wording_problem(text, uncertain=True)


@pytest.mark.parametrize("word", ["causes", "drives", "because of", "leads to"])
def test_a_causal_word_is_refused(word):
    text = f"Design {word} the outcome. The unexplained share is 0.6."
    assert "states a cause" in wording_problem(text, uncertain=False)


def test_a_text_without_the_unexplained_share_is_refused_unless_it_is_a_proposal():
    text = "The blocks together reach R squared 0.4."
    assert "unexplained" in wording_problem(text, uncertain=False)
    assert wording_problem(text, uncertain=False, whole=False) is None


def test_a_block_name_that_states_a_cause_makes_the_report_fall_back_to_plain_pairs():
    named = {**CLEAR, "blocks": [block("driver", 0.3, 0.25, 0.35), *CLEAR["blocks"][1:]]}
    with pytest.raises(ValueError, match="states a cause"):
        dominance_text(named)
    assert _dominance_line({"result": named}) is None
    assert _dominance_line({"result": {"reason": "constant"}}) is None
    assert _dominance_line({"result": CLEAR}) == dominance_text(CLEAR)
