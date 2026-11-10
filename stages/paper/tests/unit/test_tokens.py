from logos_paper.tokens import (
    markup_problems,
    number_words,
    sentences,
    tokens,
    unreferenced_numbers,
)


def test_a_typed_number_is_found_and_a_token_number_is_not():
    assert unreferenced_numbers("The estimate was 0.27 points.") == ["0.27"]
    assert unreferenced_numbers("The estimate was {{ref:H1.estimate}} points.") == []


def test_years_plan_ids_and_numbered_items_are_not_typed_numbers():
    text = "In 2025, H1 and H1-fork-1 and C1 met item 13 and items 6a and 7; section 4 says so."
    assert unreferenced_numbers(text) == []
    # a number next to an allowed one is still found
    assert unreferenced_numbers("In 2025, 312 developers answered.") == ["312"]
    assert unreferenced_numbers("A rate of 2025% is not a year.") == ["2025"]


def test_a_fraction_or_a_power_sign_is_a_typed_number():
    assert unreferenced_numbers("About ½ of them, a χ² test.") == ["½", "²"]


def test_a_count_in_words_is_found_and_a_compound_word_is_not():
    text = "A double-blind, third-party, manifold design; pay doubled and rose twofold."
    assert number_words(text) == ["doubled", "twofold"]


def test_markup_and_a_malformed_token_are_problems():
    assert markup_problems("plain words {{ref:x}}") == []
    found = " ".join(markup_problems("a <b>bold</b> | cell $x$ \\cite ![i](u) {{ref x}}"))
    for what in ("HTML", "table", "formula", "backslash", "image", "link", "malformed token"):
        assert what in found


def test_sentences_end_before_a_token_and_never_inside_one():
    text = (
        "The plan fixed H1 (e.g. the margin). {{claim:H1}}The estimate was {{ref:H1.estimate}}."
        "\n\n- A list item. Another sentence."
    )
    found = sentences(text)
    assert [s.text for s in found] == [
        "The plan fixed H1 (e.g. the margin).",
        "{{claim:H1}}The estimate was {{ref:H1.estimate}}.",
        "- A list item.",
        "Another sentence.",
    ]
    assert found[1].of("claim") == ["H1"] and found[1].of("ref") == ["H1.estimate"]
    assert found[1].plain == "the estimate was ."


def test_a_cite_names_its_card_and_its_quote():
    (cite,) = tokens("as found {{cite:card-1#effect1}}")
    assert (cite.kind, cite.card, cite.quote) == ("cite", "card-1", "effect1")
    (bare,) = tokens("{{cite:card-1}}")
    assert bare.quote is None
