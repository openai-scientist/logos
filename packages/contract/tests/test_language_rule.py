from logos_contract.language import code_language_rule, language_rule

NAMES_SENTENCE = "Keep in English everything the code reads back: variable names"


def test_language_rule_default_is_none():
    assert language_rule("en") is None


def test_language_rule_vi_names_the_language():
    rule = language_rule("vi")
    assert rule is not None
    assert rule.startswith("Language. The researcher reads Vietnamese.")
    assert rule.endswith("to the journal's standard.")


def test_code_language_rule_vi_has_both_sentences():
    rule = code_language_rule("vi")
    assert NAMES_SENTENCE in rule
    assert (
        "Write `display_instruction` and every text meant for the researcher in natural Vietnamese."
        in rule
    )


def test_code_language_rule_en_has_only_names():
    rule = code_language_rule("en")
    assert NAMES_SENTENCE in rule
    assert "display_instruction" not in rule
