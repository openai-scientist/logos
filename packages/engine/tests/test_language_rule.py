from logos_contract import language as contract_language

from logos_engine import language as engine_language


def test_engine_language_rule_is_the_contract_function():
    assert engine_language.language_rule is contract_language.language_rule
    assert engine_language.language_rule("en") is None
    assert "Vietnamese" in (engine_language.language_rule("vi") or "")
