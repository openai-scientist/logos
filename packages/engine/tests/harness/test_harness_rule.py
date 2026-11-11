"""One rule concept: the same rule list builds the words a model reads, checks a subject and
answers a violation; a guidance rule is words only, and every hard rule names its check."""

import pytest

from logos_engine import Finish
from logos_engine.harness import CallSpec, HarnessRule
from logos_engine.harness.calls import _self_checked
from logos_engine.harness.loop import Repaired
from logos_engine.harness.rules import describe, observation, violations
from logos_engine.harness.tool_rules import ToolRule


def _no_digit(text: str) -> str | None:
    return "the text holds a digit" if any(c.isdigit() for c in text) else None


DIGITS = HarnessRule("A sentence holds no digit.", _no_digit, "Write the number in words.")
TONE = HarnessRule("Keep the tone plain.", kind="guidance")


def test_a_hard_rule_needs_a_check_and_a_guidance_rule_has_none():
    with pytest.raises(ValueError):
        HarnessRule("A sentence holds no digit.")
    with pytest.raises(ValueError):
        HarnessRule("Keep the tone plain.", _no_digit, kind="guidance")


def test_a_rule_names_its_check_for_a_static_test_and_guidance_names_none():
    module, name = DIGITS.ref.split(":")
    assert module == __name__ and name == "_no_digit"
    assert TONE.ref == ""


def test_the_same_list_builds_the_words_checks_and_answers():
    rules = [DIGITS, TONE]
    words = describe("Write one sentence.", rules)
    assert "- A sentence holds no digit." in words and "- Keep the tone plain." in words
    assert violations(rules, "it rose by 4") == [(DIGITS, "the text holds a digit")]
    assert violations(rules, "it rose by four") == []  # guidance is never broken by code
    answer = observation(violations(rules, "4"))
    assert answer["check"] == DIGITS.text and answer["next"] == DIGITS.fix


def test_an_old_tool_rule_and_the_shared_rule_check_alike():
    old = ToolRule(DIGITS.text, _no_digit, DIGITS.fix)
    assert violations([old], "4") == [(old, "the text holds a digit")]


def test_a_declared_call_checks_its_answer_by_the_shared_rules():
    spec = CallSpec(
        "say",
        (HarnessRule("A note holds no digit.", lambda r: _no_digit(r.note), "x"), TONE),
        "code",
    )
    finish = _self_checked(spec, Finish(Repaired, lambda out, trace: []))
    assert finish.check(Repaired(note="4 points"), None) == ["the text holds a digit (x)"]
    assert finish.check(Repaired(note="four points"), None) == []
