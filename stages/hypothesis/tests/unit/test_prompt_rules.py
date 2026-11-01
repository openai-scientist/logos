"""Every hard rule a prompt states has a named check in code (see rules.py)."""

import importlib

import pytest

from logos_hypothesis import rules
from logos_hypothesis.engine import SYSTEM_PROMPT
from logos_hypothesis.evidence import appraisal, cards, screening, support
from logos_hypothesis.hypotheses import PRIOR_ART_SYSTEM

CASES = [
    ("engine", SYSTEM_PROMPT, rules.ENGINE),
    ("cards", cards.SYSTEM, rules.CARDS),
    ("appraisal", appraisal.SYSTEM, rules.APPRAISAL),
    ("screening", screening.FIRST_SYSTEM, rules.SCREENING),
    ("quote support", support.SYSTEM, rules.SUPPORT),
    ("prior art", PRIOR_ART_SYSTEM, rules.PRIOR_ART),
]


def _squash(text: str) -> str:
    return " ".join(text.split())


@pytest.mark.parametrize(("name", "prompt", "rule_list"), CASES)
def test_each_rule_phrase_is_in_its_prompt(name, prompt, rule_list):
    for rule in rule_list:
        assert _squash(rule.phrase) in _squash(prompt), (name, rule.phrase)


@pytest.mark.parametrize(("name", "prompt", "rule_list"), CASES)
def test_each_rule_names_a_check_that_exists(name, prompt, rule_list):
    for rule in rule_list:
        if rule.check == "content":
            continue
        module, function = rule.check.split(":")
        found = importlib.import_module(f"logos_hypothesis.{module}")
        assert hasattr(found, function), rule.check
