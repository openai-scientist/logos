"""Every hard rule a PI prompt states has a named check in code (see rules.py)."""

import importlib

import pytest

from logos_oversight.deliberation import prompt
from logos_oversight.rules import RULES


def _squash(text: str) -> str:
    return " ".join(text.split())


@pytest.mark.parametrize("rule", RULES, ids=lambda r: f"{r.prompt}:{r.phrase[:40]}")
def test_each_rule_phrase_is_in_its_prompt(rule):
    assert _squash(rule.phrase) in _squash(prompt(rule.prompt))


@pytest.mark.parametrize("rule", RULES, ids=lambda r: f"{r.prompt}:{r.phrase[:40]}")
def test_each_rule_names_a_check_that_exists(rule):
    if rule.check == "content":
        return
    module, function = rule.check.split(":")
    found = importlib.import_module(f"logos_oversight.{module}")
    assert hasattr(found, function), rule.check
