"""Every hard rule the engine prompt states has a named check in code (see rules.py)."""

import importlib

import pytest

from logos_experiment_design import rules
from logos_experiment_design.engine import SYSTEM_PROMPT


def _squash(text: str) -> str:
    return " ".join(text.split())


@pytest.mark.parametrize("rule", rules.ENGINE, ids=lambda r: r.phrase[:50])
def test_each_rule_phrase_is_in_the_prompt(rule):
    assert _squash(rule.phrase) in _squash(SYSTEM_PROMPT)


@pytest.mark.parametrize("rule", rules.ENGINE, ids=lambda r: r.phrase[:50])
def test_each_rule_names_a_check_that_exists(rule):
    if rule.check == "content":
        return
    module, function = rule.check.split(":")
    found = importlib.import_module(f"logos_experiment_design.{module}")
    assert hasattr(found, function), rule.check
