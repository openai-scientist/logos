"""Every hard rule a prompt states has a named check in code (see rules.py)."""

import importlib

import pytest

from logos_dataset import rules
from logos_dataset.prompts import load

CASES = [
    ("describe", "system", rules.DESCRIBE),
    ("describe", "dataset_system", rules.DESCRIBE_DATASET),
    ("propose", "system", rules.PROPOSE),
]


@pytest.mark.parametrize(("step", "key", "rule_list"), CASES)
def test_each_rule_phrase_is_in_its_prompt(step, key, rule_list):
    prompt = " ".join(load(step)[key].split())
    for rule in rule_list:
        assert " ".join(rule.phrase.split()) in prompt, rule.phrase


@pytest.mark.parametrize(("step", "key", "rule_list"), CASES)
def test_each_rule_names_a_function_that_exists(step, key, rule_list):
    for rule in rule_list:
        module, function = rule.check.split(":")[0].split(".")
        assert hasattr(importlib.import_module(f"logos_dataset.{module}"), function)


def test_every_prompt_has_system_user_and_repair():
    assert {"system", "user", "repair"} <= set(load("describe")) & set(load("propose"))


def test_each_engine_rule_is_in_the_system_prompt_and_names_a_function_that_exists():
    from logos_dataset.engine import SYSTEM_PROMPT

    prompt = " ".join(SYSTEM_PROMPT.split())
    for rule in rules.ENGINE:
        assert " ".join(rule.phrase.split()) in prompt, rule.phrase
        if rule.check == "content":
            continue
        module, function = rule.check.split(":")
        assert hasattr(importlib.import_module(f"logos_dataset.{module}"), function), rule.check
