"""Every hard rule a PI prompt states has a named check in code (see rules.py)."""

import importlib
from pathlib import Path

import pytest
from logos_engine.harness.rules import HarnessRule

from logos_oversight.deliberation import prompt
from logos_oversight.rules import RULES


def _squash(text: str) -> str:
    return " ".join(text.split())


def _resolve(ref: str):
    """The function a rule's ``ref`` (``module:qualname``) names."""
    module, qualname = ref.split(":")
    found = importlib.import_module(module)
    for part in qualname.split("."):
        found = getattr(found, part)
    return found


@pytest.mark.parametrize("pair", RULES, ids=lambda p: f"{p[0]}:{p[1].text[:40]}")
def test_each_rule_phrase_is_in_its_prompt(pair):
    name, rule = pair
    assert _squash(rule.text) in _squash(prompt(name))


@pytest.mark.parametrize("pair", RULES, ids=lambda p: f"{p[0]}:{p[1].text[:40]}")
def test_each_rule_names_a_check_that_exists(pair):
    _, rule = pair
    if rule.kind == "guidance":
        assert rule.check is None and rule.ref == ""
        return
    assert callable(_resolve(rule.ref)), rule.ref


def test_every_rule_is_the_one_rule_of_the_harness():
    assert all(isinstance(rule, HarnessRule) for _, rule in RULES)
    assert {name for name, _ in RULES} == {"constitution", "stage_outcome", "charter", "close"}


def test_a_rule_code_cannot_check_is_guidance_and_the_others_are_hard():
    guidance = [rule.text for _, rule in RULES if rule.kind == "guidance"]
    assert guidance == [
        "Argue the order with rank_next_research before you decide",
        "Never treat a proposal as the researcher's question",
        "Do not oversell.",
        "Do not repeat its work or nitpick wording.",
    ]
    assert all(rule.check is not None for _, rule in RULES if rule.kind == "hard")


def test_the_service_keeps_no_rule_concept_of_its_own():
    source = Path(__file__).parents[1] / "src" / "logos_oversight"
    own = [p.name for p in source.glob("*.py") if "\nclass Rule" in p.read_text(encoding="utf-8")]
    assert own == []
