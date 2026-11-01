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


def card_problems(cards, steps):
    """What is wrong with a set of method cards against the contract items of the stage."""
    problems = [f"no card for {s}" for s in steps if not any(c.step == s for c in cards)]
    for card in cards:
        if card.step not in steps:
            problems.append(f"{card.step}: not a contract item")
        if not card.requirements:
            problems.append(f"{card.step}: no requirement")
        for req in card.requirements:
            where = f"{card.step}: {req.text}"
            if req.level not in rules.LEVELS:
                problems.append(f"{where}: level {req.level}")
            if req.status not in rules.STATUSES:
                problems.append(f"{where}: status {req.status}")
            elif req.status == "check":
                module, _, function = req.detail.partition(":")
                try:
                    found = hasattr(importlib.import_module(f"logos_hypothesis.{module}"), function)
                except ImportError:
                    found = False
                if not found:
                    problems.append(f"{where}: check {req.detail} does not resolve")
            elif req.status == "guidance" and req.detail:
                problems.append(f"{where}: guidance must have an empty detail")
            elif req.status in ("different", "missing") and not req.detail.strip():
                problems.append(f"{where}: {req.status} needs its reason")
    return problems


def contract_steps():
    from logos_hypothesis.engine import CONTRACT

    return [item.key for item in CONTRACT]


def test_every_contract_item_has_a_card_and_every_check_resolves():
    assert card_problems(rules.METHOD_CARDS, contract_steps()) == []


def test_a_contract_item_without_a_card_is_found():
    steps = contract_steps()
    dropped = steps[3]
    cards = tuple(c for c in rules.METHOD_CARDS if c.step != dropped)
    assert card_problems(cards, steps) == [f"no card for {dropped}"]


def test_a_check_that_does_not_resolve_is_found():
    bad = rules.MethodCard(
        "screening",
        "a standard",
        "a source",
        (rules.Requirement("ask", "must", "check", "evidence.screening:no_such_function"),),
    )
    cards = (*rules.METHOD_CARDS, bad)
    assert card_problems(cards, contract_steps()) == [
        "screening: ask: check evidence.screening:no_such_function does not resolve"
    ]


def test_a_level_or_status_outside_the_allowed_values_is_found():
    bad = rules.MethodCard(
        "screening", "s", "u", (rules.Requirement("ask", "shall", "partial", ""),)
    )
    found = card_problems((bad,), ["screening"])
    assert any("level shall" in p for p in found)
    assert any("status partial" in p for p in found)


def test_a_guidance_requirement_with_a_detail_is_found():
    bad = rules.MethodCard(
        "screening", "s", "u", (rules.Requirement("ask", "should", "guidance", "some detail"),)
    )
    assert card_problems((bad,), ["screening"]) == [
        "screening: ask: guidance must have an empty detail"
    ]


def test_a_missing_requirement_states_its_reason():
    bad = rules.MethodCard(
        "screening", "s", "u", (rules.Requirement("ask", "should", "missing", ""),)
    )
    assert card_problems((bad,), ["screening"]) == ["screening: ask: missing needs its reason"]
