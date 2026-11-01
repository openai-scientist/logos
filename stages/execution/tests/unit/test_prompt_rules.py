"""Every hard rule the engine prompt states has a named check in code (see rules.py)."""

import importlib

import pytest

from logos_execution import rules
from logos_execution.engine import SYSTEM_PROMPT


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
    found = importlib.import_module(f"logos_execution.{module}")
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
                    found = hasattr(importlib.import_module(f"logos_execution.{module}"), function)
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
    from logos_execution.items import CONTRACT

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
        "lock",
        "a standard",
        "a source",
        (rules.Requirement("ask", "must", "check", "items:no_such_function"),),
    )
    cards = (*rules.METHOD_CARDS, bad)
    assert card_problems(cards, contract_steps()) == [
        "lock: ask: check items:no_such_function does not resolve"
    ]


def test_a_level_or_status_outside_the_allowed_values_is_found():
    bad = rules.MethodCard("lock", "s", "u", (rules.Requirement("ask", "shall", "partial", ""),))
    assert any("level shall" in p for p in card_problems((bad,), ["lock"]))
    assert any("status partial" in p for p in card_problems((bad,), ["lock"]))


def test_a_guidance_requirement_with_a_detail_is_found():
    bad = rules.MethodCard(
        "lock", "s", "u", (rules.Requirement("ask", "should", "guidance", "some detail"),)
    )
    assert card_problems((bad,), ["lock"]) == ["lock: ask: guidance must have an empty detail"]


def test_a_missing_requirement_states_its_reason():
    bad = rules.MethodCard("lock", "s", "u", (rules.Requirement("ask", "should", "missing", ""),))
    assert card_problems((bad,), ["lock"]) == ["lock: ask: missing needs its reason"]


def boundary_problems(boundaries, fields, reviewers):
    """What is wrong with a boundary map against the fields of the hand-off object."""
    problems = [f"no boundary for {f}" for f in fields if not any(b.field == f for b in boundaries)]
    for b in boundaries:
        if not any(b.field == f or b.field.startswith(f"{f}.") for f in fields):
            problems.append(f"{b.field}: not a field of the object")
        if b.control not in rules.CONTROLS:
            problems.append(f"{b.field}: control {b.control}")
        elif b.control == "judge":
            name, _, category = b.detail.partition(": ")
            found = next((r for r in reviewers if r.name == name), None)
            if found is None or category not in found.taxonomy:
                problems.append(f"{b.field}: judge {b.detail} names no reviewer category")
        else:
            module, _, function = b.detail.partition(":")
            try:
                found = hasattr(importlib.import_module(f"logos_execution.{module}"), function)
            except ImportError:
                found = False
            if not found:
                problems.append(f"{b.field}: {b.control} {b.detail} does not resolve")
    return problems


def bundle_fields():
    """The fields of the bundle and, as ``candidates.<name>``, those of each candidate."""
    from logos_contract.handoff import EvidenceBundle, LaneCandidate

    return [*EvidenceBundle.model_fields, *(f"candidates.{n}" for n in LaneCandidate.model_fields)]


def test_every_field_of_the_bundle_has_a_boundary_and_every_function_resolves():
    from logos_execution.review import SKEPTIC

    assert boundary_problems(rules.BOUNDARIES, bundle_fields(), [SKEPTIC]) == []


def test_a_field_without_a_boundary_is_found():
    from logos_execution.review import SKEPTIC

    fields = bundle_fields()
    dropped = "tried_ledger"
    kept = tuple(b for b in rules.BOUNDARIES if not b.field.startswith(dropped))
    assert boundary_problems(kept, fields, [SKEPTIC]) == [f"no boundary for {dropped}"]


def test_a_function_that_does_not_resolve_is_found():
    from logos_execution.review import SKEPTIC

    bad = rules.Boundary("grade", "check", "report.grade:no_such_function")
    assert boundary_problems((*rules.BOUNDARIES, bad), bundle_fields(), [SKEPTIC]) == [
        "grade: check report.grade:no_such_function does not resolve"
    ]


def test_a_judge_without_a_known_reviewer_category_is_found():
    from logos_execution.review import SKEPTIC

    bad = rules.Boundary("grade", "judge", "the Skeptic: taste")
    assert boundary_problems((*rules.BOUNDARIES, bad), bundle_fields(), [SKEPTIC]) == [
        "grade: judge the Skeptic: taste names no reviewer category"
    ]


def test_a_boundary_on_a_field_the_object_lacks_is_found():
    from logos_execution.review import SKEPTIC

    bad = rules.Boundary("old_field.key", "derive", "report.bundle:build_bundle")
    assert boundary_problems((*rules.BOUNDARIES, bad), bundle_fields(), [SKEPTIC]) == [
        "old_field.key: not a field of the object"
    ]
