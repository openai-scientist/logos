"""Every hard rule a prompt states has a named check in code (see rules.py)."""

import importlib

import pytest
from logos_engine.harness import system_of

from logos_dataset import rules
from logos_dataset.prompts import load

CASES = [
    ("describe", "system", rules.DESCRIBE),
    ("describe", "dataset_system", rules.DESCRIBE_DATASET),
    ("propose", "system", rules.PROPOSE),
]


#: The declared call of each prompt: its hard rules are printed after the prompt's own words.
CALL_OF = {
    ("describe", "system"): "describe.CALL",
    ("describe", "dataset_system"): "describe.DATASET_CALL",
    ("propose", "system"): "propose.CALL",
}


def _system(step: str, key: str) -> str:
    module, name = CALL_OF[(step, key)].split(".")
    spec = getattr(importlib.import_module(f"logos_dataset.{module}"), name)
    return system_of(spec, load(step)[key])


@pytest.mark.parametrize(("step", "key", "rule_list"), CASES)
def test_each_rule_phrase_is_in_its_prompt(step, key, rule_list):
    prompt = " ".join(_system(step, key).split())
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
                    found = hasattr(importlib.import_module(f"logos_dataset.{module}"), function)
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
    from logos_dataset.engine import CONTRACT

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
        "sources",
        "a standard",
        "a source",
        (rules.Requirement("ask", "must", "check", "items:no_such_function"),),
    )
    cards = (*rules.METHOD_CARDS, bad)
    assert card_problems(cards, contract_steps()) == [
        "sources: ask: check items:no_such_function does not resolve"
    ]


def test_a_level_or_status_outside_the_allowed_values_is_found():
    bad = rules.MethodCard("sources", "s", "u", (rules.Requirement("ask", "shall", "partial", ""),))
    assert any("level shall" in p for p in card_problems((bad,), ["sources"]))
    assert any("status partial" in p for p in card_problems((bad,), ["sources"]))


def test_a_guidance_requirement_with_a_detail_is_found():
    bad = rules.MethodCard(
        "sources", "s", "u", (rules.Requirement("ask", "should", "guidance", "some detail"),)
    )
    assert card_problems((bad,), ["sources"]) == [
        "sources: ask: guidance must have an empty detail"
    ]


def test_a_missing_requirement_states_its_reason():
    bad = rules.MethodCard(
        "sources", "s", "u", (rules.Requirement("ask", "should", "missing", ""),)
    )
    assert card_problems((bad,), ["sources"]) == ["sources: ask: missing needs its reason"]


def boundary_problems(boundaries, fields, reviewers):
    """What is wrong with a boundary map against the fields of the hand-off object."""
    problems = [f"no boundary for {f}" for f in fields if not any(b.field == f for b in boundaries)]
    for b in boundaries:
        if b.field.split(".")[0] not in fields:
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
                found = hasattr(importlib.import_module(f"logos_dataset.{module}"), function)
            except ImportError:
                found = False
            if not found:
                problems.append(f"{b.field}: {b.control} {b.detail} does not resolve")
    return problems


def snapshot_fields():
    from logos_contract.handoff import DatasetSnapshot

    return list(DatasetSnapshot.model_fields)


def test_every_field_of_the_snapshot_has_a_boundary_and_every_function_resolves():
    from logos_dataset.review import AUDITOR

    assert boundary_problems(rules.BOUNDARIES, snapshot_fields(), [AUDITOR]) == []


def test_a_field_without_a_boundary_is_found():
    from logos_dataset.review import AUDITOR

    fields = snapshot_fields()
    dropped = fields[4]
    kept = tuple(b for b in rules.BOUNDARIES if b.field != dropped)
    assert boundary_problems(kept, fields, [AUDITOR]) == [f"no boundary for {dropped}"]


def test_a_function_that_does_not_resolve_is_found():
    from logos_dataset.review import AUDITOR

    bad = rules.Boundary("pair_fitness", "check", "items:no_such_function")
    assert boundary_problems((*rules.BOUNDARIES, bad), snapshot_fields(), [AUDITOR]) == [
        "pair_fitness: check items:no_such_function does not resolve"
    ]


def test_a_judge_without_a_known_reviewer_category_is_found():
    from logos_dataset.review import AUDITOR

    bad = rules.Boundary("pair_fitness", "judge", "the Data Auditor: taste")
    assert boundary_problems((*rules.BOUNDARIES, bad), snapshot_fields(), [AUDITOR]) == [
        "pair_fitness: judge the Data Auditor: taste names no reviewer category"
    ]


def test_a_boundary_on_a_field_the_object_lacks_is_found():
    from logos_dataset.review import AUDITOR

    bad = rules.Boundary("old_field.key", "derive", "handoff:build_snapshot")
    assert boundary_problems((*rules.BOUNDARIES, bad), snapshot_fields(), [AUDITOR]) == [
        "old_field.key: not a field of the object"
    ]


def test_the_prompt_does_not_send_the_agent_to_read_five_objects_the_task_already_holds():
    from logos_dataset.engine import SYSTEM_PROMPT

    prompt = " ".join(SYSTEM_PROMPT.split())
    assert "before you change anything" not in prompt
    assert "ask for several in one read_object call" in prompt
