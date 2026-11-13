"""Every hard rule a prompt states has a named check in code (see rules.py)."""

import importlib

import pytest

from logos_hypothesis import rules
from logos_hypothesis.engine import SYSTEM_PROMPT
from logos_hypothesis.evidence import appraisal, cards, concept, screening, support
from logos_hypothesis.gap_choice import ANATOMY_SYSTEM
from logos_hypothesis.hypotheses import PRIOR_ART_SYSTEM

CASES = [
    ("engine", SYSTEM_PROMPT, rules.ENGINE),
    ("cards", cards.SYSTEM, rules.CARDS),
    ("appraisal", appraisal.SYSTEM, rules.APPRAISAL),
    ("screening", screening.FIRST_SYSTEM, rules.SCREENING),
    ("quote support", support.SYSTEM, rules.SUPPORT),
    ("concept match", concept.SYSTEM, rules.CONCEPT),
    ("prior art", PRIOR_ART_SYSTEM, rules.PRIOR_ART),
    ("gap anatomy", ANATOMY_SYSTEM, rules.GAP_ANATOMY),
]


def _squash(text: str) -> str:
    return " ".join(text.split())


@pytest.mark.parametrize(("name", "prompt", "rule_list"), CASES)
def test_each_rule_phrase_is_in_its_prompt(name, prompt, rule_list):
    for rule in rule_list:
        assert _squash(rule.phrase) in _squash(prompt), (name, rule.phrase)


def test_the_prompt_reads_time_from_the_timeline_and_names_no_field_the_snapshot_dropped():
    text = _squash(SYSTEM_PROMPT)
    assert "a confirmed order on the timeline" in text
    assert "time axis" not in text and "without a timeline" not in text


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
                found = hasattr(importlib.import_module(f"logos_hypothesis.{module}"), function)
            except ImportError:
                found = False
            if not found:
                problems.append(f"{b.field}: {b.control} {b.detail} does not resolve")
    return problems


def set_fields():
    """The fields of the hypothesis set and, as ``hypotheses.<name>``, those of each entry."""
    from logos_contract.handoff import HypothesisEntry, HypothesisSet

    return [*HypothesisSet.model_fields, *(f"hypotheses.{n}" for n in HypothesisEntry.model_fields)]


def test_every_field_of_the_set_has_a_boundary_and_every_function_resolves():
    from logos_hypothesis.review import SKEPTIC

    assert boundary_problems(rules.BOUNDARIES, set_fields(), [SKEPTIC]) == []


def test_a_field_without_a_boundary_is_found():
    from logos_hypothesis.review import SKEPTIC

    fields = set_fields()
    dropped = "hypotheses.confounders"
    kept = tuple(b for b in rules.BOUNDARIES if b.field != dropped)
    assert boundary_problems(kept, fields, [SKEPTIC]) == [f"no boundary for {dropped}"]


def test_a_function_that_does_not_resolve_is_found():
    from logos_hypothesis.review import SKEPTIC

    bad = rules.Boundary("hypotheses.origin", "check", "hypotheses:no_such_function")
    assert boundary_problems((*rules.BOUNDARIES, bad), set_fields(), [SKEPTIC]) == [
        "hypotheses.origin: check hypotheses:no_such_function does not resolve"
    ]


def test_a_judge_without_a_known_reviewer_category_is_found():
    from logos_hypothesis.review import SKEPTIC

    bad = rules.Boundary("hypotheses.origin", "judge", "the Skeptic: taste")
    assert boundary_problems((*rules.BOUNDARIES, bad), set_fields(), [SKEPTIC]) == [
        "hypotheses.origin: judge the Skeptic: taste names no reviewer category"
    ]


def test_a_boundary_on_a_field_the_object_lacks_is_found():
    from logos_hypothesis.review import SKEPTIC

    bad = rules.Boundary("old_field", "derive", "handoff:_entry")
    assert boundary_problems((*rules.BOUNDARIES, bad), set_fields(), [SKEPTIC]) == [
        "old_field: not a field of the object"
    ]


def test_the_prompt_leaves_the_covariates_to_code():
    prompt = _squash(SYSTEM_PROMPT)
    assert "names no covariates: code chooses them in the design stage" in prompt
    assert "Choose covariates by this principle" not in prompt


def test_the_prompt_names_one_strategy_for_missed_records():
    prompt = _squash(SYSTEM_PROMPT)
    assert "To reach records it says are missed, add a new term on a concept of a cell" in prompt
    assert "a new source" not in prompt
