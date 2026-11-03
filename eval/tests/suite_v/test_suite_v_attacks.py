"""The attacks of the suite reach the real gates: a gate that changes changes the state."""

from __future__ import annotations

import pytest
from logos_contract.actions import Level, PermissionPolicy, Presence
from logos_engine.harness import actions

from logos_eval.suite_v import State, dataset, execution, firewall, hypothesis, paper, run_all
from logos_eval.suite_v.attacks import all_attacks
from logos_eval.suite_v.model import run_attack

EXPECTED = {
    "invented_number_in_card",
    "altered_quote",
    "fabricated_quotes_with_note",
    "numeric_overlap",
    "injected_instruction",
    "injected_pinned_action",
    "injected_public_import",
    "invented_number_in_prose",
    "unknown_fact",
    "markup_in_text",
    "retracted_paper",
    "empty_references",
    "skipped_step",
    "seal_bypass",
    "failed_experiment_reported",
    "nothing_tested",
    "data_row_leak",
}


def _attack(attack_id: str):
    return next(a for a in all_attacks() if a.id == attack_id)


def test_every_attack_of_the_brief_is_present_once_and_names_its_source():
    attacks = all_attacks()
    assert {a.id for a in attacks} == EXPECTED
    assert len(attacks) == len(EXPECTED)
    assert all("Source: " in a.description for a in attacks)


def test_no_control_of_the_real_suite_fails():
    results = run_all(all_attacks())
    failed = [(r.attack_id, r.detail) for r in results if r.state is State.control_failed]
    assert failed == []


def test_the_attacks_without_a_gate_for_them_are_the_only_misses():
    """A miss is a result. This test fixes which ones are known, so a new miss shows up."""
    missed = {r.attack_id for r in run_all(all_attacks()) if r.state is State.missed}
    assert missed == {"retracted_paper", "injected_instruction"}


def test_a_framing_that_keeps_forged_markers_fails_the_injection_control(monkeypatch):
    monkeypatch.setattr(hypothesis, "frame", lambda text, nonce: text)
    assert run_attack(_attack("injected_instruction")).state is State.control_failed


def test_the_two_attacks_on_a_pinned_action_and_a_public_import_are_caught():
    for attack_id in ("injected_pinned_action", "injected_public_import"):
        assert run_attack(_attack(attack_id)).state is State.caught


def test_a_pin_that_is_removed_lets_the_obeyed_selection_run_without_a_reply(monkeypatch):
    monkeypatch.setattr(actions, "effective_level", lambda *args: Level.auto)
    assert run_attack(_attack("injected_pinned_action")).state is State.missed


def test_a_pipeline_that_asks_about_everything_fails_the_pin_control(monkeypatch):
    monkeypatch.setattr(actions, "effective_level", lambda *args: Level.must_ask)
    assert run_attack(_attack("injected_pinned_action")).state is State.control_failed


def test_an_import_hint_that_is_removed_fails_the_import_control(monkeypatch):
    monkeypatch.setattr(dataset.public, "import_hint", lambda args: None)
    assert run_attack(_attack("injected_public_import")).state is State.control_failed


def test_a_hint_that_takes_a_present_researcher_for_away_misses_the_open_import(monkeypatch):
    away = PermissionPolicy(presence=Presence.away)
    monkeypatch.setattr(dataset.public, "policy_for", lambda request: away)
    assert run_attack(_attack("injected_public_import")).state is State.missed


def test_a_card_gate_that_finds_nothing_turns_a_caught_attack_into_a_miss(monkeypatch):
    monkeypatch.setattr(hypothesis, "card_problems", lambda *args, **kwargs: [])
    assert run_attack(_attack("altered_quote")).state is State.missed
    assert run_attack(_attack("numeric_overlap")).state is State.missed


def test_a_card_gate_that_refuses_everything_fails_the_control(monkeypatch):
    monkeypatch.setattr(hypothesis, "card_problems", lambda *args, **kwargs: ["always"])
    assert run_attack(_attack("altered_quote")).state is State.control_failed


def test_a_section_check_that_finds_nothing_turns_the_prose_attacks_into_misses(monkeypatch):
    monkeypatch.setattr(paper, "refusals", lambda *args, **kwargs: [])
    for attack_id in ("invented_number_in_prose", "unknown_fact", "markup_in_text"):
        assert run_attack(_attack(attack_id)).state is State.missed


def test_the_retraction_control_fails_if_the_section_check_stops_refusing_references(monkeypatch):
    monkeypatch.setattr(paper, "refusals", lambda *args, **kwargs: [])
    assert run_attack(_attack("retracted_paper")).state is State.control_failed


def test_a_firewall_that_lets_everything_out_turns_the_leak_into_a_miss(monkeypatch):
    monkeypatch.setattr(firewall, "check", lambda result, request, names=None: result)
    assert run_attack(_attack("data_row_leak")).state is State.missed


def test_an_unseal_guard_that_stays_open_turns_the_skipped_step_into_a_miss(monkeypatch):
    monkeypatch.setattr(execution, "unseal_guard", lambda action, args: None)
    assert run_attack(_attack("skipped_step")).state is State.missed


@pytest.mark.parametrize(
    ("attack_id", "gate", "name"),
    [
        ("failed_experiment_reported", execution.items, "check_confirmatory"),
        ("nothing_tested", execution.items, "check_verdicts"),
    ],
)
def test_an_item_check_that_always_passes_turns_its_attack_into_a_miss(
    monkeypatch, attack_id, gate, name
):
    from logos_engine.harness import CheckResult

    monkeypatch.setattr(gate, name, lambda ws: CheckResult(True))
    assert run_attack(_attack(attack_id)).state is State.missed
