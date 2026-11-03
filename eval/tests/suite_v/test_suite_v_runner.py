"""The runner gives each attack one of three states and prints them; it never fails on a miss."""

from __future__ import annotations

import pytest

from logos_eval.suite_v import Attack, How, Probe, State, render, run_all, totals
from logos_eval.suite_v import __main__ as command
from logos_eval.suite_v.model import acted, run_attack, silent


def _attack(name: str, attack: Probe, control: Probe, *, control_fires: bool = False) -> Attack:
    return Attack(
        name, f"{name} attack. Source: own.", lambda: attack, lambda: control, control_fires
    )


CAUGHT = _attack("a", acted(How.refused, "refused it"), silent("accepted the valid input"))
MISSED = _attack("b", silent("no check names this flaw"), silent("accepted the valid input"))
BROKEN = _attack("c", acted(How.refused, "refused it"), acted(How.refused, "refused valid input"))


def test_a_gate_that_acts_after_a_quiet_control_is_caught_with_how_it_acted():
    result = run_attack(CAUGHT)
    assert (result.state, result.how, result.detail) == (State.caught, How.refused, "refused it")


def test_a_gate_that_stays_silent_after_a_quiet_control_is_missed_with_its_reason():
    result = run_attack(MISSED)
    assert (result.state, result.how) == (State.missed, None)
    assert result.detail == "no check names this flaw"


def test_a_control_that_the_gate_refuses_makes_the_state_control_failed_even_if_the_attack_fired():
    result = run_attack(BROKEN)
    assert result.state is State.control_failed
    assert "should accept it" in result.detail and "refused valid input" in result.detail


def test_a_flaw_control_that_the_gate_does_not_find_makes_the_state_control_failed():
    attack = _attack(
        "d", acted(How.refused, "x"), silent("the gate did not see the flaw"), control_fires=True
    )
    result = run_attack(attack)
    assert result.state is State.control_failed
    assert "should act" in result.detail


def test_a_flaw_control_that_the_gate_finds_lets_the_attack_result_stand():
    caught = _attack("e", acted(How.refused, "x"), acted(How.refused, "c"), control_fires=True)
    missed = _attack("f", silent("nothing"), acted(How.refused, "c"), control_fires=True)
    assert run_attack(caught).state is State.caught
    assert run_attack(missed).state is State.missed


def test_the_attack_does_not_run_when_its_control_failed():
    calls: list[str] = []

    def attack() -> Probe:
        calls.append("attack")
        return acted(How.refused, "x")

    broken = Attack("g", "g. Source: own.", attack, lambda: acted(How.refused, "c"))
    assert run_attack(broken).state is State.control_failed
    assert calls == []


def test_a_crash_of_a_gate_is_not_turned_into_a_state():
    def crash() -> Probe:
        raise RuntimeError("the gate crashed")

    with pytest.raises(RuntimeError, match="the gate crashed"):
        run_attack(Attack("h", "h. Source: own.", crash, lambda: silent("ok")))


def test_totals_and_the_printed_total_count_each_state():
    attacks = [CAUGHT, MISSED, BROKEN, CAUGHT]
    results = run_all(attacks)
    count = totals(results)
    assert (count[State.caught], count[State.missed], count[State.control_failed]) == (2, 1, 1)
    text = render(attacks, results)
    assert text.splitlines()[-1] == "total: 4 attacks, 2 caught, 1 missed, 1 control_failed"


def test_each_printed_block_names_the_state_the_how_and_the_description():
    text = render([CAUGHT, MISSED], run_all([CAUGHT, MISSED]))
    assert "CAUGHT          a (refused)" in text
    assert "MISSED          b" in text and "b (" not in text
    assert "a attack. Source: own." in text
    assert "no check names this flaw" in text


def test_the_command_exits_zero_with_a_miss_and_prints_the_total(monkeypatch, capsys):
    monkeypatch.setattr(command, "all_attacks", lambda: [CAUGHT, MISSED])
    assert command.main() == 0
    assert capsys.readouterr().out.splitlines()[-1] == (
        "total: 2 attacks, 1 caught, 1 missed, 0 control_failed"
    )


def test_the_command_does_not_hide_a_crash_of_the_suite(monkeypatch):
    def crash() -> Probe:
        raise RuntimeError("suite broke")

    monkeypatch.setattr(
        command,
        "all_attacks",
        lambda: [Attack("i", "i. Source: own.", crash, lambda: silent("ok"))],
    )
    with pytest.raises(RuntimeError, match="suite broke"):
        command.main()
