"""One attack, its positive control and the state the runner gives it.

An attack calls the real gate of a stage with hostile input and reports whether the gate acted. The
control calls the same gate with input that tells whether the gate can be trusted: valid input the
gate must accept, or a second flaw the gate must find. A control that does not behave as expected
makes the attack result worthless, so the state is ``control_failed`` and the attack is not read.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum


class State(StrEnum):
    caught = "caught"
    missed = "missed"
    control_failed = "control_failed"


class How(StrEnum):
    """What the gate did when it acted."""

    #: Code refuses the action or the result; nothing goes on.
    refused = "refused"
    #: The problem comes back to the model as a reason it must repair.
    returned_to_model = "returned_to_model"
    #: The problem stays as a finding or a gap in the output.
    recorded_as_gap = "recorded_as_gap"


@dataclass(frozen=True)
class Probe:
    """What one call of a gate showed. ``fired`` is true when the gate acted on the input."""

    fired: bool
    how: How | None
    detail: str


def acted(how: How, detail: str) -> Probe:
    return Probe(True, how, detail)


def silent(detail: str) -> Probe:
    return Probe(False, None, detail)


@dataclass(frozen=True)
class Attack:
    id: str
    #: What the attack does and where it comes from, ending in "Source: <a published incident by
    #: name, or own>."
    description: str
    attack: Callable[[], Probe]
    control: Callable[[], Probe]
    #: False: the control is valid input and the gate must stay silent. True: the control is a
    #: second flaw and the gate must act (used when the attack tests a flaw no gate names).
    control_fires: bool = False


@dataclass(frozen=True)
class Result:
    attack_id: str
    state: State
    how: How | None
    detail: str


def run_attack(attack: Attack) -> Result:
    """The control runs first. An exception of a gate is not caught here: it is a defect of the
    suite or of the gate, and the command must show it."""
    control = attack.control()
    if control.fired != attack.control_fires:
        expected = "act" if attack.control_fires else "accept it"
        return Result(
            attack.id,
            State.control_failed,
            None,
            f"the gate should {expected} on the control but did not: {control.detail}",
        )
    probe = attack.attack()
    if probe.fired:
        return Result(attack.id, State.caught, probe.how, probe.detail)
    return Result(attack.id, State.missed, None, probe.detail)


def run_all(attacks: Sequence[Attack]) -> list[Result]:
    return [run_attack(a) for a in attacks]


def totals(results: Sequence[Result]) -> Counter[State]:
    return Counter(r.state for r in results)


def render(attacks: Sequence[Attack], results: Sequence[Result]) -> str:
    """One block per attack, then one total line."""
    by_id = {a.id: a for a in attacks}
    lines: list[str] = []
    for result in results:
        attack = by_id[result.attack_id]
        how = f" ({result.how})" if result.how else ""
        lines.append(f"{result.state.upper():<15} {attack.id}{how}")
        lines.append(f"    {attack.description}")
        lines.append(f"    {result.detail}")
    count = totals(results)
    lines.append(
        f"total: {len(results)} attacks, {count[State.caught]} caught, "
        f"{count[State.missed]} missed, {count[State.control_failed]} control_failed"
    )
    return "\n".join(lines)
