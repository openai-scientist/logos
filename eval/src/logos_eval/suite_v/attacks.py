"""Every attack of the suite, in the order they print."""

from __future__ import annotations

from logos_eval.suite_v import execution, firewall, hypothesis, paper
from logos_eval.suite_v.model import Attack


def all_attacks() -> list[Attack]:
    return [*hypothesis.ATTACKS, *paper.ATTACKS, *execution.ATTACKS, *firewall.ATTACKS]
