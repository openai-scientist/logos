"""Every attack of the suite, in the order they print."""

from __future__ import annotations

from logos_eval.suite_v import dataset, execution, firewall, hypothesis
from logos_eval.suite_v.model import Attack


def all_attacks() -> list[Attack]:
    return [
        *dataset.ATTACKS,
        *hypothesis.ATTACKS,
        *execution.ATTACKS,
        *firewall.ATTACKS,
    ]
