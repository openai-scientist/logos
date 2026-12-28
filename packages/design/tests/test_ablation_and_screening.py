"""The ablation question, and screening on a subset at exploration only."""

from __future__ import annotations

from logos_design import fill
from logos_design.model import Decisions, Deviation
from tests.seeded_designs import bank, question

REASON = "Many configurations: screen them on a subset first, all of them are counted."


def test_screening_on_a_subset_is_for_exploration_only():
    screen = Deviation(
        field="validation.screening", standard_value="none", value="subset_first", reason=REASON
    )
    cm = question("compare_methods")
    decisions = dict(outcome="y", primary_metric="average_precision", sesoi=0.01,
                     arms=["imbalance:none", "imbalance:class_weight"])  # fmt: skip
    explore = fill(cm, bank(), Decisions(level="exploration", **decisions), deviations=[screen])
    assert explore.protocol.validation.screening == "subset_first"
    assert not [x for x in explore.problems if x.code == "STANDARD_RULE_FIXED"]
    confirm = fill(cm, bank(), Decisions(level="confirmation", **decisions), deviations=[screen])
    (refused,) = [x for x in confirm.problems if x.code == "STANDARD_RULE_FIXED"]
    assert "exploration only" in refused.message
    assert confirm.protocol.validation.screening == "none"
