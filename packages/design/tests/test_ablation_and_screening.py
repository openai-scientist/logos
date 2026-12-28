"""The ablation question, and screening on a subset at exploration only."""

from __future__ import annotations

from logos_design import fill
from logos_design.model import Decisions, Deviation
from logos_design.runfn import configs, tuned
from logos_design.standard import CURRENT
from tests.seeded_designs import bank, question

REASON = "Many configurations: screen them on a subset first, all of them are counted."


def _ablation(**kw):
    base = dict(
        level="exploration",
        outcome="y",
        primary_metric="average_precision",
        sesoi=0.01,
        arms=["ablation:class_weight", "ablation:tuning"],
    )
    base.update(kw)
    return Decisions(**base)


def test_an_ablation_removes_each_component_from_the_full_pipeline():
    filled = fill(question("ablation"), bank(constraints=[]), _ablation())
    p = filled.protocol
    assert [x.code for x in filled.problems if x.blocking] == []
    assert p.standard == CURRENT
    full, *without = p.matrix
    assert full.role == "baseline" and {"class_weight", "search"} <= set(full.steps)
    assert [c.arm for c in without] == ["ablation:class_weight", "ablation:tuning"]
    assert "class_weight" not in without[0].steps and "search" in without[0].steps
    assert "search" not in without[1].steps
    assert p.analysis.comparisons == 2
    assert p.validation.tuning == "per_arm" and "ablation:tuning" in p.validation.learned_in_fold
    built = configs(p)
    assert built["C1"]["tuned"] and built["C2"]["tuned"] and not built["C3"]["tuned"]
    assert tuned(p, p.matrix[2]) is False
    assert "full pipeline" in p.analysis.rule.text


def test_an_ablation_component_needs_its_outcome_kind():
    data = bank(constraints=[], outcome_kind="continuous", positive_class=None)
    filled = fill(question("ablation"), data, _ablation(primary_metric="mae"))
    assert any(
        x.code == "CHOICE_NOT_ALLOWED" and "Class weights" in x.message for x in filled.problems
    )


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


def test_a_component_named_alone_is_the_same_as_with_its_kind():
    filled = fill(question("ablation"), bank(constraints=[]), _ablation(arms=["class_weight"]))
    assert [c.arm for c in filled.protocol.matrix[1:]] == ["ablation:class_weight"]
