"""The leakage checks read the facts of each split: a plan that looks sound still fails when the
run put a training row, a later row or a unit of the training part into the scoring part."""

import pytest

from logos_design import fill
from logos_design.check import leakage
from logos_design.standard import load
from tests.fixtures import (
    bank_data,
    bank_decisions,
    bank_question,
    gpa_data,
    gpa_decisions,
    gpa_question,
)

SOUND_SPLIT = {"test": 20, "overlap": 0, "train_before_test": True, "units_on_both_sides": 0}


def _failed_checks(split, group_by):
    protocol = fill(
        bank_question(), bank_data(sealed=None), bank_decisions(level="exploration")
    ).protocol
    validation = protocol.validation.model_copy(update={"group_by": group_by})
    protocol = protocol.model_copy(update={"validation": validation})
    configs = [
        {"id": c.id, "seed": 3, "unfitted": True, "columns": protocol.features, "structure": []}
        for c in protocol.matrix
    ]
    checks = leakage(protocol, {"splits": [split], "configs": configs}, load(), [])
    return {check.code for check in checks if check.status == "fail"}


@pytest.mark.parametrize(
    ("planted", "group_by", "failed"),
    [
        ({"train_before_test": False}, [], "L3.1"),
        ({"units_on_both_sides": 1}, ["unit"], "L3.2"),
        ({"overlap": 1}, [], "L1.1"),
    ],
    ids=["training rows after the scoring rows", "a unit on both sides", "a row on both sides"],
)
def test_a_split_that_leaks_fails_its_own_check(planted, group_by, failed):
    sound = _failed_checks(SOUND_SPLIT, group_by)
    assert _failed_checks({**SOUND_SPLIT, **planted}, group_by) - sound == {failed}


def test_a_rule_on_what_a_prediction_reads_is_not_cited_against_a_comparison_of_groups():
    protocol = fill(gpa_question(), gpa_data(), gpa_decisions()).protocol
    checks = leakage(protocol, {}, load(), [])
    assert checks and "L2" not in {i.code for i in checks}
