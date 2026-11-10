"""Every outcome a stage declares groups at least two of its contract items under one goal, and
every item names only a declared outcome."""

import pytest
from logos_dataset import engine as dataset
from logos_execution import items as execution
from logos_experiment_design import items as experiment_design
from logos_hypothesis import engine as hypothesis

from logos_engine.harness.spec import outcome_problems

STAGES = {
    "dataset": (dataset.CONTRACT, dataset.OUTCOMES),
    "hypothesis": (hypothesis.CONTRACT, hypothesis.OUTCOMES),
    "experiment_design": (experiment_design.CONTRACT, experiment_design.OUTCOMES),
    # before the unseal everything is code or a fixed order
    "execution": (execution.CONTRACT, ()),
}


@pytest.mark.parametrize("stage", sorted(STAGES))
def test_the_outcomes_of_each_stage_are_well_formed(stage):
    contract, outcomes = STAGES[stage]
    assert outcome_problems(contract, outcomes) == []


def test_the_execution_contract_has_no_outcome():
    assert not any(item.outcome for item in execution.CONTRACT)


def test_the_groups_of_the_stages():
    groups = {
        o.key: [item.key for item in contract if item.outcome == o.key]
        for contract, outcomes in STAGES.values()
        for o in outcomes
    }
    assert groups == {
        "meaning": ["table_model", "profile_quality", "dictionary", "question_map"],
        "validity": ["cleaning_recipe", "data_checks"],
        "evidence_review": [
            "protocol",
            "search_log",
            "stopping",
            "screening",
            "cards",
            "appraisal",
            "evidence_map",
        ],
        "estimand": ["estimands", "protocols", "adjustment"],
        "analysis": [
            "programs",
            "unit_breaks",
            "decision_rules",
            "robustness",
            "design_diagnosis",
            "forecasts",
        ],
    }
