"""The Platform refuses a hand-over unless the next engine accepts the previous primary artifact."""

from logos_contract import HYPOTHESIS_HYPOTHESES

from logos_experiment_design.engine import harness_spec


def test_the_engine_accepts_the_primary_artifact_of_the_hypothesis_stage():
    assert HYPOTHESIS_HYPOTHESES in harness_spec().input_schemas


def test_experiment_design_asks_no_stage_question():
    assert harness_spec().stage_review is False
