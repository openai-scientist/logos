"""The Platform refuses a hand-over unless the next engine accepts the previous primary artifact."""

from logos_contract import EXPERIMENT_DESIGN_EXP_PLAN

from logos_execution.engine import build_spec


def test_the_engine_accepts_the_primary_artifact_of_the_design_stage():
    assert EXPERIMENT_DESIGN_EXP_PLAN in build_spec().input_schemas
