"""Only this stage sends a blocking finding back to the agent before it asks to lock the plan."""

from logos_experiment_design.engine import harness_spec


def test_the_lock_is_reviewed_and_a_blocking_finding_goes_back_to_the_agent_first():
    spec = harness_spec()
    assert spec.repair_before_ask is True
    assert spec.reviewed_actions
