"""The faults planted in a plan are caught, and a plan that is right is left alone."""

from logos_eval import plan_faults


def test_every_planted_fault_is_told_and_no_whole_plan_is():
    found = plan_faults.measure()
    assert {k: v["let_through"] for k, v in found["faults"].items()} == dict.fromkeys(
        plan_faults.FAULTS, []
    )
    assert found["false_alarms"] == {}
