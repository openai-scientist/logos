"""Calculator dispatch: only an enabled calculator computes."""

from logos_experiment_design.science.models import CalculationRequest
from logos_experiment_design.science.registry import calculate
from tests.support.calculations import request as legacy_request


def test_dispatches_enabled_calculator():
    result = calculate(
        CalculationRequest(
            calculator_id="a12",
            a12={
                "value": 0.5,
                "provenance": "assumption",
            },
        ),
        frozenset({"a12"}),
    )
    assert result.status == "computed" and result.normalized_inputs["d"] == 0


def test_disabled_calculator_returns_no_computation():
    result = calculate(legacy_request(), frozenset({"a12"}))
    assert result.status == "not_computed"
    assert result.power is None and result.required_n_per_arm is None
    assert result.reasons[0].startswith("calculator not enabled for profile")
