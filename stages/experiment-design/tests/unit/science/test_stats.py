"""References: uv run --with statsmodels tests/fixtures/stats_reference.py.

The generator never imports production code.
"""

import json
from pathlib import Path

import pytest

from logos_experiment_design.science.models import CalculationRequest
from logos_experiment_design.science.registry import CALCULATORS

REFERENCE = json.loads(Path("tests/fixtures/stats_reference.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", REFERENCE["cases"], ids=lambda case: case["name"])
def test_independent_reference(case):
    request = CalculationRequest.model_validate(case["request"])
    original = request.model_dump_json()
    result = CALCULATORS[request.calculator_id](request)
    assert result.status == "computed", result.reasons
    for key, value in case.get("expected", {}).items():
        assert getattr(result, key) == pytest.approx(value, abs=case.get("tolerance", 1e-9))
    for key, value in case.get("normalized", {}).items():
        assert result.normalized_inputs[key] == pytest.approx(value, abs=1e-12)
    if "monte_carlo_power" in case:
        assert case["monte_carlo_power"] == pytest.approx(0.8, abs=0.02)
        assert any("normal" in assumption.casefold() for assumption in result.assumptions)
    assert request.model_dump_json() == original
    assert CALCULATORS[request.calculator_id](request).id == result.id
