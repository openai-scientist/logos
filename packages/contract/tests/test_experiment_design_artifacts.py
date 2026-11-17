import pytest
from pydantic import ValidationError

from logos_contract.artifacts import (
    EXPERIMENT_DESIGN_EXPERIMENT_INDEX,
    ExperimentIndex,
)

ROW = dict(
    experiment_id="E1",
    type="analysis",
    hypothesis_ids=["H1"],
    datasets=["D1"],
    baselines=[],
    metrics=[],
    controls=[],
    plan_section="## Experiment E1",
)


def test_index_is_read_by_alias_and_needs_an_experiment():
    doc = {"schema": EXPERIMENT_DESIGN_EXPERIMENT_INDEX, "plan_sha256": "x", "experiments": [ROW]}
    index = ExperimentIndex.model_validate(doc)
    assert index.model_dump(by_alias=True)["schema"] == EXPERIMENT_DESIGN_EXPERIMENT_INDEX
    with pytest.raises(ValidationError):
        ExperimentIndex.model_validate(doc | {"experiments": []})
    with pytest.raises(ValidationError):
        ExperimentIndex.model_validate(doc | {"schema": "experiment_design.experiment_index/v1"})
