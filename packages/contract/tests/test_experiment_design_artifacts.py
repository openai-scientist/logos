import pytest
from pydantic import ValidationError

from logos_contract import CONTRACT_VERSION
from logos_contract.artifacts import (
    EXPERIMENT_DESIGN_EXPERIMENT_INDEX,
    AnalysisFamily,
    ExperimentIndex,
    IndexedExperiment,
    Transform,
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


def test_schema_id_and_version():
    assert EXPERIMENT_DESIGN_EXPERIMENT_INDEX == "experiment_design.experiment_index/v2"
    assert CONTRACT_VERSION == "5.1.0"


def test_index_rejects_unknown_family_and_fourth_fallback():
    with pytest.raises(ValidationError):
        IndexedExperiment(**ROW, family="t_test")
    fallback = {"when": "expected_cell_below_5", "use": "fisher_exact"}
    assert IndexedExperiment(**ROW, family="chi_square", fallbacks=[fallback] * 3)
    with pytest.raises(ValidationError):
        IndexedExperiment(**ROW, family="chi_square", fallbacks=[fallback] * 4)


def test_family_list_is_the_registry_list():
    assert len(AnalysisFamily) == 14


def test_row_defaults_and_bounds():
    row = IndexedExperiment(**ROW)
    assert (row.alpha, row.missing_data, row.transforms, row.role) == (
        0.05,
        "complete_case",
        [],
        None,
    )
    assert (row.sesoi, row.sesoi_source) == (None, None)
    for bad in ({"alpha": 0}, {"alpha": 1}, {"sesoi": 0}, {"missing_data": "impute"}, {"extra": 1}):
        with pytest.raises(ValidationError):
            IndexedExperiment(**ROW, **bad)
    with pytest.raises(ValidationError):
        Transform(kind="reverse", variables=[])


def test_index_is_read_by_alias_and_needs_an_experiment():
    doc = {"schema": EXPERIMENT_DESIGN_EXPERIMENT_INDEX, "plan_sha256": "x", "experiments": [ROW]}
    index = ExperimentIndex.model_validate(doc)
    assert index.model_dump(by_alias=True)["schema"] == EXPERIMENT_DESIGN_EXPERIMENT_INDEX
    with pytest.raises(ValidationError):
        ExperimentIndex.model_validate(doc | {"experiments": []})
    with pytest.raises(ValidationError):
        ExperimentIndex.model_validate(doc | {"schema": "experiment_design.experiment_index/v1"})
