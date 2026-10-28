import json
from pathlib import Path

from logos_contract import AnalysisPlan, DatasetSnapshot
from logos_contract.artifacts import IndexedExperiment

from logos_execution.data.validation import validation_program

FIXTURES = Path(__file__).parents[4] / "eval" / "fixtures" / "so2025"
PLAN = AnalysisPlan.model_validate(
    json.loads((FIXTURES / "analysis_plan.json").read_text(encoding="utf-8"))
)
SNAPSHOT = DatasetSnapshot.model_validate(
    json.loads((FIXTURES / "dataset_snapshot.json").read_text(encoding="utf-8"))
)


def _main(hid: str) -> IndexedExperiment:
    found = next(h for h in PLAN.hypotheses if h["id"] == hid)
    return IndexedExperiment.model_validate(found["program"])


def test_h1_is_renamed_and_loses_its_unadjusted_covariates():
    main = _main("H1")
    found, notes = validation_program(main, PLAN.external_validation["H1"], SNAPSHOT)
    assert found.experiment_id == "H1-validation"
    assert found.exposure == ["WorkSetting"]
    assert found.population[0].variable == "WorkSetting"
    assert found.population[0].levels == main.population[0].levels
    assert found.outcome == ["JobSat_score"]
    assert found.transforms[0].variables == ["JobSat"]
    assert found.covariates == []
    assert found.rows == "all"
    assert found.reference_level == "In-person"
    assert any("RemoteWork is WorkSetting" in n for n in notes)
    assert any("dropped the covariates" in n for n in notes)


def test_h2_maps_the_variable_its_transform_reads():
    found, _ = validation_program(_main("H2"), PLAN.external_validation["H2"], SNAPSHOT)
    assert found.experiment_id == "H2-validation"
    assert found.outcome == ["Compensation"]
    assert found.transforms[0].variables == ["Compensation"]
    assert found.exposure == ["WorkSetting"]


def test_a_filter_only_column_maps_by_the_pair_and_the_note_records_it():
    main = _main("H1").model_dump(mode="json")
    population = [
        {**f, "levels": ["X  y"]} if f["variable"] == "DevType" else f for f in main["population"]
    ]
    wider = IndexedExperiment.model_validate({**main, "population": population})
    entry = dict(PLAN.external_validation["H1"])
    entry["column_map"] = {k: v for k, v in entry["column_map"].items() if k != "DevType"}
    found, notes = validation_program(wider, entry, SNAPSHOT)
    mapped = {f.variable: f.levels for f in found.population}
    assert "DevType" not in mapped
    assert mapped["Role"] == ["X y"]
    assert any("filter column DevType is Role" in n for n in notes)


def test_a_variable_that_cannot_be_mapped_gives_none_and_a_note():
    main = _main("H1")
    found, notes = validation_program(
        IndexedExperiment.model_validate(
            {**main.model_dump(mode="json"), "covariates": ["Unmapped"]}
        ),
        {**PLAN.external_validation["H1"], "unadjusted_for": []},
        SNAPSHOT,
    )
    assert found is None
    assert "Unmapped" in notes[-1]


def test_a_column_that_is_no_filter_is_not_mapped_by_a_pair():
    entry = {**PLAN.external_validation["H1"], "column_map": {"RemoteWork": "WorkSetting"}}
    found, notes = validation_program(_main("H1"), entry, SNAPSHOT)
    assert found is None
    assert "JobSat" in notes[-1]
