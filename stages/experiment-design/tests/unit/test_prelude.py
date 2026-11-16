import copy

import pytest
from logos_contract.handoff import HypothesisSet
from logos_engine import StepError

from logos_experiment_design import names
from logos_experiment_design.prelude import _hypothesis
from logos_experiment_design.workspace import limits_of
from tests.support import world


def test_the_prelude_writes_the_objects_the_checks_read(fresh):
    _, ws = fresh
    hypotheses = ws.get("hypotheses")
    assert [h["id"] for h in hypotheses] == ["H1", "H2", "H3"]
    assert hypotheses[0]["primary"] and hypotheses[0]["exposure"] == ["RemoteWork"]
    assert hypotheses[0]["outcome"] == ["JobSat"] and hypotheses[0]["prediction"] == "> 0"
    assert set(ws.get("families")) == {"H1", "H2", "H3"}
    assert "linear_regression" in ws.get("families")["H1"]
    assert [s["id"] for s in ws.get("validation_sources")] == ["validation"]
    assert [r["column"] for r in ws.get("plan_requirements")] == ["ConvertedCompYearly"]
    split = ws.get("split")
    assert split["kind"] == "two_way" and split["sizes"]["confirmation"] == 2400
    assert limits_of(ws).min_cell == 5
    inputs = ws.get("inputs")
    assert inputs["snapshot"]["id"] == "dataset-snapshot" and len(inputs["set"]["hash"]) == 64


def test_a_hypothesis_with_an_id_keeps_it_and_one_without_is_numbered_by_position(tmp_path):
    body = world.set_dict()
    for entry, hid in zip(body["hypotheses"], ("H1", "H2", "H4"), strict=True):
        entry["id"] = hid
    _, ws = world.world(tmp_path, hypothesis_set=body)
    assert [h["id"] for h in ws.get("hypotheses")] == ["H1", "H2", "H4"]
    assert set(ws.get("families")) == {"H1", "H2", "H4"}


def _entry() -> dict:
    body = world.set_dict()
    return HypothesisSet.model_validate(body).hypotheses[0].model_dump(mode="json")


def test_a_hypothesis_keeps_its_inquiry_and_exploration_trace_when_the_entry_has_them():
    inquiry = {
        "rivals": [
            {
                "kind": "confounder",
                "columns": ["Age"],
                "statement": "Age may influence both.",
                "distinguishable": True,
                "distinguishing_note": "adjusting for Age tells it apart",
            }
        ],
        "stakes": {"confirmation_rows": 2400, "mde": 0.05},
    }
    exploration = {"op": "exposure_scan", "part": "exploration", "scan_id": "scan-1", "rows": 900}
    kept = _hypothesis(1, {**_entry(), "inquiry": inquiry, "exploration": exploration})
    assert kept["inquiry"] == inquiry and kept["exploration"] == exploration


def test_a_hypothesis_without_an_inquiry_or_trace_gets_neither_key():
    kept = _hypothesis(1, {**_entry(), "inquiry": None, "exploration": {}})
    assert "inquiry" not in kept and "exploration" not in kept
    assert "inquiry" not in _hypothesis(1, _entry())


def test_the_families_follow_the_measurement_level_of_the_outcome(tmp_path):
    _, ws = world.world(tmp_path, measures={"JobSat": "ordinal"})
    families = ws.get("families")["H1"]
    assert "ordinal_regression" in families and "linear_regression" not in families


def test_a_run_without_the_snapshot_is_refused(tmp_path):
    ctx, ws = world.world(tmp_path)
    ctx.inputs = [i for i in ctx.inputs if i.ref.schema_id == names.HYPOTHESIS_SET]
    with pytest.raises(StepError) as raised:
        from logos_experiment_design.prelude import prelude_inputs

        prelude_inputs(ctx, ws)
    assert raised.value.code == "INVALID_PARAMS" and "dataset snapshot" in str(raised.value)


def test_a_hypothesis_without_an_exposure_is_refused(tmp_path):
    body = world.set_dict()
    body["hypotheses"][1] = {**copy.deepcopy(body["hypotheses"][1]), "exposure": []}
    with pytest.raises(StepError) as raised:
        world.world(tmp_path, hypothesis_set=body)
    assert "H2 names no exposure" in str(raised.value)


def test_a_variable_the_dictionary_lacks_is_refused(tmp_path):
    snapshot = world.snapshot_dict()
    snapshot["dictionary"] = [r for r in snapshot["dictionary"] if r["column"] != "Age"]
    with pytest.raises(StepError) as raised:
        world.world(tmp_path, snapshot=snapshot)
    assert "Age" in str(raised.value)


def test_the_measures_name_the_families_and_the_transform_a_rated_outcome_needs(tmp_path):
    _, ws = world.world(tmp_path, measures={"JobSat": "ordinal"})
    measures = ws.get("measures")["H1"]
    assert {
        "family": "ordinal_regression",
        "adjusts_for_covariates": True,
        "outcome_transform": None,
    } in measures["log_odds_ratio"]
    assert {
        "family": "linear_regression",
        "adjusts_for_covariates": True,
        "outcome_transform": "scale_mean",
    } in measures["linear_coefficient"]


def test_the_model_reads_the_rows_of_the_hypotheses_variables_and_every_other_name(fresh):
    _, ws = fresh
    shown = ws.get("hypothesis_variables")
    named = {r["column"] for r in shown["rows"]}
    assert {"RemoteWork", "JobSat", "WorkExp"} <= named
    every = {r["column"] for r in ws.get("variables")}
    assert named | set(shown["other_columns"]) == every and not named & set(shown["other_columns"])


def test_the_contribution_type_and_the_prior_art_reach_the_plan_hypothesis_when_present(tmp_path):
    from logos_experiment_design.plan import _hypothesis

    summary = {
        "studies": 2,
        "population_differs": 1,
        "measures": ["correlation"],
        "designs": ["cohort"],
    }
    body = world.set_dict()
    body["hypotheses"][0] = {**body["hypotheses"][0], "prior_art_summary": summary}
    _, ws = world.world(tmp_path, hypothesis_set=body)
    first, second = ws.get("hypotheses")[:2]
    assert first["prior_art_summary"] == summary and "prior_art_summary" not in second
    shown, other = _hypothesis(ws, first), _hypothesis(ws, second)
    assert shown["prior_art_summary"] == summary
    assert shown["contribution_type"] == first["contribution_type"]
    assert "prior_art_summary" not in other and other["contribution_type"]


def test_a_snapshot_with_an_empty_split_goes_through_the_prelude_as_a_run_with_no_split(tmp_path):
    """The hypothesis stage hands on a snapshot whose dataset stage stated no split. The design
    stage reads it as a table with only a confirmation part: it reads every row, no part is set
    aside, and the prelude fails on nothing."""
    from logos_experiment_design.workspace import split_kind

    snapshot = world.snapshot_dict()
    snapshot["split"] = {}
    _, ws = world.world(tmp_path, snapshot=snapshot)
    assert split_kind(ws) == "none"
    split = ws.get("split")
    assert split["fractions"] is None and split["mask_digest"] is None
    assert [h["id"] for h in ws.get("hypotheses")] == ["H1", "H2", "H3"]
