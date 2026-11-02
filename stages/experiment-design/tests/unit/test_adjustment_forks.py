import copy

from logos_contract.artifacts import IndexedExperiment
from logos_contract.handoff import content_hash
from logos_engine.harness import Actor

from logos_experiment_design import adjustment, plan, programs
from logos_experiment_design.report.render import render_preregistration, render_sap
from logos_experiment_design.workspace import mapping, put
from tests.support import world


def _forks(ws, hid):
    return {f["name"]: f for f in plan.assemble(ws).robustness[hid]["forks"]}


def test_an_adjusting_family_holds_both_comparison_forks_with_their_covariates(planned):
    _, ws = planned
    forks = _forks(ws, "H1")
    assert set(forks) >= {adjustment.NO_ADJUSTMENT, adjustment.WIDE_ADJUSTMENT}
    none, wide = forks["no_adjustment"], forks["wide_adjustment"]
    assert none["program"]["covariates"] == []
    assert none["program"]["family"] == "linear_regression"
    main = mapping(ws, "programs")["H1"]["covariates"]
    covariates = wide["program"]["covariates"]
    assert covariates[: len(main)] == main
    # the exposure, every outcome of the plan, and the dictionary's other columns
    assert {"RemoteWork", "JobSat", "ConvertedCompYearly"}.isdisjoint(covariates)
    assert {"WorkExp", "OrgSize", "Age", "EdLevel", "Country", "AISelect"} <= set(covariates)
    assert none["comparison"] == wide["comparison"] == adjustment.COMPARISON_KIND
    assert none["program"]["experiment_id"] != wide["program"]["experiment_id"]


def test_the_agents_own_forks_stay_and_the_floor_counts_only_them(planned):
    _, ws = planned
    own = [f["name"] for f in mapping(ws, "robustness")["H1"]["forks"]]
    shown = _forks(ws, "H1")
    assert all(name in shown for name in own)
    assert not any(shown[name].get("comparison") for name in own)
    assert [f["name"] for f in mapping(ws, "robustness")["H1"]["forks"]] == own


def test_a_family_without_covariates_gets_no_comparison_fork(planned):
    _, ws = planned
    for hid in ("H2", "H3"):
        assert not any(f.get("comparison") for f in _forks(ws, hid).values())


def _own_world(tmp_path):
    ctx, ws = world.world(tmp_path)
    world.fill(ctx, ws, until="lock")
    return ws


def _with_programs(ws, **changes):
    stored = copy.deepcopy(mapping(ws, "programs"))
    stored["H1"].update(changes)
    put(ws, "programs", stored, Actor.code)


def test_a_program_without_covariates_gets_only_the_wide_fork(tmp_path):
    ws = _own_world(tmp_path)
    _with_programs(ws, covariates=[])
    assert [f["name"] for f in adjustment.comparison_forks(ws, "H1")] == ["wide_adjustment"]


def test_a_program_that_already_has_the_wide_set_gets_only_the_other_fork(tmp_path):
    ws = _own_world(tmp_path)
    wide = adjustment.wide_set(ws, mapping(ws, "programs")["H1"])
    _with_programs(ws, covariates=wide)
    assert [f["name"] for f in adjustment.comparison_forks(ws, "H1")] == ["no_adjustment"]


def test_a_column_after_the_outcome_an_identifier_and_a_date_are_not_in_the_wide_set(tmp_path):
    ws = _own_world(tmp_path)
    _with_programs(ws, covariates=[])
    rows = copy.deepcopy(ws.get("variables"))
    for row in rows:
        row.update(
            {
                "Age": {"time_axis": "after"},
                "OrgSize": {"role": "key"},
                "EdLevel": {"type": "date"},
            }.get(row["column"], {})
        )
    put(ws, "variables", rows, Actor.code)
    wide = adjustment.wide_set(ws, mapping(ws, "programs")["H1"])
    assert {"Age", "OrgSize", "EdLevel"}.isdisjoint(wide) and "AISelect" in wide


def test_a_near_copy_of_an_outcome_is_not_in_the_wide_set_and_another_column_is(tmp_path):
    ws = _own_world(tmp_path)
    _with_programs(ws, covariates=[])
    before = adjustment.wide_set(ws, mapping(ws, "programs")["H1"])
    assert {"WorkExp", "Age"} <= set(before)
    snapshot = copy.deepcopy(ws.get("snapshot"))
    profile = snapshot.setdefault("profile", {})
    profile["anomalies"] = [
        *profile.get("anomalies", []),
        {"id": "near_copy:JobSat+WorkExp", "kind": "near_copy", "columns": ["JobSat", "WorkExp"]},
    ]
    put(ws, "snapshot", snapshot, Actor.code)
    wide = adjustment.wide_set(ws, mapping(ws, "programs")["H1"])
    assert "WorkExp" not in wide and "Age" in wide
    assert set(before) - set(wide) == {"WorkExp"}


def test_the_plan_hash_and_the_lock_cover_the_comparison_forks(planned):
    _, ws = planned
    full = plan.assemble(ws)
    without = full.model_copy(deep=True)
    without.robustness["H1"]["forks"] = [
        f for f in without.robustness["H1"]["forks"] if not f.get("comparison")
    ]
    assert content_hash(full) != content_hash(without)
    shas = {
        programs.sha(IndexedExperiment.model_validate(f["program"]))
        for f in full.robustness["H1"]["forks"]
        if f.get("comparison")
    }
    assert shas <= set(plan.program_hashes(ws))


def test_the_sap_and_the_preregistration_state_that_a_wide_set_is_a_comparison(planned):
    _, ws = planned
    for text in (render_sap(plan.assemble(ws)), render_preregistration(plan.assemble(ws))):
        assert "wide_adjustment" in text
        assert "only a comparison and may hold a mediator or a collider" in text


def test_the_comparison_forks_stay_out_of_the_design_diagnosis(planned):
    _, ws = planned
    compiled = mapping(ws, "compile_status")["H1"]["forks"]
    assert not {"no_adjustment", "wide_adjustment"} & set(compiled)
