"""The rehearsal with a scrambled exposure and the two tiers of the lock."""

import dataclasses
import types

import pandas as pd
import pytest
from logos_engine.harness import Actor

from logos_experiment_design import tiered_lock
from logos_experiment_design.science import rehearsal as science
from logos_experiment_design.workspace import mapping, put
from tests.support import world


@pytest.fixture
def diagnosed(tmp_path):
    """A plan with every program diagnosed on its twin, nothing locked."""
    ctx, ws = world.world(tmp_path)
    world.fill(ctx, ws, until="covariate_lock")
    return ws


def locked_once(ws):
    assert isinstance(tiered_lock.lock_covariates(ws), dict)
    return ws


def test_the_rehearsal_runs_the_set_number_of_times_and_gives_no_estimate(diagnosed):
    ws = locked_once(diagnosed)
    found = tiered_lock.rehearse(ws, "H1")
    assert isinstance(found, dict), found
    assert found["permutations"] == 20 and found["ran"] + found["failed"] == 20
    assert found["ran"] > 0
    for key in ("estimate", "value", "ci_low", "ci_high", "p_value", "theta"):
        assert key not in found  # nothing of the relation of the plan leaves it
    assert mapping(ws, tiered_lock.REHEARSALS)["H1"]["permutations"] == 20


def test_the_setting_changes_the_number_of_runs(tmp_path):
    ctx, ws = world.world(tmp_path, settings={"rehearsal_permutations": 7})
    world.fill(ctx, ws, until="covariate_lock")
    locked_once(ws)
    found = tiered_lock.rehearse(ws, "H1")
    assert found["permutations"] == 7 and found["ran"] + found["failed"] == 7


def test_the_rehearsal_cannot_run_before_the_covariate_set_is_locked(diagnosed):
    assert tiered_lock.rehearse(diagnosed, "H1") == tiered_lock.TIER_ONE_FIRST
    assert mapping(diagnosed, tiered_lock.REHEARSALS) == {}


def test_the_model_form_is_refused_before_the_covariate_set_is_locked(diagnosed):
    ws = diagnosed
    family = mapping(ws, "programs")["H1"]["family"]
    assert tiered_lock.choose_model_form(ws, "H1", family) == tiered_lock.TIER_ONE_FIRST
    assert mapping(ws, tiered_lock.MODEL_FORM) == {}
    # a plan that carries a model form with no covariate lock is a problem the lock refuses
    put(ws, tiered_lock.MODEL_FORM, {"H1": {"family": family}}, Actor.code)
    assert tiered_lock.TIER_ONE_FIRST in tiered_lock.problems(ws)


def test_the_model_form_is_chosen_after_tier_one_and_a_rehearsal(diagnosed):
    ws = locked_once(diagnosed)
    family = mapping(ws, "programs")["H1"]["family"]
    assert "rehearse" in tiered_lock.choose_model_form(ws, "H1", family)  # no rehearsal yet
    assert isinstance(tiered_lock.rehearse(ws, "H1"), dict)
    menu = tiered_lock.model_form_menu(ws, "H1")
    assert family in menu
    assert "not on the menu" in tiered_lock.choose_model_form(ws, "H1", "pearson_no_such_family")
    assert tiered_lock.choose_model_form(ws, "H1", family) is None
    assert mapping(ws, tiered_lock.MODEL_FORM)["H1"] == {"family": family}
    assert tiered_lock.problems(ws) == []


def test_a_covariate_set_that_changes_after_tier_one_is_a_problem(diagnosed):
    ws = locked_once(diagnosed)
    assert tiered_lock.problems(ws) == []  # positive control: the locked plan is clean
    program = mapping(ws, "programs")["H1"]
    changed = {**program, "covariates": [*program["covariates"], "NoSuchColumn"]}
    put(ws, "programs", {**mapping(ws, "programs"), "H1": changed}, Actor.code)
    found = tiered_lock.problems(ws)
    assert found and "covariates changed" in found[0]
    assert "covariates changed" in tiered_lock.choose_model_form(ws, "H1", program["family"])


@dataclasses.dataclass
class Twin:
    row: types.SimpleNamespace
    frame: pd.DataFrame


def program_double(monkeypatch, result):
    monkeypatch.setattr(science, "estimate_program", lambda analysis: result)
    twin = Twin(
        types.SimpleNamespace(exposure=["x"]), pd.DataFrame({"x": range(30), "y": range(30)})
    )
    monkeypatch.setattr(science, "prepare", lambda *args: twin)


def run(**changes):
    args = {"program": None, "card": None, "draw": lambda n, s: None, "n": 30}
    args |= {"permutations": 20, "alpha": 0.05, "seed": 1} | changes
    return science.rehearse(**args)


def test_a_test_that_rejects_under_no_relation_is_a_misfit(monkeypatch):
    program_double(monkeypatch, types.SimpleNamespace(p_value=0.001))
    found = run()
    assert found["rejections"] == 20 and any("more often" in m for m in found["misfit"])


def test_a_test_that_rejects_at_its_level_is_not_a_misfit(monkeypatch):
    program_double(monkeypatch, types.SimpleNamespace(p_value=0.5))
    found = run()
    assert found["rejections"] == 0 and found["misfit"] == []


def test_runs_that_do_not_compute_are_counted_and_listed(monkeypatch):
    program_double(monkeypatch, "design_invalid")
    found = run(permutations=5)
    assert found["ran"] == 0 and found["failed"] == 5
    assert found["failures"] == ["design_invalid"] and found["misfit"]


def test_a_stratum_column_that_the_twin_lacks_is_refused(monkeypatch):
    program_double(monkeypatch, types.SimpleNamespace(p_value=0.5))
    with pytest.raises(science.DiagnosisError, match="Missing"):
        run(within=["Missing"])
