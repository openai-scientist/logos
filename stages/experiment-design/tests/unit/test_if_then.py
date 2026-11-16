"""The plan carries the if-then tree: one entry per signal that the execution stage measures, with
the threshold from the settings and a branch registered before the lock."""

from logos_contract.handoff import AnalysisPlan, BranchSignal, content_hash
from logos_engine.harness import Actor

from logos_experiment_design.if_then import DEFERRED, REGISTERED, build
from logos_experiment_design.plan import assemble
from logos_experiment_design.settings import ExperimentDesignSettings
from logos_experiment_design.workspace import limits_of


def by_signal(entries):
    return {entry["signal"]: entry for entry in entries}


def test_the_tree_has_a_branch_for_every_signal_with_its_status():
    found = by_signal(build(ExperimentDesignSettings()))
    assert set(found) == {s.value for s in BranchSignal}
    assert found["non_convergence"]["branch"] == "fallback_family"
    assert found["sparse_level"]["branch"] == "merge_levels" and found["sparse_level"]["rule"]
    assert found["row_count_drift"]["power_floor"] == ExperimentDesignSettings().min_power
    assert {s: e["status"] for s, e in found.items()} == {
        "non_convergence": REGISTERED,
        "sparse_level": REGISTERED,
        "non_linearity": DEFERRED,
        "row_count_drift": REGISTERED,
        "missing_data": DEFERRED,
        "linear_with_covariates": REGISTERED,
        "separation": REGISTERED,
    }
    assert all(e["reason"] for e in found.values() if e["status"] == DEFERRED)


def test_the_separation_rule_says_before_the_lock_which_rows_a_logistic_fit_leaves_out():
    rule = by_signal(build(ExperimentDesignSettings()))["separation"]["rule"]
    assert "leaves out the rows of each level of a categorical covariate" in rule
    assert "on the exploration and the confirmation rows alike" in rule
    assert "A level of the exposure is never left out" in rule
    # the merge stays the rule for a fit that still separates
    assert "When a fit still separates" in rule


def test_the_thresholds_come_from_the_settings():
    found = by_signal(
        build(
            ExperimentDesignSettings(
                branch_sparse_rows=25,
                branch_row_tolerance=0.3,
                branch_missing_share=0.4,
                min_power=0.9,
            )
        )
    )
    assert found["sparse_level"]["threshold"] == 25
    assert found["row_count_drift"]["threshold"] == 0.3
    assert found["row_count_drift"]["power_floor"] == 0.9
    assert found["missing_data"]["threshold"] == 0.4


def test_a_plan_carries_the_tree_before_the_lock_and_it_survives_its_json(fresh):
    _, ws = fresh
    plan = assemble(ws)
    assert by_signal(plan.if_then) == by_signal(build(limits_of(ws)))
    assert AnalysisPlan.model_validate(plan.model_dump(mode="json")).if_then == plan.if_then


def test_a_threshold_that_changes_changes_the_hash_of_the_plan(fresh):
    _, ws = fresh
    before = content_hash(assemble(ws))
    ws.put("limits", {**ws.get("limits"), "branch_sparse_rows": 40}, Actor.code)
    assert by_signal(assemble(ws).if_then)["sparse_level"]["threshold"] == 40
    assert content_hash(assemble(ws)) != before


def test_a_plan_without_a_tree_leaves_the_field_out():
    assert "if_then" not in AnalysisPlan(id="plan", version=1).model_dump(mode="json")
