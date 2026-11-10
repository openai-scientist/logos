import hashlib
import json

from logos_contract.artifacts import ExperimentIndex
from logos_contract.handoff import AnalysisPlan, Lock, content_hash

from logos_experiment_design import handoff, items
from logos_experiment_design.plan import assemble
from logos_experiment_design.report.render import render_preregistration, render_sap
from tests.support import world


def test_an_incomplete_plan_renders_and_publishes_with_gaps(fresh):
    _, ws = fresh
    assert render_sap(assemble(ws)).startswith("#")
    assert handoff.build_exp_plan(ws) == handoff.build_sap(ws)
    assert handoff.build_preregistration(ws)
    assert handoff.build_experiment_index(ws) is None
    assert handoff.build_lock(ws) is None
    assert handoff.build_rehearsal(ws)["label"] == "rehearsal on the twin"
    assert handoff.build_release_log(ws) == []


def test_the_plan_pins_both_inputs(planned):
    _, ws = planned
    plan = handoff.build_analysis_plan(ws)
    assert set(plan.pinned) == {"dataset-snapshot", "so2025-hypothesis-set"}
    assert all(len(v) == 64 for v in plan.pinned.values())
    assert [h["id"] for h in plan.hypotheses] == ["H1", "H2", "H3"]
    assert plan.family_structure["primary"] == "H1"
    assert plan.hypotheses[0]["program"]["sesoi"] == 0.5
    assert set(plan.design_diagnosis["hypotheses"]) == {"H1", "H2", "H3"}
    assert set(plan.external_validation) == {"H1", "H2", "H3"}


def test_the_renders_are_identical_and_the_index_names_the_plan_bytes(planned):
    _, ws = planned
    first, second = handoff.build_exp_plan(ws), handoff.build_exp_plan(ws)
    assert first == second == render_sap(assemble(ws))
    index = ExperimentIndex.model_validate(handoff.build_experiment_index(ws))
    assert index.plan_sha256 == hashlib.sha256(first.encode("utf-8")).hexdigest()
    assert [e.experiment_id for e in index.experiments] == ["H1-main", "H2-main", "H3-main"]
    assert render_preregistration(assemble(ws)) == handoff.build_preregistration(ws)


def test_the_published_plan_serialises_to_json(planned):
    _, ws = planned
    json.dumps(handoff.build_design_diagnosis(ws))
    json.dumps(handoff.build_release_log(ws))
    assert handoff.build_lock(ws) is None  # nothing is locked yet


def test_the_lock_pins_the_plan_the_programs_and_the_goldens(locked):
    _, ws = locked
    lock = handoff.build_lock(ws)
    assert isinstance(lock, Lock) and lock.locked_by == "researcher"
    plan = assemble(ws)
    assert lock.spec_hash == content_hash(plan) and isinstance(plan, AnalysisPlan)
    assert lock.snapshot_version == 1 and lock.split_digest == "e" * 64
    assert len({lock.program_hash, lock.golden_outputs_hash}) == 2
    assert items.check_lock(ws).ok
    assert all(items.CONTRACT[i].check(ws).ok for i in range(len(items.CONTRACT)))


def test_the_split_digest_is_none_without_a_split(tmp_path):
    ctx, ws = world.world(tmp_path, split_kind="none")
    from logos_experiment_design.plan import lock_for

    assert lock_for(ws, assemble(ws), "researcher", "2026-10-27T00:00:00Z").split_digest == "none"


def test_the_sap_states_a_requirement_on_an_outcome_as_a_limitation(planned):
    _, ws = planned
    sap = render_sap(assemble(ws))
    assert (
        "- Limitation: the snapshot requires for the outcome ConvertedCompYearly: yearly pay "
        "between 1,000 and 1,000,000." in sap
    )
    assert sap.count("- Limitation:") == 1  # only H2 has that outcome
