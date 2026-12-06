"""The published files, built from a workspace that went through the whole flow."""

import pytest
from logos_contract.artifacts.evidence import EvidenceRecords
from logos_contract.handoff import EvidenceBundle

from logos_execution import handoff, names
from logos_execution.report import result_package
from logos_execution.workspace import lock_of, snapshot_of
from tests.support import world


@pytest.fixture(scope="module")
def done(tmp_path_factory):
    ctx, ws = world.prepared(world.build(tmp_path_factory.mktemp("handoff")))
    world.call(ctx, ws, "request_unseal")
    world.call(ctx, ws, "post_hoc", hypothesis_id="H1", reason="no covariate", covariates=[])
    return ctx, ws


def test_the_bundle_validates_and_pins_the_three_inputs(done):
    _, ws = done
    bundle = handoff.build_bundle(ws)
    EvidenceBundle.model_validate(bundle.model_dump(mode="json"))
    assert set(bundle.pinned) == {"dataset-snapshot", "analysis-plan", "analysis-lock"}
    assert [r["experiment_id"] for r in bundle.confirmatory_results] == ["H1-main", "H2-main"]
    assert set(bundle.grade) == {"H1", "H2"}
    # the bundle's step is the primary finding's, and never a kind no action follows
    (primary,) = [f for f in bundle.findings if f.hypothesis_id == "H1"]
    assert (bundle.next_step.value if bundle.next_step else None) == primary.next_step
    assert bundle.next_step not in ("write_paper", "collect_more_data", "explore_signal")


def test_the_records_validate_and_cover_mains_forks_and_validation(done):
    _, ws = done
    body = handoff.build_records(ws)
    assert body["schema"] == "evidence.records/v1"
    records = EvidenceRecords.model_validate(body)
    assert [r.analysis_id for r in records.records] == [
        "H1-main",
        "H2-main",
        "H1-fork-1",
        "H2-fork-1",
        "H1-validation",
    ]
    assert {r.round for r in records.records} == {1}
    by_id = {r.analysis_id: r for r in records.records}
    assert by_id["H1-main"].confirmatory and by_id["H1-fork-1"].e_value is None
    split = lock_of(ws).split_digest
    primary = handoff.primary_digest(snapshot_of(ws))
    assert primary and len(primary) == 64
    assert by_id["H1-main"].evidence_rows == f"confirmatory:{primary}:{split}"
    assert by_id["H1-fork-1"].evidence_rows == f"confirmatory:{primary}:{split}"
    assert by_id["H1-validation"].evidence_rows.startswith("validation:")


def test_a_run_that_never_unsealed_still_builds_its_files(tmp_path):
    ctx, ws = world.prepared(world.tampered(world.build(tmp_path)))
    bundle = handoff.build_bundle(ws)
    assert bundle.verdicts == [] and bundle.confirmatory_results == []
    assert bundle.replicator_report["all_equal"] is False
    assert bundle.replicator_report["ran"] is False  # nothing ran, so nothing is reproduced
    assert EvidenceRecords.model_validate(handoff.build_records(ws)).records == []
    assert isinstance(handoff.build_results_md(ws), str)


def _table_one_roles(ws, hid="H1"):
    groups = ws.get("table_one")["hypotheses"][hid]["groups"]
    return {column["role"] for group in groups for column in group["columns"]}


def test_table_one_lists_the_outcome_only_once_the_results_are_unsealed(done, tmp_path):
    _, ws = done
    assert "outcome" in _table_one_roles(ws)  # positive control: it is there after the unseal
    _, blind = world.prepared(world.tampered(world.build(tmp_path)))
    assert blind.get("table_one")["hypotheses"]["H1"]["groups"]  # the table was made
    assert "outcome" not in _table_one_roles(blind)
    # the specification curve and the subgroup estimates read that outcome too: none before it
    assert done[1].get("figure_sets")["hypotheses"]["H1"]["spec_curve"]["rows"]
    assert blind.get("figure_sets") is None


def test_a_confirm_round_states_the_search_that_chose_what_it_confirms(done):
    ctx, ws = done
    assert handoff.build_bundle(ws).research_tree is None  # no tree came: none is invented
    assert "research_tree" not in (result_package.build_package(ws) or {})
    explored = {
        "schema": "logos.research_tree/v1",
        "rows": {"part": "exploration", "n": 328},
        "round": 1,
        "nodes": [
            {
                "node_id": "n03",
                "stage": "initial",
                "kind": "draft",
                "hypothesis_id": "H1",
                "status": "chosen",
                "estimate": {"value": 1.44, "ci_low": 0.49, "ci_high": 2.39, "n_used": 328},
                "p_raw": 0.003,
                "p_bh": 0.009,
                "line": "own code",
            }
        ],
        "counts": {"tried": 13, "good": 3, "buggy": 4, "dropped": 4, "open": 2, "chosen": 1},
        "multiplicity": {"method": "BH", "tests": 9},
    }
    file = world._input(ws.ctx.inputs[0].path.parent, names.TREE, "tree.json", explored)
    ctx.inputs.append(file)
    try:
        bundle = handoff.build_bundle(ws)
        package = result_package.build_package(ws)
    finally:
        ctx.inputs.remove(file)
    kept = bundle.research_tree.model_dump(mode="json", by_alias=True)
    assert (kept["round"], kept["counts"]["tried"], kept["multiplicity"]["tests"]) == (1, 13, 9)
    assert kept["nodes"][0]["estimate"]["value"] == 1.44
    assert package["research_tree"] == kept


def test_a_blocking_review_point_the_agent_kept_is_a_stated_limit_of_the_package():
    from logos_contract.handoff_decisions import Challenge
    from logos_engine import decisions

    from logos_execution.assembly import kept_blocking_points

    held, made = decisions.record(
        [], kind="claim", subject="H1", value="inconclusive", by="agent", stage=names.ENGINE_KEY
    )
    held = decisions.challenge(
        held,
        made.id,
        Challenge(id="c1", stage=names.ENGINE_KEY, severity="blocking", issue="a rival is open"),
    )
    assert kept_blocking_points(held) == []  # still open: not a kept point
    kept = decisions.answer(held, made.id, "c1", "kept", "the record stands")
    (found,) = kept_blocking_points(kept)
    assert (found.stage, found.item) == (names.ENGINE_KEY, "review")
    assert "a rival is open" in found.reason
    # positive control: a kept point that is not blocking states nothing
    minor = [
        r.model_copy(
            update={
                "challenges": [c.model_copy(update={"severity": "minor"}) for c in r.challenges]
            }
        )
        for r in kept
    ]
    assert kept_blocking_points(minor) == []
