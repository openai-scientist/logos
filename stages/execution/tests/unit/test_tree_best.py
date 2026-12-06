"""A hypothesis has a best node only when a node has a held-out fit; otherwise the tree says so."""

import pytest

from logos_execution import explore, tree
from logos_execution.workspace import limits_of, plan_of, put
from tests.support import world

SCORED = {"status": "scored"}
ALL_FOLDS_FAILED = {"converged": False, "folds": 5, "fold_failures": 5, "outcome_cv_loss": 0.4}
FITTED = {
    "converged": True,
    "folds": 5,
    "fold_failures": 0,
    "outcome_cv_loss": 0.4,
    "status": {"overlap_outside_share": "not_applicable", "smd_max": "not_applicable"},
}


@pytest.fixture(scope="module")
def w(tmp_path_factory):
    return world.build(tmp_path_factory.mktemp("tree"))


def tried(ws, own_code_fit):
    """The planned analysis and one try of the model's own code, whose held-out fit is
    ``own_code_fit``."""
    found = {"nodes": [], "stages": {}, "rows": {}, "language": "en", "chosen": [], "limits": []}
    for approach, fit in (
        (tree.REGISTRY, None),
        (tree.CODE, {**SCORED, "diagnostics": own_code_fit}),
    ):
        found["nodes"].append(
            tree.new_node(
                found,
                stage=tree.INITIAL,
                kind=tree.DRAFT,
                hypothesis_id="H1",
                approach=approach,
                ran=True,
                ok=True,
                fit=fit,
                p_raw=0.01,
                estimate={"value": 1.0, "ci_low": 0.5, "ci_high": 1.5, "n_used": 300},
            )
        )
    put(ws, tree.KEY, found)


@pytest.mark.parametrize(
    ("own_code_fit", "best", "reasons"),
    [
        # every held-out fold of the code failed: no node is ranked, and the code is not "best"
        (ALL_FOLDS_FAILED, None, ["baseline", tree.NO_FIT]),
        # control: a complete held-out fit ranks the code, so the same call names a best node
        (FITTED, "n02", ["baseline", "best:held_out_fit"]),
        # a balance that was not computed, failed or cannot be judged never passes its bound
        *(
            (
                {**FITTED, "overlap_outside_share": None, "smd_max": 0.0, "status": status},
                None,
                ["baseline", tree.NO_FIT],
            )
            for status in (
                {"overlap_outside_share": "not_computed", "smd_max": "computed"},
                {"overlap_outside_share": "failed", "smd_max": "computed"},
                {"overlap_outside_share": "indeterminate", "smd_max": "computed"},
            )
        ),
        # a fit computed but outside a locked bound is not "no fit": the reason names the bound
        (
            {
                **FITTED,
                "overlap_outside_share": 0.59,
                "smd_max": 0.34,
                "status": {"overlap_outside_share": "computed", "smd_max": "computed"},
            },
            None,
            ["baseline", "outside_bounds:overlap_outside_share"],
        ),
        # control: the same balance computed inside the bounds is eligible
        (
            {
                **FITTED,
                "overlap_outside_share": 0.0,
                "smd_max": 0.0,
                "status": {"overlap_outside_share": "computed", "smd_max": "computed"},
            },
            "n02",
            ["baseline", "best:held_out_fit"],
        ),
    ],
)
def test_the_tree_names_a_best_node_only_for_a_computed_held_out_fit(
    w, own_code_fit, best, reasons
):
    ctx, ws = world.prepared(w)
    plan = plan_of(ws).model_dump(mode="json")
    plan["hypotheses"][0]["claim_type"] = "prediction"
    put(ws, "plan", plan)
    tried(ws, own_code_fit)
    assert [n["reason_code"] for n in tree.resolved(ws)] == reasons
    assert [b["node_id"] for b in tree.best_nodes(ws)] == [best]


@pytest.mark.parametrize("claim_type", ["prediction", "causal", "association"])
def test_a_node_that_loses_only_on_held_out_fit_is_still_offered_to_the_researcher(w, claim_type):
    """The loss ranks prediction, not the estimand: the losers stay kept and listed, and a
    sensitivity check forks the planned analysis, not the node with the lowest loss."""
    ctx, ws = world.prepared(w)
    plan = plan_of(ws).model_dump(mode="json")
    plan["hypotheses"][0]["claim_type"] = claim_type
    put(ws, "plan", plan)
    found = {"nodes": [], "stages": {}, "rows": {}, "language": "en", "chosen": [], "limits": []}
    for approach, loss in ((tree.REGISTRY, None), (tree.CODE, 9.73), (tree.CODE, 9.31)):
        scored = {"diagnostics": {**FITTED, "outcome_cv_loss": loss}, **SCORED}
        fit = None if loss is None else scored
        found["nodes"].append(
            tree.new_node(
                found,
                stage=tree.INITIAL,
                kind=tree.DRAFT,
                hypothesis_id="H1",
                approach=approach,
                ran=True,
                ok=True,
                fit=fit,
                p_raw=0.4,
                estimate={"value": 0.1, "ci_low": -0.5, "ci_high": 0.7, "n_used": 300},
            )
        )
    put(ws, tree.KEY, found)
    stored = tree.research_tree(ws)
    assert [(n["status"], n["reason_code"]) for n in stored["nodes"]] == [
        ("good", "baseline"),
        ("good", "outranked:n03" if claim_type == "prediction" else None),
        ("good", "best:held_out_fit" if claim_type == "prediction" else None),
    ]
    assert [n["node_id"] for n in tree.tree_summary(ws)["kept"]] == ["n01", "n02", "n03"]
    assert tree.robust_anchor(found, "H1", limits_of(ws))["node_id"] == "n01"


@pytest.mark.parametrize(
    ("planned_fit", "anchor"),
    [
        # every fold of the planned analysis failed: it is no anchor, so none qualifies
        ({**SCORED, "diagnostics": ALL_FOLDS_FAILED}, None),
        # control: a planned analysis with a valid fold anchors, though no node ranks
        ({**SCORED, "diagnostics": {**ALL_FOLDS_FAILED, "fold_failures": 4}}, "n01"),
    ],
)
def test_a_planned_analysis_whose_folds_all_failed_is_never_an_anchor(w, planned_fit, anchor):
    ctx, ws = world.prepared(w)
    found = {"nodes": [], "stages": {}, "rows": {}, "language": "en", "chosen": [], "limits": []}
    found["nodes"].append(
        tree.new_node(
            found,
            stage=tree.INITIAL,
            kind=tree.DRAFT,
            hypothesis_id="H1",
            approach=tree.REGISTRY,
            ran=True,
            ok=True,
            fit=planned_fit,
            p_raw=0.01,
            estimate={"value": 1.0, "ci_low": 0.5, "ci_high": 1.5, "n_used": 300},
        )
    )
    put(ws, tree.KEY, found)
    chosen = tree.best_of(found, "H1", limits_of(ws))
    assert (chosen or {}).get("node_id") == anchor


@pytest.mark.parametrize(
    ("ran", "counted"),
    [
        # the runner refused the result for a boundary: not a bug of the code
        ({"status": "not_computed", "reason": "disclosure"}, "not_computed"),
        # control: the code itself raised, so it is buggy
        ({"status": "error", "error": {"type": "KeyError", "phase": "run"}}, "buggy"),
    ],
)
def test_a_node_the_runner_did_not_compute_is_not_a_buggy_node(w, ran, counted):
    ctx, ws = world.prepared(w)
    found = {"nodes": [], "stages": {}, "rows": {}, "language": "en", "chosen": [], "limits": []}
    node = tree.new_node(
        found,
        stage=tree.INITIAL,
        kind=tree.DRAFT,
        hypothesis_id="H1",
        approach=tree.CODE,
        ran=True,
        ok=False,
        code="print(1)",
    )
    explore._job_failed(node, ran)
    found["nodes"].append(node)
    put(ws, tree.KEY, found)
    stored = tree.research_tree(ws)
    assert {k: v for k, v in stored["counts"].items() if v and k != "tried"} == {counted: 1}
