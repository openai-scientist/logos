"""A hypothesis has a best node only when a node has a held-out fit; otherwise the tree says so."""

import pytest

from logos_execution import tree
from logos_execution.workspace import limits_of, put
from tests.support import world

SCORED = {"status": "scored"}
ALL_FOLDS_FAILED = {"converged": False, "folds": 5, "fold_failures": 5, "outcome_cv_loss": 0.4}
FITTED = {"converged": True, "folds": 5, "fold_failures": 0, "outcome_cv_loss": 0.4}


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
    ],
)
def test_the_tree_names_a_best_node_only_for_a_computed_held_out_fit(
    w, own_code_fit, best, reasons
):
    ctx, ws = world.prepared(w)
    tried(ws, own_code_fit)
    assert [n["reason_code"] for n in tree.resolved(ws)] == reasons
    assert [b["node_id"] for b in tree.best_nodes(ws)] == [best]


def test_a_node_that_loses_only_on_held_out_fit_is_still_offered_to_the_researcher(w):
    """The loss ranks prediction, not the estimand: the losers stay kept and listed, and a
    sensitivity check forks the planned analysis, not the node with the lowest loss."""
    ctx, ws = world.prepared(w)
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
    assert [(n["status"], n["reason_code"]) for n in tree.resolved(ws)] == [
        ("good", "baseline"),
        ("good", "outranked:n03"),
        ("good", "best:held_out_fit"),
    ]
    assert [n["node_id"] for n in tree.tree_summary(ws)["kept"]] == ["n01", "n02", "n03"]
    assert tree.robust_anchor(found, "H1", limits_of(ws))["node_id"] == "n01"
