"""A hypothesis explored on the exploration rows but not carried to the confirmation is not one
of the result package's sources, so it gets no tree figure; its nodes stay in the research tree."""

from __future__ import annotations

from logos_execution.report.figure_rows import tree_figures


def _node(node_id: str, hid: str, value: float) -> dict:
    return {
        "node_id": node_id,
        "hypothesis_id": hid,
        "kind": "planned",
        "status": "good",
        "line": f"{hid} · the planned analysis (baseline): estimate {value}",
        "estimate": {"value": value, "ci_low": value - 0.1, "ci_high": value + 0.1},
    }


TREE = {"nodes": [_node("n01", "H1", -0.5), _node("n02", "H2", -0.1), _node("n03", "H3", -0.2)]}


def test_only_the_hypotheses_the_package_holds_get_a_tree_figure():
    found = tree_figures(TREE, {"H1", "H3"})
    assert [f["figure_id"] for f in found] == ["H1-research-tree", "H3-research-tree"]
    assert all(f["source_ids"][0] in {"H1", "H3"} for f in found)


def test_without_a_list_every_hypothesis_of_the_tree_gets_one():
    assert len(tree_figures(TREE)) == 3
