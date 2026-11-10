"""Causal diagram checks: shape, cycles, and whether an adjustment set blocks the backdoor."""

from logos_experiment_design.science.dag import backdoor_problems, dag_problems


def _dag(nodes: dict[str, bool], edges: list[list[str]]) -> dict:
    return {"nodes": [{"name": n, "measured": m} for n, m in nodes.items()], "edges": edges}


# A confounds X and Y; X -> Y is the effect under study.
TRIANGLE = _dag({"X": True, "Y": True, "A": True}, [["A", "X"], ["A", "Y"], ["X", "Y"]])


def test_valid_diagram_has_no_problem():
    assert dag_problems(TRIANGLE, "X", "Y", {"X", "Y", "A"}) == []


def test_confounder_triangle_needs_the_confounder():
    problems = backdoor_problems(TRIANGLE, "X", "Y", [])
    assert len(problems) == 1
    assert "X <- A -> Y" in problems[0]
    assert backdoor_problems(TRIANGLE, "X", "Y", ["A"]) == []


def test_collider_in_the_set_opens_a_path():
    # X <- A -> C <- B -> Y: the only backdoor path is closed at the collider C
    dag = _dag(
        {"X": True, "Y": True, "A": False, "B": False, "C": True},
        [["A", "X"], ["A", "C"], ["B", "C"], ["B", "Y"], ["X", "Y"]],
    )
    assert backdoor_problems(dag, "X", "Y", []) == []
    problems = backdoor_problems(dag, "X", "Y", ["C"])
    assert len(problems) == 1
    assert "X <- A -> C <- B -> Y" in problems[0]


def test_collider_descendant_in_the_set_opens_the_path_too():
    dag = _dag(
        {"X": True, "Y": True, "A": False, "B": False, "C": False, "D": True},
        [["A", "X"], ["A", "C"], ["B", "C"], ["B", "Y"], ["C", "D"], ["X", "Y"]],
    )
    assert len(backdoor_problems(dag, "X", "Y", ["D"])) == 1


def test_mediator_is_refused():
    dag = _dag({"X": True, "M": True, "Y": True}, [["X", "M"], ["M", "Y"]])
    problems = backdoor_problems(dag, "X", "Y", ["M"])
    assert len(problems) == 1
    assert "'M'" in problems[0]
    assert "descendant" in problems[0]


def test_unmeasured_node_cannot_adjust():
    dag = _dag({"X": True, "Y": True, "U": False}, [["U", "X"], ["U", "Y"]])
    problems = backdoor_problems(dag, "X", "Y", ["U"])
    assert problems == ["adjustment node 'U' is not measured"]


def test_exposure_cannot_be_in_its_own_adjustment_set():
    assert backdoor_problems(TRIANGLE, "X", "Y", ["X"]) != []


def test_unknown_adjustment_node_is_refused():
    assert "'Z'" in backdoor_problems(TRIANGLE, "X", "Y", ["Z"])[0]


def test_cycle_is_refused():
    dag = _dag({"X": True, "Y": True, "A": True}, [["X", "A"], ["A", "Y"], ["Y", "X"]])
    problems = dag_problems(dag, "X", "Y", {"X", "Y", "A"})
    assert len(problems) == 1
    assert "cycle" in problems[0]


def test_measured_node_that_is_not_a_column_is_refused():
    problems = dag_problems(TRIANGLE, "X", "Y", {"X", "Y"})
    assert problems == ["node 'A' is marked measured but is not a column of the dataset"]


def test_missing_exposure_or_unknown_edge_node_is_refused():
    assert "'Q'" in dag_problems(TRIANGLE, "Q", "Y", {"X", "Y", "A"})[0]
    bad = _dag({"X": True, "Y": True}, [["X", "Z"]])
    assert "unknown node 'Z'" in dag_problems(bad, "X", "Y", {"X", "Y"})[0]


def test_malformed_diagram_gives_problems_not_exceptions():
    assert dag_problems({}, "X", "Y", set()) == ["the diagram needs a list of nodes"]
    assert dag_problems({"nodes": [{"name": "X"}], "edges": []}, "X", "Y", {"X"}) != []
