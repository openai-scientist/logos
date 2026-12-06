"""Causal diagram checks: shape, cycles, and whether an adjustment set blocks the backdoor."""

from logos_experiment_design.science.dag import (
    backdoor_problems,
    dag_problems,
    instrument_warnings,
)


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


# -- the effect, the named confounders, the instrument and the residual confounding ---------------


def test_a_diagram_with_no_path_from_the_exposure_to_the_outcome_is_refused():
    problems = backdoor_problems(_dag({"X": True, "Y": True}, []), "X", "Y", [])
    assert len(problems) == 1 and "does not descend from the exposure" in problems[0]
    assert "Draw the edge" in problems[0]
    # a path through a mediator is an effect
    chain = _dag({"X": True, "M": True, "Y": True}, [["X", "M"], ["M", "Y"]])
    assert backdoor_problems(chain, "X", "Y", []) == []


def test_a_confounder_the_hypothesis_names_cannot_be_left_out_of_the_diagram():
    bare = _dag({"X": True, "Y": True}, [["X", "Y"]])
    problems = backdoor_problems(bare, "X", "Y", [], confounders=["Age"])
    assert len(problems) == 1 and "'Age'" in problems[0] and "does not draw it" in problems[0]
    assert backdoor_problems(bare, "X", "Y", []) == []


def test_a_named_confounder_that_does_not_cause_the_outcome_is_not_drawn_as_a_confounder():
    # L causes X, and reaches Y only through X: it is dropped as a confounder
    dropped = _dag({"X": True, "Y": True, "L": True}, [["L", "X"], ["X", "Y"]])
    problems = backdoor_problems(dropped, "X", "Y", [], confounders=["L"])
    assert len(problems) == 1 and "lacks a path to 'Y' that does not go through 'X'" in problems[0]
    drawn = _dag({"X": True, "Y": True, "L": True}, [["L", "X"], ["L", "Y"], ["X", "Y"]])
    assert backdoor_problems(drawn, "X", "Y", ["L"], confounders=["L"]) == []


def test_a_named_confounder_matches_a_node_whatever_the_case_and_the_separators():
    assert backdoor_problems(TRIANGLE, "X", "Y", ["A"], confounders=["a"]) == []
    dag = _dag(
        {"X": True, "Y": True, "work_exp": True}, [["work_exp", "X"], ["work_exp", "Y"], ["X", "Y"]]
    )
    assert backdoor_problems(dag, "X", "Y", ["work_exp"], confounders=["Work Exp"]) == []


def test_adjusting_for_an_instrument_is_warned():
    instrument = _dag({"X": True, "Y": True, "Z": True}, [["Z", "X"], ["X", "Y"]])
    (warning,) = instrument_warnings(instrument, "X", "Y", ["Z"])
    assert "'Z'" in warning and "VanderWeele 2019" in warning
    assert backdoor_problems(instrument, "X", "Y", ["Z"]) == []
    assert instrument_warnings(instrument, "X", "Y", []) == []
    # a confounder reaches the outcome without the exposure: no warning
    assert instrument_warnings(TRIANGLE, "X", "Y", ["A"]) == []


def test_an_unmeasured_confounder_locks_only_when_it_is_declared_as_residual():
    dag = _dag({"X": True, "Y": True, "U": False}, [["U", "X"], ["U", "Y"], ["X", "Y"]])
    refused = backdoor_problems(dag, "X", "Y", [], confounders=["U"])
    assert len(refused) == 1 and "residual_confounders" in refused[0]
    assert backdoor_problems(dag, "X", "Y", [], confounders=["U"], residual=["U"]) == []


def test_a_residual_declaration_must_be_unmeasured_and_needed():
    measured = backdoor_problems(TRIANGLE, "X", "Y", [], residual=["A"])
    assert measured == ["residual confounder 'A' is measured; put it in the adjustment set instead"]
    needless = backdoor_problems(TRIANGLE, "X", "Y", ["A"], residual=["X"])
    assert "cannot be the exposure" in needless[0]
    dag = _dag({"X": True, "Y": True, "U": False}, [["X", "Y"]])
    (problem,) = backdoor_problems(dag, "X", "Y", [], residual=["U"])
    assert "already blocks every backdoor path" in problem


def test_a_declared_residual_does_not_hide_a_path_through_a_measured_node():
    dag = _dag(
        {"X": True, "Y": True, "U": False, "A": True},
        [["U", "X"], ["U", "Y"], ["A", "X"], ["A", "Y"], ["X", "Y"]],
    )
    (problem,) = backdoor_problems(dag, "X", "Y", [], residual=["U"])
    assert "stays open outside the declared residual confounders" in problem and "A" in problem
    assert backdoor_problems(dag, "X", "Y", ["A"], residual=["U"]) == []


def test_a_residual_declaration_does_not_excuse_a_collider_the_adjustment_opens():
    # M-bias: U1 and U2 are unmeasured; adjusting for the collider M opens X <- U1 -> M <- U2 -> Y
    dag = _dag(
        {"X": True, "Y": True, "U1": False, "U2": False, "M": True},
        [["U1", "X"], ["U1", "M"], ["U2", "M"], ["U2", "Y"], ["X", "Y"]],
    )
    refused = backdoor_problems(dag, "X", "Y", ["M"])
    assert len(refused) == 1 and "residual_confounders" not in refused[0]
    (declared,) = backdoor_problems(dag, "X", "Y", ["M"], residual=["U1"])
    assert "through a collider" in declared and "remove that node" in declared
    assert backdoor_problems(dag, "X", "Y", [], residual=[]) == []
