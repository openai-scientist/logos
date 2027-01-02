from logos_writing.argument import (
    Exchange,
    Statement,
    ToulminCard,
    allowed_strength,
    build_graph,
    grounded_labels,
)


def _st(sid, type_, status, **kw) -> Statement:
    return Statement(statement_id=sid, type=type_, status=status, text=sid, **kw)


STATEMENTS = [
    _st("Q1", "question", "approved"),
    _st("H1", "hypothesis", "tested"),
    _st("H2", "hypothesis", "tested"),
    _st("F1", "finding", "supported", hypothesis_id="H1", keys=["A1"]),
    _st("F2", "finding", "inconclusive", hypothesis_id="H2", keys=["A2"]),
    _st("C1", "conclusion", "proposed", links_from=["F1"]),
    _st("C2", "conclusion", "blocked", blocked_reason="another site"),
    _st("IMP1", "implication", "proposed", links_from=["C2"]),
]


def _card(claim, data) -> ToulminCard:
    return ToulminCard(claim_id=claim, claim=claim, data=data, warrant="w", qualifier="q")


CARDS = [_card("F1", ["A1"]), _card("F2", ["A2"]), _card("C1", ["F1"]), _card("IMP1", ["C2"])]


def test_supported_claims_are_in_and_a_finding_against_its_hypothesis_is_preferred():
    graph = build_graph(STATEMENTS, CARDS, [])
    labels = grounded_labels(graph)
    assert labels["F1"] == labels["C1"] == labels["F2"] == "IN"
    assert labels["H2"] == "OUT"  # the inconclusive finding rebuts it, and is preferred
    assert "Q1" in graph.context
    removed = {r["node_id"] for r in graph.removed}
    assert {"C2", "IMP1"} <= removed  # blocked, and what rested on it has no premise


def test_a_finding_drawn_from_its_own_hypothesis_keeps_only_its_data():
    cards = [_card("F1", ["A1", "H1"]), _card("F2", ["A2", "H2"]), _card("C1", ["F1"])]
    graph = build_graph(STATEMENTS, cards, [])
    labels = grounded_labels(graph)
    assert labels["F1"] == labels["F2"] == labels["C1"] == "IN"
    assert labels["H2"] == "OUT"
    assert graph.into("RA:F1") == ["D:A1"] and graph.into("RA:F2") == ["D:A2"]
    assert {"H1>RA:F1", "H2>RA:F2"} <= {r["node_id"] for r in graph.removed}


def test_an_inference_left_with_no_premise_supports_nothing():
    graph = build_graph(STATEMENTS, [_card("F1", ["H1"]), _card("C1", ["F1"])], [])
    assert graph.node("RA:F1") is None
    assert grounded_labels(graph)["F1"] != "IN"


def test_an_upheld_challenge_undercuts_the_inference_and_the_claim_falls_with_it():
    upheld = Exchange(
        exchange_id="F1.independence",
        claim_id="F1",
        cq_id="independence",
        critic="statistics",
        question="q",
        challenge="units share a course",
        outcome="upheld",
    )
    labels = grounded_labels(build_graph(STATEMENTS, CARDS, [upheld]))
    assert labels["F1"] == "OUT" and labels["C1"] == "OUT"


def test_conclusions_are_worded_one_step_below_the_findings():
    f1, c1 = STATEMENTS[3], STATEMENTS[5]
    assert allowed_strength(f1, "indicate") == "indicate"
    assert allowed_strength(c1, "indicate") == "suggest"
    assert allowed_strength(c1, "show") == "suggest"
    assert allowed_strength(c1, "none") == "none"
