"""A heavy point of the Data review that breaks no integrity rule stops nothing: it is asked of the
assistant, travels as a limitation, and is what a reader of the results meets first."""

from types import SimpleNamespace

from management.workspace.data import critic, overview


def _point(text: str, **more) -> dict:
    return {"status": "open", "text": text, "critic_evidence": [], "severity": "high", **more}


def _read(*points) -> tuple[list, list, list]:
    data = {"state": "done", "disagreements": list(points)}
    held = SimpleNamespace(critique={"state": "done", "critique": data})
    return (
        critic.open_blockers(held.critique, "describe"),
        critic.limitations(data),
        [p["text"] for t in overview._from_review(held) for p in t["points"]],
    )


def test_a_heavy_point_with_no_rule_stops_nothing_and_is_met_first():
    stops, limits, first = _read(
        _point("The word NaN is an answer of note."),
        _point("A name could be plainer.", severity="low"),
        _point("The cost is below zero.", resolved={"choice": "fixed"}),
        _point("The clinic is mixed.", resolved={"choice": "critic"}),
    )
    assert stops == []
    assert first == ["The word NaN is an answer of note.", "The clinic is mixed."]
    assert len(limits) == 3 and any("not repaired" in x for x in limits)


def test_a_point_that_names_a_rule_stops_only_the_purposes_it_names():
    rule = {"rule": "provenance", "clear_when": "a run traces it", "blocking_purposes": ["explore"]}
    data = {"state": "done", "disagreements": [_point("x", **rule)]}
    review = {"state": "done", "critique": data}
    assert len(critic.open_blockers(review, "explore")) == 1
    assert critic.open_blockers(review, "describe") == []
    # evidence of the assistant that did not repeat takes nothing from the critic's own
    for side, stops in (("assistant", 1), ("critic", 0)):
        data["disagreements"] = [_point("x", **rule, unreproduced=[side], reason="r")]
        assert len(critic.open_blockers(review, "explore")) == stops
