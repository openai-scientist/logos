"""A heavy point of the Data review that breaks no integrity rule stops nothing: it is asked of the
assistant, travels as a limitation, and is what a reader of the results meets first."""

from types import SimpleNamespace

from management.workspace.data import critic, overview


def _point(text: str, **more) -> dict:
    return {"status": "open", "text": text, "evidence": ["run-1"], "important": True, **more}


def _read(*points, **more) -> tuple[list, list, list]:
    data = {"state": "done", "disagreements": list(points), **more}
    held = SimpleNamespace(critique={"state": "done", "critique": data})
    return (
        critic.open_blockers(held.critique),
        critic.limitations(data),
        [p["text"] for t in overview._from_review(held) for p in t["points"]],
    )


def test_a_heavy_point_with_no_rule_stops_nothing_and_is_met_first():
    stops, limits, first = _read(
        _point("The word NaN is an answer of note."),
        _point("A name could be plainer.", important=False),
        _point("The cost is below zero."),
        _point("The clinic is mixed."),
        rounds=[{"checks": {}, "answers": {
            "2": {"answer": "fixed", "reason": "dropped"},
            "3": {"answer": "limit", "reason": "no clinic is kept"}}}],
    )
    assert stops == []
    assert len(first) == 3 and "A name could be plainer." not in first
    assert len(limits) == 4 and any("no clinic is kept" in x for x in limits)


RULE = {"rule": "provenance", "clear_when": "a run traces it"}
FIXED = {"answer": "fixed", "reason": "traced", "by": "agent:assistant"}


def _word(closed, answer=FIXED, **more) -> dict:
    """What the critic said of point 0 when it read it with ``answer``."""
    read = {"answer": None, "reason": ""} | {k: v for k, v in (answer or {}).items() if k != "by"}
    return {"0": {**read, "closed": closed, "why": "seen", **more}}


def _review(*readings) -> dict:
    """The review of critiques, each going on from the one before it, as ``latest`` gives it."""
    held = {
        str(n): {"state": "done", "goes_on": str(n - 1) if n else None, "disagreements": [],
                 "checks": {}} | r
        for n, r in enumerate(readings)
    }  # fmt: skip
    data = critic._whole_review(held, "explore")
    return {"state": "stale", "critique": data}


def test_a_blocker_stands_until_it_is_answered_or_closed_however_the_last_reading_ended():
    first = {"disagreements": [_point("x", **RULE)]}
    alone = {"state": "not_independent"}
    assert [b["id"] for b in critic.open_blockers(_review(first, alone))] == [0]
    assert len(critic.limitations(_review(first, alone)["critique"])) == 2
    # what comes after is numbered after it
    again = {"disagreements": [_point("y")], "checks": _word(False, None)}
    points = critic.points(_review(first, alone, again)["critique"])
    assert [(p.id, p.text) for p in points] == [(0, "x"), (1, "y")]
    answered = first | {"answers": {"0": FIXED}}
    assert critic.open_blockers(_review(answered)) == []
    assert len(critic.open_blockers(_review(answered, {"checks": _word(False)}))) == 1
    assert critic.open_blockers(_review(answered, {"checks": _word(True)})) == []
    # evidence of the assistant that did not repeat takes nothing from the critic's own
    for side, stops in (("assistant", 1), ("critic", 0)):
        found = {"disagreements": [_point("x", **RULE, unreproduced=[side], reason="r")]}
        assert len(critic.open_blockers(_review(found))) == stops


def test_an_answer_given_while_a_review_reads_is_kept():
    """The critic read the point with no answer; the answer came on the critique before it."""
    first = {"disagreements": [_point("x", **RULE)], "answers": {"0": FIXED}}
    (point,) = critic.points(_review(first, {"checks": _word(False, None)})["critique"])
    assert (point.answer, point.closed) == ("fixed", None)


def test_an_older_critique_reads_in_the_words_of_now():
    old = {"status": "open", "critic_evidence": ["run-1"], "assistant_evidence": ["step-1"],
           "severity": "high", "rule": "provenance", "clear_when": "a run traces it"}  # fmt: skip
    data = critic._whole_review({"c": {"state": "done", "disagreements": [
        {**old, "text": "a", "blocking_purposes": ["explore"]},
        {**old, "text": "b", "blocking_purposes": ["describe"]},
        {**old, "text": "c", "resolved": {"choice": "critic", "reason": "yes", "needs": "rows"}},
        {**old, "text": "d", "resolved": {"choice": "critic", "reason": "yes"}},
        {**old, "text": "e", "resolved": {"choice": "neither", "reason": "no"}},
    ]}}, "explore")  # fmt: skip
    points = critic.points(data)
    assert [p.level for p in points] == ["blocks", *["important"] * 4]
    assert [(p.answer, p.reason) for p in points[2:]] == [
        ("limit", "rows"), (None, ""), ("disagree", "no")]  # fmt: skip
    assert points[0].evidence == ["run-1", "step-1"]
    # an answer given now to such a critique counts over the one it held
    held = {"disagreements": [{**old, "text": "a", "blocking_purposes": ["explore"],
                               "resolved": {"choice": "critic", "reason": "yes"}}]}  # fmt: skip
    assert critic.open_blockers(_review(held))
    assert not critic.open_blockers(_review({**held, "answers": {"0": FIXED}}))
