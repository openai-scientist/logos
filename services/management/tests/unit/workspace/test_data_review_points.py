"""A blocking point of the Data review stands until it is answered or closed."""

from management.workspace.data import critic


def _point(text: str, **more) -> dict:
    return {"status": "open", "text": text, "evidence": ["run-1"], "important": True, **more}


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


def test_a_moment_told_since_changes_what_was_read_and_an_older_critique_reads_as_before():
    now = {"timing": {"bmi": "after_groups"}}
    assert critic._changed({"timing": {"bmi": "before_groups"}}, now) == ["when bmi is known"]
    assert critic._changed({"timing": {"bmi": True}}, now) == []  # kept as before the outcome
    assert critic._changed({"timing": {"bmi": False}}, now) == ["when bmi is known"]
    assert critic._changed({"timing": {}}, now) == []  # it was open: an answer, no change
