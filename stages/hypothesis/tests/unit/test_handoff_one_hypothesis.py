"""The hand-off of the stage needs one hypothesis that states the question; every other shortfall
of the set is a limitation the set states."""

from logos_engine.harness import Actor

from logos_hypothesis.hypotheses import check_hypotheses, hypotheses_gaps, selection_gaps
from tests.unit.test_data_hypotheses import _test, columns, record, scanned


def _one_of_two():
    """Two pairs on offer, and one hypothesis proposed on the first."""
    on_map, off_map, outcome = columns()
    ws = scanned(_test(on_map, outcome, 1, 0.01), _test(off_map, outcome, 2, 0.02))
    record(ws)
    first, _ = ws.get("hypotheses")
    ws.put("hypotheses", [first], Actor.code)
    return ws


def test_one_hypothesis_that_states_the_question_hands_off_and_the_rest_is_a_limitation():
    ws = _one_of_two()
    assert check_hypotheses(ws).ok
    (gap,) = [g for g in hypotheses_gaps(ws) if "propose at least" in g]
    assert gap.startswith("limitation of the hypothesis set: 1 hypotheses")
    assert gap in selection_gaps(ws)


def test_a_set_with_no_hypothesis_or_only_a_broken_one_does_not_hand_off():
    ws = _one_of_two()
    (h,) = ws.get("hypotheses")
    ws.put("hypotheses", [], Actor.code)
    assert not check_hypotheses(ws).ok and hypotheses_gaps(ws) == []
    # positive control: the one hypothesis cites a scan the log does not hold
    h["exploration"] = {**h["exploration"], "scan_id": "scan-9"}
    ws.put("hypotheses", [h], Actor.code)
    found = check_hypotheses(ws)
    assert not found.ok and "H1:" in found.reason
