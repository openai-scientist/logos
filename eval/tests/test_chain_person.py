"""The person of the chain chooses a comparison of nested sets of columns when the question's
hypotheses read such sets, and none when they read one set or sets that do not nest."""

from __future__ import annotations

from logos_eval.chain.person import _sets


def _doc(*sets: list[str]) -> dict:
    return {
        "hypotheses": [{"id": f"h{i}", "columns": {"predictors": s}} for i, s in enumerate(sets)]
    }


NAMES = ["age", "job", "euribor3m", "pdays", "duration", "y"]


def test_hypotheses_that_read_nested_sets_make_a_comparison_of_sets():
    found = _sets(_doc(NAMES[:4], ["age", "job"]), {}, NAMES, {"duration": "after"}, "y")
    assert found["kind"] == "feature_sets"
    assert [s["columns"] for s in found["sets"]] == [["age", "job"], NAMES[:4]]


def test_one_set_or_sets_that_do_not_nest_make_none():
    assert _sets(_doc(["age"], ["age"]), {}, NAMES, {}, "y") is None
    assert _sets(_doc(["age", "job"], ["age", "pdays"]), {}, NAMES, {}, "y") is None
    # a forbidden column is no part of a set
    assert _sets(_doc(["age", "duration"], ["age"]), {}, NAMES, {"duration": "after"}, "y") is None


def test_the_person_answers_the_margin_the_hypothesis_they_approved_names():
    from logos_eval.chain.person import named_margin

    named = {"question": {"hypothesis": {"statement": "AP beats the share by at least 0,01."}}}
    assert named_margin(named) == 0.01
    several = {"question": {"hypothesis": {"prediction": "0.01", "falsification": "below 0.02"}}}
    assert named_margin(several) is None and named_margin({}) is None
