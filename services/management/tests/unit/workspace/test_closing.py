"""The page a study ends with says no more than its record holds."""

from __future__ import annotations

import json
from types import SimpleNamespace

from management.workspace import closing

RUN = {"id": "r", "number": 1, "title": "Video", "status": "stopped", "reason": "Enough for me."}


def _question(**given) -> dict:
    main = {"id": "h1", "main": True, "statement": "The gap is below 250.", "sesoi": 250.0,
            "sesoi_metric": "USD per stone", "expected": 18.7, "expected_low": -5.5,
            "expected_high": 43.0, "expected_run": "run-1", **given}  # fmt: skip
    return {"question": {"phases": [], "overview": {
        "headline": {"question": "Does video sell for more?"},
        "analyses": [{"key": "hypotheses", "rows": [main]}],
    }}}  # fmt: skip


def test_the_first_look_is_told_as_one_with_the_run_it_came_from():
    page = closing.build(RUN, _question(), [])
    assert page["answer"].startswith("A first look, not a test.")
    assert "18.7 (-5.5 to 43), in USD per stone" in page["answer"]
    assert page["level"] == "exploration"
    assert page["numbers"][0]["source"]["run"] == "run-1"


def test_a_tested_number_has_the_unit_of_its_own_plan():
    """The size was said in the unit of the question's main hypothesis, whatever the plan read."""
    key = {"result": "d/development", "metric": "rmse", "unit": "minutes"}
    said = {"hypothesis": "It helps", "level": "exploration", "size_that_matters": 5.0,
            "results": [{"key": key["result"], "estimate": 7.0}]}  # fmt: skip
    made = _question() | {"execution": {"phases": [], "overview": {
        "first_screen": {"answer": [said]}, "analyses": [{"key": "effect", "rows": [key]}]}}}
    page = closing.build(RUN, made, [])
    assert page["numbers"][0]["unit"] == "minutes" and "USD" not in page["answer"]


def test_a_number_no_run_made_is_no_answer():
    page = closing.build(RUN, _question(expected_run=None), [])
    assert not page["answered"] and page["numbers"] == [] and "18.7" not in page["answer"]


def test_every_other_look_is_listed_with_its_number_and_none_is_picked():
    ran = {"id": "run-2", "reads_outcome": True, "output_status": "shown",
           "output": {"gap": 1234.5678}}  # fmt: skip
    look = SimpleNamespace(
        kind=closing.COMPUTE, object_kind=None, object_id=None,
        payload={"succeeded": True, "summary": "by size", "core": json.dumps({"object": ran})},
    )  # fmt: skip
    page = closing.build(RUN, _question(), [look])
    assert page["other_looks"][0]["output"] == {"gap": 1234.5678}
    assert "1 more looks" in page["answer"] and "latest" not in page["answer"]


def test_a_run_that_read_only_literature_ends_with_what_the_studies_say():
    made = _question(expected_run=None, quantity="the mean price gap", rows="stones sold in 2025")
    studies = [
        {"claim": "Video raises price", "title": t, "doi": d, "direction": way, "quote": "q"}
        for t, d, way in (("Gems online", "10.1/x", "supports"), ("Stones", None, "against"))
    ]
    made["question"]["overview"]["analyses"].append({"key": "evidence_matrix", "rows": studies})
    page = closing.build(RUN | {"question_intake": {"mode": "literature_only"}}, made, [])
    assert page["answered"] and page["level"] == "exploration" and page["numbers"] == []
    assert 'Gems online (doi 10.1/x), supports: "Video raises price".' in page["answer"]
    assert 'Stones, against: "Video raises price".' in page["answer"]
    assert "data must give: the mean price gap; stones sold in 2025" in page["answer"]
    assert not closing.build(RUN, made, [])["answered"]  # a Run on data still owes its test


def test_literature_that_settles_no_claim_leaves_the_question_open_and_names_the_papers():
    run = RUN | {"question_intake": {"mode": "literature_only"}}

    def page(*ways):
        made = _question(expected_run=None)
        rows = [{"claim": "c", "title": "Gems", "doi": None, "direction": w} for w in ways]
        made["question"]["overview"]["analyses"] += [
            {"key": "evidence_matrix", "rows": rows},
            {"key": "papers", "rows": [{"title": "Gems", "kept": True}]},
        ]
        return closing.build(run, made, [])

    for silent in ((), ("not_tested", "unclear")):
        assert not page(*silent)["answered"] and "Gems" in page(*silent)["why_not_answered"]
    assert page("supports", "null")["answer"].count("Gems") == 2  # one sentence per finding
