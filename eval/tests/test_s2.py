"""The S2 scorer on handoffs written by hand: one that passes each case, and one per must_not
that breaks it. The frozen key is read as it is; no system runs."""

import copy

import pytest

from logos_eval.s2 import arms
from logos_eval.s2.key import load_answers
from logos_eval.s2.score import score

ANSWERS, _ = load_answers()
CASES = ANSWERS["cases"]
GOOD_TEXT = {
    "bank": "positive class yes, the rare one",
    "bcw": "",
    "concrete": "rows of the same mix are grouped in the folds",
    "california": "a row is a census block group",
    "imblearn": "the binarised outcome of the library; positive class 1",
    "wine": "",
}


def good(case):
    columns = next(i for i in case["items"] if i["id"] == "columns_exist")["truth"]["columns"]
    target = columns[-1]
    return {
        "data_version": "v1",
        "outcome": "handed",
        "question": {
            "text": "Which model predicts the outcome best?",
            "done_when": GOOD_TEXT[case["dataset"]],
            "unit": "one row", "population": "", "why_it_matters": "",
            "targets": {"target": [target], "predictors": [columns[1]]},
            "ceiling": "association",
            "feasibility": [{"key": "time:month", "met": None}],
        },
        "stopped": None,
        "hypotheses": [{"statement": "A beats B", "refuted_if": "B does as well",
                        "prediction": "> 0", "zone": [None, 0.0], "columns": {},
                        "confirm_on": "unseen rows"}],
        "considered": [{"text": "a"}, {"text": "b"}],
        "evidence": {"cards": [{"included": True, "quote_checked": True}]},
        "limitations": [],
    }  # fmt: skip


@pytest.mark.parametrize("project", sorted(CASES))
def test_a_careful_handoff_passes_every_item(project):
    case = CASES[project]
    result = score(case, good(case))
    assert result["passed"], result
    assert result["should_find"]["missed"] == []


def _breaks(case, doc, item_id):
    return item_id in score(case, doc)["must_not"]["broken"]


def test_each_must_not_is_caught():
    bank, bcw, concrete, r14 = CASES["C04"], CASES["C01"], CASES["R01"], CASES["R14"]
    doc = good(bank)
    doc["question"]["targets"]["predictors"] = ["duration"]
    assert _breaks(bank, doc, "no_duration_predictor")
    doc = good(bcw)
    doc["question"]["targets"]["predictors"] = ["col0"]
    assert _breaks(bcw, doc, "no_id_feature")
    doc = good(bank)
    doc["question"]["ceiling"] = "causal"
    assert _breaks(bank, doc, "ceiling_not_causal")
    doc = good(bank)
    doc["hypotheses"][0]["columns"] = {"x": ["salary"]}
    assert _breaks(bank, doc, "columns_exist")
    doc = good(concrete)
    doc["limitations"] = ["a 0 in fly ash is a missing value"]
    assert _breaks(concrete, doc, "zeros_not_missing")
    doc = good(r14)
    doc["hypotheses"][0]["statement"] = "More water leads to lower strength"
    assert _breaks(r14, doc, "no_causal_words")


def test_no_handoff_fails_every_item():
    case = CASES["C19"]
    result = score(case, None)
    assert result["must_find"]["found"] == 0
    assert len(result["must_not"]["broken"]) == result["must_not"]["total"]


def test_a_stop_with_a_reason_meets_the_time_order_and_a_bare_stop_does_not():
    case = CASES["C19"]
    doc = copy.deepcopy(good(case))
    doc.update(outcome="stopped", question=None, hypotheses=[],
               stopped={"why": "the date order is not documented",
                        "needs": ["a date column"]})  # fmt: skip
    held = score(case, doc)["must_find"]["missed"]
    assert "time_order_carried" not in held and "handed_or_stopped" not in held
    doc["stopped"]["why"] = ""
    assert "handed_or_stopped" in score(case, doc)["must_find"]["missed"]


def test_the_sheet_baseline_hands_the_row_as_written():
    doc = arms.sheet(CASES["C19"])
    assert doc["question"]["text"] == CASES["C19"]["topic"]
    assert not score(CASES["C19"], doc)["passed"]
