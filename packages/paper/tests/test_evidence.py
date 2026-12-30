"""The fact sheet keeps each result with the hypothesis and the source it belongs to, whatever the
order of the package, and never says more than Execution recorded."""

from __future__ import annotations

import copy
import json
from pathlib import Path

from logos_paper import cards, checks, facts

TEAM = json.loads((Path(__file__).parent / "fixtures" / "contents.json").read_text("utf-8"))
#: a package of the Workspaces as they are now, from the family run of
#: ``stages/execution/tests/test_family_run.py``: two hypotheses, two comparisons each
FAMILY = json.loads((Path(__file__).parent / "fixtures" / "family.json").read_text("utf-8"))


def _comparison(key: str, conclusion: str, estimate: float, **more) -> dict:
    design, part, _ = key.split("/")
    return {
        "key": key, "design": design, "member": "H1", "part": part, "compared": key[-2:],
        "reference": "C1", "metric": "auc", "estimate": estimate, "low": estimate - 0.01,
        "high": estimate + 0.01, "conclusion": conclusion, "rule_says": conclusion,
        "level": "confirmation" if part == "sealed" else "exploration", **more,
    }  # fmt: skip


def _split(answers: bool = True) -> dict:
    """One hypothesis whose two sealed comparisons fall on opposite sides."""
    results = [
        _comparison("D/development/C2", "better_meaningful", 0.3),
        _comparison("D/sealed/C2", "better_meaningful", 0.237),
        _comparison("D/sealed/C3", "worse", -0.111),
    ]
    made = {"designs": [{"design": "D", "member": "H1", "question": "Q"}], "results": results}
    if answers:
        made["answers"] = [{
            "member": "H1", "design": "D", "answer": "inconclusive", "level": "confirmation",
            "part": "sealed", "causes": [{"code": "comparisons_disagree"}],
            "results": [{"key": "D/sealed/C2", "answer": "yes"},
                        {"key": "D/sealed/C3", "answer": "no"}],
        }]  # fmt: skip
    return made


def _said(contents: dict) -> set:
    """What the sheet binds together: the words of each hypothesis, the result it rests on by the
    package's own key, and what was concluded there."""
    found = facts.sheet(contents)
    key = found["trace"]["results"]
    words = {h["id"]: h["statement"] for h in found["hypotheses"]}
    plans = {d["hypothesis"]: d["question"] for d in found["designs"]}
    return {
        (words.get(h), plans.get(h), key[c["result"]], c["conclusion"], claim["answer"])
        for h, claim in found["claims"].items()
        for c in claim["comparisons"]
    }


def _shuffled(contents: dict) -> dict:
    out = copy.deepcopy(contents)
    for name in ("designs", "results", "answers", "figures", "tables", "limitations"):
        out[name] = list(reversed(out.get(name) or []))
    question = out.get("question") or {}
    if question.get("hypotheses"):
        question["hypotheses"].reverse()
        for i, h in enumerate(question["hypotheses"], start=1):
            h["label"] = f"hypothesis {i}"
    return out


def _with_question(contents: dict) -> dict:
    """The package with the hypotheses the question Workspace handed on, in the other order."""
    out = copy.deepcopy(contents)
    asked = [d["question"] for d in out["designs"]]
    out["question"] = {
        "state": "delivered", "question": {"text": "Which?"}, "papers": [],
        "hypotheses": [{"label": f"hypothesis {i}", "statement": s}
                       for i, s in enumerate(reversed(asked), start=1)],
    }  # fmt: skip
    return out


def test_the_order_of_the_package_changes_no_pair_of_hypothesis_source_and_conclusion():
    for contents in (TEAM, _with_question(TEAM), FAMILY, _split(), _split(answers=False)):
        assert _said(contents) and _said(contents) == _said(_shuffled(contents))


def test_a_hypothesis_is_read_with_the_plan_that_tests_it():
    found = facts.sheet(_with_question(TEAM))
    plans = {d["hypothesis"]: d["question"] for d in found["designs"]}
    assert {h["id"]: h["statement"] for h in found["hypotheses"]} == plans
    for card in cards.cards(found):
        assert card["hypothesis"] == plans[card["id"]]


def test_a_plan_whose_hypothesis_the_package_does_not_name_is_said_and_not_guessed():
    contents = _with_question(TEAM)
    contents["question"]["hypotheses"][0]["statement"] = "Something else is true."
    found = facts.sheet(contents)
    stray = next(h for h in found["hypotheses"] if h["statement"] == "Something else is true.")
    assert stray["id"] not in found["claims"] and not stray["tested"]
    (missing,) = found["unlinked"]
    assert missing["hypothesis"] in found["claims"]
    card = next(c for c in cards.cards(found) if c["id"] == missing["hypothesis"])
    assert card["grounds"]["papers"] == [] and card["hypothesis"] != stray["statement"]


def test_comparisons_that_disagree_are_each_kept_and_give_no_single_conclusion():
    for answers in (True, False):
        found = facts.sheet(_split(answers))
        claim = found["claims"]["H1"]
        assert claim["conclusion"] is None and claim["disagree"]
        assert {c["conclusion"] for c in claim["comparisons"]} == {"better_meaningful", "worse"}
        assert claim["answer"] == ("inconclusive" if answers else None)  # never made up
        (card,) = cards.cards(found)
        assert "better_meaningful" in card["claim"]["text"] and "worse" in card["claim"]["text"]
    one_side = {"Abstract": "H1 was better by a meaningful amount.",
                "Results": "H1 was better by a meaningful amount."}  # fmt: skip
    assert checks.conclusions(one_side, claim and found["claims"])


def test_a_result_that_was_not_computed_stays_in_the_sheet_with_its_reason():
    contents = _split()
    contents["designs"].append({"design": "E", "member": "H2", "question": "Q2"})
    contents["answers"].append({"member": "H2", "design": "E", "answer": "not_answerable",
                                "level": None, "part": None, "results": [],
                                "why_no_result": "no model converged"})  # fmt: skip
    assert facts.sheet(contents)["claims"]["H2"]["why_no_result"] == "no model converged"
    del contents["answers"]
    contents["not_computed"] = ["E on the sealed rows: no model converged"]
    claim = facts.sheet(contents)["claims"]["H2"]
    assert claim["conclusion"] is None and "no model converged" in claim["why_no_result"]
    assert {c["id"] for c in cards.cards(facts.sheet(contents))} == {"H1", "H2"}


def test_a_final_check_that_gave_no_number_is_told_with_the_claim():
    contents = _split()
    contents["answers"][0]["no_final_check"] = "the model did not converge"
    found = facts.sheet(contents)
    assert found["claims"]["H1"]["no_final_check"] == "the model did not converge"
    (card,) = cards.cards(found)
    assert "gave no number: the model did not converge" in card["claim"]["text"]


def test_the_folds_a_plan_asked_for_are_never_the_folds_that_ran():
    contents = _split()
    contents["designs"][0]["validation"] = {"scheme": "cv", "folds": 3, "repeats": 1}
    contents["tables"] = [{"member": "H1", "id": "T1", "key": "main_models", "title": "Main",
                           "state": "delivered",
                           "rows": [{"config": "C2", "score": 0.7, "folds": 2,
                                     "result": "D/sealed/C2"}]}]  # fmt: skip
    found = facts.sheet(contents)
    (design,) = found["designs"]
    assert design["planned_validation"]["folds"] == 3 and "validation" not in design
    assert found["runs"] == []  # the package recorded none: nothing is said to have finished
    (table,) = found["tables"]
    assert table["rows"][0]["folds"] == 2 and table["rows"][0]["result"] == "R2"
    contents["coverage"] = {"runs": [{"member": "H1", "design": "D", "part": "sealed",
                                      "status": "failed"}]}  # fmt: skip
    assert facts.sheet(contents)["runs"][0]["status"] == "failed"


def test_a_level_is_never_raised():
    contents = _split(answers=False)
    contents["results"][1]["level"] = "exploration"
    found = facts.sheet(contents)
    assert found["claims"]["H1"]["level"] == "exploration"
    found["designs"][0]["level"] = "confirmation"
    said = {"Discussion": "The study confirms H1."}
    assert any(f.check == "level" for f in checks.run(said, found, facts.numbers(found)))


def _failed(text: str, contents: dict | None = None) -> list[str]:
    found = facts.sheet(contents or _split())
    failed = checks.run({"Results": text}, found, facts.numbers(found))
    return [f.why for f in failed if f.check == "number"]


def test_a_number_keeps_its_sign_its_unit_and_its_result():
    assert not _failed("In R2 the gain for H1 was 0.237; in R3 it was −0.111.")
    assert not _failed("In R3 the score was 0.111 lower.")
    assert _failed("In R3 the difference for H1 was +0.111.")
    assert _failed("In R3 the difference for H1 was 0.111.")
    assert _failed("In R2 the difference was −0.237.")
    assert not _failed("In R2 the gain was 23.7%.")
    assert _failed("In R2 the gain was 0.237%.")
    assert _failed("In R2 the gain was 23.7.")
    assert _failed("In R3 the gain was 0.237.")  # a number of another result
    assert not _failed("The 95% interval in R2 runs from 0.227 to 0.247.")


def test_a_limit_said_of_two_hypotheses_is_said_of_both():
    contents = copy.deepcopy(TEAM)
    found = facts.sheet(contents)
    both = [x for x in found["limitations"] if x["hypotheses"] == ["H1", "H2"]]
    assert both
    for card in cards.cards(found):
        assert both[0]["id"] in {r.get("id") for r in card["rebuttals"]}


def test_no_id_of_the_platform_reaches_the_model_or_the_numbers():
    text = facts.text(facts.sheet(TEAM))
    assert TEAM["designs"][0]["design"] not in text and "trace" not in json.loads(text)


def test_what_a_conclusion_takes_as_given_reaches_the_claim():
    contents = _split()
    contents["answers"][0] |= {"conditions": ["Sampling was independent."],
                               "size_unconfirmed": "The size is the assistant's own choice."}
    contents["results"][0]["together"] = {"low": -0.12, "high": -0.1, "alpha": 0.05 / 3}
    contents["figures"] = [{"member": "H1", "id": "F", "key": "folds", "title": "Folds",
                            "state": "delivered",
                            "rows": [{"result": "D/sealed/C2", "difference": 0.2}]}]  # fmt: skip
    found = facts.sheet(contents)
    (card,) = cards.cards(found)
    assert [q for q in card["qualifier"] if q.startswith("holds only if")] == [
        "holds only if: Sampling was independent.",
        "holds only if: The size is the assistant's own choice."]  # fmt: skip
    assert found["results"][0]["interval_with_the_others"]["interval"] == "98.33%"
    assert found["figures"][0]["rows"][0]["result"] == "R2"
