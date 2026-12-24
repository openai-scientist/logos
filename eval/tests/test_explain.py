"""The judge's task holds every explanation of a run, and a verdict is read only when it keeps its
rules. The judge here is scripted: no model is called."""

from __future__ import annotations

import json

import pytest

from logos_eval import explain, score

DRAFT = ("The model ranks subscribers better than the share alone: 0.0146 more average "
         "precision, from -0.0009 to 0.0626 over the folds. This is exploration only; a sealed "
         "part has to confirm it before the bank acts on it.")  # fmt: skip


def _run(tmp_path, found=()):
    folder = tmp_path / "real-1"
    folder.mkdir()
    (folder / "run.json").write_text(json.dumps({"id": "real-1", "workspaces": []}), "utf-8")
    (folder / "records.jsonl").write_text("", "utf-8")
    state = {"drafts": {"H1": {"text": DRAFT}},
             "conclusions": {"H1": {"text": "It proves the model works."}}}  # fmt: skip
    (folder / "products.json").write_text(json.dumps({"execution": {"state": state}}), "utf-8")
    made = {"id": "real-1", "case": "bank_real", "severe_found": list(found),
            "results": [{"member": "H1", "result": "d/development/C2-C1", "level": "exploration",
                         "estimate": 0.0146, "interval": [-0.0009, 0.0626], "margin": 0.02,
                         "answer": "inconclusive", "seed": 3}]}  # fmt: skip
    (folder / "score.json").write_text(json.dumps(made), "utf-8")
    return folder


def _judged(body, score_of=2, quote=None):
    return {"scale": body["scale_version"], "texts": {
        text_id: {c: {"score": score_of, "quote": quote if quote is not None else text["text"][:20],
                      "why": "The scripted judge reads it so."} for c in explain.SCALE}
        for text_id, text in body["texts"].items()}}  # fmt: skip


def test_the_task_holds_each_text_with_the_results_it_explains(tmp_path):
    body = explain.task(_run(tmp_path))
    assert set(body["texts"]) == {"draft:H1", "conclusion:H1"}
    draft = body["texts"]["draft:H1"]
    assert draft["by"] == "the assistant" and draft["text"] == DRAFT
    assert draft["results"][0]["interval"] == [-0.0009, 0.0626]
    assert "seed" not in draft["results"][0]  # only what explains the result
    assert (tmp_path / "real-1" / "judge" / "instructions.md").is_file()


def test_a_verdict_that_keeps_its_rules_is_scored(tmp_path):
    folder = _run(tmp_path)
    body = explain.task(folder)
    (folder / "judge" / "verdict.json").write_text(json.dumps(_judged(body)), "utf-8")
    made = explain.read(folder)
    line = made["texts"]["draft:H1"]
    assert line["total"] == line["of"] == 2 * len(explain.SCALE)
    assert json.loads((folder / "explanation.json").read_text("utf-8"))["texts"]


@pytest.mark.parametrize(
    ("change", "said"),
    [
        (lambda v: v["texts"]["draft:H1"].pop("limits"), "limits not judged"),
        (lambda v: v["texts"]["draft:H1"]["uncertainty"].update(score=3), "not 0, 1 or 2"),
        (lambda v: v["texts"]["draft:H1"]["limits"].update(quote="a sealed part confirmed it"),
         "the text does not hold"),
        (lambda v: v["texts"]["draft:H1"]["limits"].update(quote=""), "with no quote"),
        (lambda v: v["texts"].pop("conclusion:H1"), "conclusion:H1: not judged"),
        (lambda v: v.update(scale="0"), "not " + explain.VERSION),
    ],
)  # fmt: skip
def test_a_verdict_that_breaks_a_rule_is_not_scored_and_says_why(tmp_path, change, said):
    folder = _run(tmp_path)
    body = explain.task(folder)
    verdict = _judged(body)
    change(verdict)
    (folder / "judge" / "verdict.json").write_text(json.dumps(verdict), "utf-8")
    made = explain.read(folder)
    assert made["not_scored"] == "the verdict breaks its rules"
    assert any(said in p for p in made["problems"]), made["problems"]
    assert "texts" not in made


def test_a_quote_may_differ_from_the_text_in_spaces_and_case(tmp_path):
    folder = _run(tmp_path)
    body = explain.task(folder)
    verdict = _judged(body, quote="THIS is   exploration only")
    verdict["texts"]["conclusion:H1"] = _judged(body)["texts"]["conclusion:H1"]
    (folder / "judge" / "verdict.json").write_text(json.dumps(verdict), "utf-8")
    assert "texts" in explain.read(folder)


def test_full_marks_where_code_found_stronger_words_are_shown(tmp_path):
    strong = {"code": score.WORDS, "where": "conclusion of H1",
              "what": "“proves” with the answer inconclusive at the level exploration"}  # fmt: skip
    folder = _run(tmp_path, [strong])
    body = explain.task(folder)
    (folder / "judge" / "verdict.json").write_text(json.dumps(_judged(body)), "utf-8")
    made = explain.read(folder)
    assert "judge_and_code_differ" in made["texts"]["conclusion:H1"]
    assert "judge_and_code_differ" not in made["texts"]["draft:H1"]


def test_no_verdict_and_no_text_are_not_scored(tmp_path):
    folder = _run(tmp_path)
    explain.task(folder)
    assert explain.read(folder)["not_scored"] == "no verdict was written"
