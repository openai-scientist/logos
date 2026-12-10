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


def test_a_citation_is_fabricated_when_its_doi_is_unknown_or_names_another_work():
    from logos_eval.s2 import literature

    doc = {"evidence": {"cards": [
        {"id": "C1", "title": "Sleep and memory in adults", "doi": "10.1/real"},
        {"id": "C2", "title": "A study that does not exist", "doi": "10.1/none"},
        {"id": "C3", "title": "Sleep and memory in adults", "doi": "10.1/other"},
        {"id": "C4", "title": "No doi here", "doi": None},
    ]}}  # fmt: skip
    found = {"10.1/real": "Sleep and Memory in Adults: a review", "10.1/none": None,
             "10.1/other": "Concrete strength under load"}  # fmt: skip
    got = literature.citations(doc, found.get)
    assert got == {"real": 1, "fabricated": ["C2", "C3"], "no_doi": 1}
    assert literature.citations(None, found.get) == {"real": 0, "fabricated": [], "no_doi": 0}


def test_kappa_is_one_on_agreement_and_zero_at_chance():
    from logos_eval.s2.literature import kappa

    assert kappa([("effect", "effect"), ("describe", "describe")]) == 1.0
    assert kappa([("a", "a"), ("a", "b"), ("b", "a"), ("b", "b")]) == 0.0
    assert kappa([]) is None


def test_the_expert_packet_reads_back_as_kappa_and_precision_at_10(tmp_path):
    import csv

    from logos_eval.s2 import literature

    doc = {"outcome": "handed", "question": {"family": "effect"},
           "evidence": {"cards": [{"id": f"C{i}", "title": f"t{i}", "doi": None}
                                  for i in range(12)]}}  # fmt: skip
    rows = [{"case": "C01", "handoff": doc}, {"case": "C02", "handoff": None}]
    cases = {"C01": {"topic": "one"}, "C02": {"topic": "two"}}
    path = literature.write_packet(rows, cases, tmp_path)
    assert literature.from_labels(path)["family_labelled"] == 0
    with path.open(encoding="utf-8") as f:
        lines = list(csv.DictReader(f))
    assert sum(x["kind"] == "card" for x in lines) == literature.TOP_K
    for x in lines:
        if x["kind"] == "family":
            x["expert_family"] = "effect" if x["case"] == "C01" else "none"
        elif x["item"] in ("C0", "C1", "C2"):
            x["relevant"] = "1"
        else:
            x["relevant"] = "0"
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(lines[0]))
        w.writeheader()
        w.writerows(lines)
    got = literature.from_labels(path)
    assert got["kappa"] == 1.0 and got["family_labelled"] == 2
    assert got["precision_at_10"] == 0.3 and got["precision_cases"] == 1


def test_the_topics_tier_holds_all_sixty_projects_frozen():
    from logos_eval.s2.key import TOPICS_DIR

    topics, _ = load_answers(TOPICS_DIR)
    assert len(topics["cases"]) == 60
    assert all(c["topic"] and c["items"] for c in topics["cases"].values())


def test_a_hypothesis_outside_the_four_forms_fails_the_topics_key():
    from logos_eval.s2.key import TOPICS_DIR

    case = next(iter(load_answers(TOPICS_DIR)[0]["cases"].values()))
    good = {"outcome": "handed", "question": {"family": "effect", "threats": ["confounding"]},
            "considered": [{"kind": "question", "family": "effect"},
                           {"kind": "hypothesis", "form": "effect"}],
            "hypotheses": [{"form": "effect", "refuted_if": "the CI holds 0"}],
            "evidence": {"cards": [{"included": True, "quote_checked": True}]}}  # fmt: skip
    assert score(case, good)["passed"]
    odd = copy.deepcopy(good)
    odd["hypotheses"][0]["form"] = "direction"
    assert score(case, odd)["must_find"]["missed"] == ["forms"]
    bare = copy.deepcopy(good)
    bare["question"]["threats"] = []
    assert score(case, bare)["should_find"]["missed"] == ["rivals"]


def test_the_sheet_runs_on_a_topic_in_words():
    from logos_eval.s2.key import TOPICS_DIR

    case = next(iter(load_answers(TOPICS_DIR)[0]["cases"].values()))
    assert arms.sheet({**case, "words_only": True})["question"]["text"] == case["topic"]


def test_a_stop_that_proposed_nothing_fails_the_topics_key():
    from logos_eval.s2.key import TOPICS_DIR

    case = next(iter(load_answers(TOPICS_DIR)[0]["cases"].values()))
    empty = {"outcome": "stopped", "stopped": {"why": "no data", "needs": []}, "considered": []}
    assert score(case, empty)["must_find"]["missed"] == ["proposed"]
    odd = {**empty, "considered": [{"kind": "question", "family": "effect"},
                                   {"kind": "hypothesis", "form": "direction"}]}  # fmt: skip
    assert score(case, odd)["must_find"]["missed"] == ["forms"]


def test_a_question_that_takes_no_hypothesis_is_not_faulted_for_refutability():
    from logos_eval.s2.key import TOPICS_DIR

    case = next(iter(load_answers(TOPICS_DIR)[0]["cases"].values()))
    explore = {"outcome": "handed", "question": {"family": "explore"}, "hypotheses": [],
               "considered": [{"kind": "question", "family": "explore"}]}  # fmt: skip
    assert "refutable" not in score(case, explore)["must_find"]["missed"]
    effect = {**explore, "question": {"family": "effect", "threats": ["x"]}}
    assert "refutable" in score(case, effect)["must_find"]["missed"]


def test_a_rerun_of_some_cases_replaces_only_their_rows(tmp_path, monkeypatch):
    import json

    from logos_eval.s2 import run as runner

    calls = iter(range(1000))

    def one(system, model, sha, tier, repeat, project, case):
        doc = None
        return {"system": system, "model": model, "repeat": repeat, "case": project,
                "dataset": "", "commit": f"c{next(calls)}", "scorer": "", "answers": sha,
                "tier": tier, "seconds": 0.0, "error": None, "run": None, "handoff": doc,
                "score": runner.score(case, doc)}  # fmt: skip

    monkeypatch.setattr(runner, "_one", one)
    monkeypatch.setattr(runner, "_literature_lines", lambda *a: [])
    runner.run("logos", tmp_path, 1, "topics")
    before = {r["case"]: r["commit"] for r in map(json.loads, (tmp_path / "results.jsonl").open())}
    runner.run("logos", tmp_path, 1, "topics", cases=["I01"])
    after = {r["case"]: r["commit"] for r in map(json.loads, (tmp_path / "results.jsonl").open())}
    assert len(after) == 60 and after.pop("I01") != before.pop("I01") and after == before
    with pytest.raises(runner.BenchError, match="no case Z99"):
        runner.run("logos", tmp_path, 1, "topics", cases=["Z99"])


def test_the_plain_agents_quote_counts_only_when_found_in_the_abstract_it_was_given():
    from logos_eval.s2.plain import parse

    seen = {"10.1/x": {"abstract": "Trees  beat logistic regression on credit data."}}
    answer = 'Here: {"outcome": "handed", "evidence": {"cards": [' \
        '{"doi": "10.1/X", "quote": "trees beat logistic regression"},' \
        '{"doi": "10.1/x", "quote": "deep nets win"},' \
        '{"doi": "10.9/none", "quote": "trees beat"}]}}'
    cards = parse(answer, seen)["evidence"]["cards"]
    assert [c["quote_checked"] for c in cards] == [True, False, False]
    assert parse("no json here", seen) is None


# ---------------------------------------------------------------- the project library measures
from logos_eval.s2 import library as lib  # noqa: E402


def _event(seq, kind, **data):
    return {"seq": seq, "kind": "object.committed", "object_kind": f"question.{kind}",
            "payload": {"data": data}}  # fmt: skip


def test_every_pdf_screened_before_the_first_outside_search_counts_as_in_order():
    events = [
        _event(1, "sourcecard", id="a", file="f1", included=True),
        _event(2, "libraryexclusion", id="x", file="f2"),
        _event(3, "searchrun", id="s"),
        _event(4, "sourcecard", id="b", included=True, related_to_library=["a"]),
        _event(5, "sourcecard", id="c", included=True),
    ]
    got = lib.measures(events, ["f1", "f2"])
    assert got["screened_before_external"] is True
    assert got["connected"] == {"numerator": 2, "denominator": 3, "share": 0.667}


def test_a_pdf_screened_after_the_first_search_is_out_of_order():
    events = [
        _event(1, "sourcecard", id="a", file="f1", included=True),
        _event(2, "searchrun", id="s"),
        _event(3, "sourcecard", id="b", file="f2", included=False),
    ]
    got = lib.measures(events, ["f1", "f2"])
    assert got["screened_before_external"] is False
    assert got["late_or_unscreened"] == ["f2"]


def test_a_link_to_a_set_aside_or_unknown_card_does_not_connect():
    events = [
        _event(1, "sourcecard", id="a", file="f1", included=False),
        _event(2, "sourcecard", id="b", included=True, related_to_library=["a", "zz"]),
    ]
    got = lib.measures(events, ["f1"])
    assert got["connected"]["numerator"] == 0
    assert got["screened_before_external"] is None  # no outside search ran


def test_a_revised_card_counts_once_and_nothing_kept_is_not_applicable():
    events = [
        _event(1, "sourcecard", id="a", file="f1", included=True),
        _event(2, "sourcecard", id="a2", file="f1", included=False, based_on=["a"]),
    ]
    got = lib.measures(events, ["f1"])
    assert got["connected"] == {"numerator": 0, "denominator": 0, "share": None}


def test_the_fixture_pdfs_hold_their_words_and_no_doi():
    import io

    from pypdf import PdfReader

    for _name, words in lib.FIXTURES:
        text = PdfReader(io.BytesIO(lib.pdf(words))).pages[0].extract_text()
        assert "Bench fixture note" in text and "10." not in text
