"""A question that asks a kind of claim no confirmatory analysis answers is a paper that answers
another question unless it says so.

RUN-011B asked "how well can dropout be predicted, and does the first semester's record add to
what is known at enrolment?" and its locked analyses estimated log odds ratios adjusted for the
enrolment record. Which kinds a question asks is read against the bank's claim types, and which
analyses answer each against the bank's metric entries: no list of words or measures in code."""

from __future__ import annotations

import json
from types import SimpleNamespace

from logos_contract.artifacts import ExperimentResultPackage

from logos_writing.evidence import RECORD_WORDED, build_evidence, question_scope
from logos_writing.question_reading import (
    QuestionRead,
    SecondQuestionRead,
    read_problems,
    read_question,
    unanswered,
    unsettled,
)

from .support.data import erp_bytes
from .test_bank_frame import _release

QUESTION = "How well can dropout be predicted at the end of the first semester?"
ASKED = "how well can dropout be predicted"
CTX = SimpleNamespace(settings=SimpleNamespace(verify_model_role="review"))


def _pkg(confirmatory_predicts: bool, exploratory_predicts: bool) -> ExperimentResultPackage:
    data = json.loads(erp_bytes())
    spec = data["protocol"]["specification"]
    spec["question"] = QUESTION
    spec["metrics"].append(
        {
            "metric_id": "lor",
            "name": "log_odds_ratio of dropout",
            "definition": "the log odds ratio of dropout per unit of the exposure",
            "unit": "log odds ratio",
            "direction": "lower",
            "aggregation": "one value",
            "granularity": "rows",
            "primary": False,
            "valid_min": None,
            "valid_max": None,
        }
    )
    for a in spec["analyses"]:
        if a["analysis_class"] == "confirmatory" and not confirmatory_predicts:
            a["metric_id"] = "lor"
        if a["analysis_class"] != "confirmatory" and not exploratory_predicts:
            a["metric_id"] = "lor"
    for c in data["results"]["comparisons"]:
        analysis = next(a for a in spec["analyses"] if a["analysis_id"] == c["analysis_id"])
        c["metric_id"] = analysis["metric_id"]
    return ExperimentResultPackage.model_validate(data)


def _bank() -> tuple[list[dict], list[dict]]:
    collections = _release()["collections"]
    return collections["claim-types"], collections["metrics"]


def _ask(first: dict | None = None, agree: bool = True, missed: list | None = None, seen=None):
    """A reader that answers as the stored reading, or reads the question as predictive and each
    analysis as answering it when its metric is no odds ratio; a second reader that agrees."""

    def ask(ctx, name, *, role, system, task, schema, check):
        if seen is not None:
            seen.append((name, task))
        if schema is QuestionRead:
            out = first or {
                "asked": [{"claim_type": "ct.predictive", "words": ASKED, "why": "it asks it"}],
                "analyses": [
                    {
                        "analysis_id": a["analysis_id"],
                        "metric_entry": a["proposed_entry"] or "",
                        "answers": []
                        if a["proposed_entry"] in (None, "met.odds-ratio")
                        else ["ct.predictive"],
                        "why": "by what its metric measures",
                    }
                    for a in task["analyses"]
                ],
            }
            parsed = schema.model_validate(out)
            return parsed, check(parsed, True)
        items = [k["claim_type"] for k in task["reading"]["asked"]]
        items += [a["analysis_id"] for a in task["reading"]["analyses"]]
        verdicts = [{"item": i, "agree": agree, "why": "the words say otherwise"} for i in items]
        return schema.model_validate({"verdicts": verdicts, "missed": missed or []}), []

    return ask


def _read(pkg, **kw) -> dict:
    kinds, metrics = _bank()
    return read_question(_ask(**kw), CTX, pkg, kinds, metrics)


def test_a_question_answered_by_a_confirmatory_analysis_owes_nothing():
    pkg = _pkg(confirmatory_predicts=True, exploratory_predicts=True)
    reading = _read(pkg)
    assert reading["asked"][0]["agreed"] and unanswered(reading) == []
    assert question_scope(pkg, reading) is None


def test_with_only_exploratory_analyses_answering_it_the_part_is_cited_as_exploratory():
    pkg = _pkg(confirmatory_predicts=False, exploratory_predicts=True)
    found = question_scope(pkg, _read(pkg))
    assert found is not None and found.kind == "question_scope"
    assert found.section == "limitations" and "exploratory" in found.what
    assert f"“{ASKED}”" in found.what  # the question's own words, not a word list's
    assert found.requires and all(f"{{{{{k}}}}}" in found.what for k in found.requires[0])


def test_a_part_nothing_answers_is_said_to_be_unanswered():
    pkg = _pkg(confirmatory_predicts=False, exploratory_predicts=False)
    found = question_scope(pkg, _read(pkg))
    assert found is not None and found.requires == []
    assert "does not answer that part of the question" in found.what


def test_a_question_read_as_asking_no_kind_nothing_answers_owes_nothing():
    pkg = _pkg(confirmatory_predicts=False, exploratory_predicts=False)
    none_asked = {"asked": [], "analyses": []}
    first = {
        **none_asked,
        "analyses": [
            {"analysis_id": a.analysis_id, "why": "it answers nothing asked"}
            for a in pkg.analyses()
        ],
    }
    assert question_scope(pkg, _read(pkg, first=first)) is None
    # without a reading, nothing is owed: no list of words stands in for it
    assert question_scope(pkg) is None


def test_a_reading_the_second_reader_does_not_bear_out_is_put_to_the_researcher():
    pkg = _pkg(confirmatory_predicts=False, exploratory_predicts=False)
    reading = _read(pkg, agree=False)
    assert not reading["asked"][0]["agreed"]
    assert question_scope(pkg, reading) is None
    assert any("whether the question asks" in u for u in unsettled(reading))
    # a kind the first reader left out, that the second says the question asks, is shown too
    first = {
        "asked": [],
        "analyses": [{"analysis_id": a.analysis_id, "why": "x"} for a in pkg.analyses()],
    }
    missed = [{"claim_type": "ct.predictive", "words": ASKED}]
    left = _read(pkg, first=first, missed=missed)
    assert any("first reading left out" in u for u in unsettled(left))


def test_code_checks_the_words_the_kinds_the_entries_and_every_analysis():
    pkg = _pkg(confirmatory_predicts=True, exploratory_predicts=True)
    kinds, metrics = _bank()
    ids = [a.analysis_id for a in pkg.analyses()]
    out = QuestionRead.model_validate(
        {
            "asked": [
                {"claim_type": "ct.predictive", "words": "how accurately", "why": "x"},
                {"claim_type": "ct.made-up", "words": ASKED, "why": "x"},
            ],
            "analyses": [
                {"analysis_id": ids[0], "metric_entry": "met.none", "answers": ["ct.causal"]},
            ],
        }
    )
    text = f"{QUESTION} {pkg.protocol.specification.objective}"
    found = read_problems(out, {k["id"] for k in kinds}, text, ids, {m["id"] for m in metrics})
    assert any("exactly as written" in p for p in found)
    assert any("ct.made-up is not one of" in p for p in found)
    assert any("met.none is no metric entry" in p for p in found)
    assert any("ct.causal is not a kind of asked" in p for p in found)
    assert all(any(f"read analysis {i}" in p for p in found) for i in ids[1:])


def test_the_reader_is_given_the_banks_claim_types_and_metric_entries_and_codes_match():
    seen: list = []
    pkg = _pkg(confirmatory_predicts=True, exploratory_predicts=True)
    kinds, metrics = _bank()
    read_question(_ask(seen=seen), CTX, pkg, kinds, metrics)
    (name, task), (name2, _) = seen
    assert (name, name2) == ("question-read", "question-read-check")
    assert {c["id"] for c in task["claim_types"]} == {k["id"] for k in kinds}
    assert {m["id"] for m in task["metric_entries"]} == {m["id"] for m in metrics}
    assert all("proposed_entry" in a for a in task["analyses"])
    # without the bank's claim types nothing is read and nothing is owed
    empty = read_question(_ask(), CTX, pkg, [], metrics)
    assert empty["asked"] == [] and empty["unread"] and question_scope(pkg, empty) is None


def test_the_scope_is_worded_from_the_record():
    assert "question_scope" in RECORD_WORDED
    SecondQuestionRead.model_validate({"verdicts": []})


def test_the_introduction_says_which_part_of_the_question_the_paper_answers():
    from logos_writing.steps.axis import seed
    from logos_writing.tokens import token_keys

    for explored, said in ((True, "exploratory"), (False, "unanswered")):
        pkg = _pkg(confirmatory_predicts=False, exploratory_predicts=explored)
        st = {s.statement_id: s for s in seed(build_evidence(pkg, _read(pkg)), [])}
        assert st["Q1"].text == QUESTION  # the question as asked stays as it was
        scope = st["O-scope"]
        assert scope.type == "objective" and said in scope.text
        assert f"does not answer by a confirmatory analysis “{ASKED}”" in scope.text
        assert token_keys(scope.text) == []  # the Introduction names results without values
    pkg = _pkg(confirmatory_predicts=True, exploratory_predicts=True)
    assert "O-scope" not in {s.statement_id for s in seed(build_evidence(pkg, _read(pkg)), [])}


def test_both_readers_are_told_an_analysis_may_answer_several_kinds():
    from logos_writing.question_reading import QUESTION_READ, SECOND_READ

    first = " ".join(QUESTION_READ.split())
    assert 'list every kind of "asked" its result answers' in first
    assert 'leave out a kind of "asked" its result answers' in " ".join(SECOND_READ.split())


def test_an_answer_a_second_reader_bears_out_stands_beside_one_it_does_not():
    """A second reader who disagrees that a comparison also answers the predictive kind still
    bears out its comparative answer: that kind is answered, the other stays unsettled."""
    from logos_writing.question_reading import answering, unanswered, unsettled

    table = {
        "asked": [
            {"claim_type": "ct.predictive", "name": "Predictive", "words": "at", "agreed": True},
            {"claim_type": "ct.comparative", "name": "Comparative", "words": "add", "agreed": True},
        ],
        "missed": [],
        "analyses": [
            {"analysis_id": "A2", "class": "confirmatory", "answers": ["ct.predictive"],
             "borne": ["ct.predictive"], "agreed": True, "second_why": ""},
            {"analysis_id": "A4", "class": "confirmatory",
             "answers": ["ct.comparative", "ct.predictive"], "borne": ["ct.comparative"],
             "agreed": False, "second_why": "it does not show the forest's own AUC"},
        ],
    }  # fmt: skip
    assert answering(table, "ct.comparative", True) == ["A4"]
    assert unanswered(table) == []
    assert any("A4" in line for line in unsettled(table))


def test_a_causal_kind_is_read_from_the_design_both_readers_are_given():
    """The merged paper on three benchmarks asked "do balanced class weights make ... less
    accurate". The study gave the weights itself, to one model on the same rows; the second
    reader saw only what a Brier score supports, and said no test answered it."""
    from logos_writing.question_reading import QUESTION_READ, SECOND_READ

    seen: list = []
    pkg = _pkg(confirmatory_predicts=True, exploratory_predicts=True)
    kinds, metrics = _bank()
    read_question(_ask(seen=seen), CTX, pkg, kinds, metrics)
    for _, task in seen:
        design = task["design"]
        assert {"name": "Model and inputs", "role": "treatment"} in design["factors"]
        assert [t["name"] for t in design["treatments"]] == [
            t.name for t in pkg.protocol.specification.treatments
        ]
        assert design["rows"] == pkg.design.randomization.method
        assert all(a["comparison"] for a in task["analyses"])
    for prompt in (QUESTION_READ, SECOND_READ):
        assert "how the compared sides came to differ" in " ".join(prompt.split())


def test_words_answered_as_one_kind_and_open_as_another_are_not_called_unanswered():
    """The paper's own main result must not be denied: the words are answered as a comparison,
    and only the causal kind of them is left open."""
    from logos_writing.question_reading import open_parts
    from logos_writing.steps.axis import scope_sentence

    pkg = _pkg(confirmatory_predicts=False, exploratory_predicts=False)
    table = {
        "asked": [
            {"claim_type": "ct.comparative", "name": "Comparative claim",
             "words": "Do weights make it worse, and is it cheaper", "agreed": True},
            {"claim_type": "ct.causal", "name": "Causal claim",
             "words": "do weights make it worse", "agreed": True},
        ],
        "analyses": [
            {"analysis_id": "A3", "class": "confirmatory", "agreed": False,
             "answers": ["ct.comparative", "ct.causal"], "borne": ["ct.comparative"]},
        ],
    }  # fmt: skip
    said = (
        "“do weights make it worse” as a causal claim (the locked analyses answer it as a "
        "comparative claim)"
    )
    assert open_parts(table) == said
    assert said in question_scope(pkg, table).what and said in scope_sentence(pkg, False, table)
    # nothing else answers those words: only the kind they ask is named
    table["analyses"][0]["borne"] = []
    table["asked"][0]["agreed"] = False
    assert open_parts(table) == "“do weights make it worse” as a causal claim"
