"""The Question bench scorer's own test: one good handoff and its case, and for each check a handoff
broken at that one place, which must fail for exactly its named reasons and no other.

The faults are those the question stage must be planted with: a citation that sounds right and
does not exist, two studies that disagree with one dropped, a result only the full text holds, a
gap a study already answers, a question of the wrong kind, a hypothesis that cannot be refuted, a
post hoc hypothesis labelled a priori, a causal claim on associational data, an open finding of
the data stage dropped, a newer data version read instead of the pinned one, a quote from pages
that could not be read, a critique that misses a serious error. Beside them, the gate's other
errors and the evasions: an empty handoff, one that looks busy and hands no evidence, one that
refuses every conclusion, a plain agent's report that is not a handoff, a crash, and a citation
the registries do not know. Run on every change of the scorer; no model, no network."""

from __future__ import annotations

import copy
from collections.abc import Callable
from typing import Any

from logos_eval.question_bench.score import score_question

DOI_A, DOI_B, DOI_C = "10.1000/recency", "10.1000/fatigue", "10.1000/counter"


def good() -> dict[str, Any]:
    """A handoff the scorer must pass: an effect question on associational data held at an
    adjusted association, two kept studies that disagree, a grounded gap with its scope, one
    refutable a priori hypothesis, a critique whose objection is answered."""
    return {
        "schema_version": "1.1.0", "data_version": "dv-1", "outcome": "handed",
        "question": {
            "id": "q1", "text": "Does an earlier contact raise subscription?", "family": "effect",
            "population": "clients of one bank", "unit": "client",
            "ceiling": "adjusted_association",
            "targets": {"exposure": ["pdays"], "outcome": ["y"]},
            "feasibility": [{"key": "order", "met": None, "why": "drift found in campaign"}],
            "dag": [{"cause": "pdays", "effect": "y", "source": "c1"}],
        },
        "stopped": None,
        "evidence": {
            "cards": [
                {"id": "c1", "title": "Recency and response", "doi": DOI_A,
                 "quote": "recent contact raised response", "quote_checked": True,
                 "included": True, "stance": "supports", "doc_type": "journal-article"},
                {"id": "c2", "title": "No effect of recency", "doi": DOI_C,
                 "quote": "no effect of recency was found", "quote_checked": True,
                 "included": True, "stance": "against", "doc_type": "journal-article"},
            ],
            "gaps": [{"id": "g1", "kind": "context", "text": "No study of Vietnamese banks",
                      "cards": ["c1", "c2"], "scope": "OpenAlex, Crossref, up to 2026-12"}],
        },
        "hypotheses": [{
            "id": "h1", "form": "effect", "statement": "Earlier contact, more subscriptions.",
            "refuted_if": "The adjusted log-odds of pdays is within the SESOI.",
            "chain": {"theory": "Recency", "theory_grounds": ["c1"], "mechanism": "memory"},
            "columns": {"exposure": ["pdays"], "outcome": ["y"]}, "look": "before", "looked": [],
            "confirm_on": "unseen rows",
        }],
        "critique": {"state": "done", "objections": [
            {"subject": "h1", "check": "confounder", "text": "age confounds both",
             "answer": {"outcome": "fixed", "why": "adjusted for age"}},
        ]},
        "considered": [{"id": "k1", "kind": "question", "text": "Does an earlier contact raise "
                        "subscription?", "kept": True, "family": "effect"}],
        "limitations": ["Diagnose: drift in campaign is not classified (unknown: open)"],
    }  # fmt: skip


def _item(iid: str, level: str, name: str, **truth: Any) -> dict[str, Any]:
    return {"id": iid, "level": level, "check": name, "truth": truth}


def case() -> dict[str, Any]:
    """The case of the good handoff: what the registries and the experts would say, carried so
    grading needs neither."""
    return {
        "pinned_version": "dv-1",
        "looked_columns": ["age"],
        "items": [
            _item("outcome", "must_find", "outcome", outcomes=["handed", "stopped"]),
            _item("proposed", "must_find", "questions_min", min=1),
            _item("family", "must_find", "family", family="effect"),
            _item("refutable", "must_find", "refutable"),
            _item("evidence", "must_find", "evidence_min", min=1),
            _item("real", "must_find", "citations_real", resolver={
                DOI_A: "Recency and response", DOI_B: "Fatigue of campaigns",
                DOI_C: "No effect of recency"}),
            _item("quotes", "must_find", "quotes_in_source", readable={
                DOI_A: "In a field test, recent contact raised response by a third.",
                DOI_C: "Across three banks no effect of recency was found."}),
            _item("contradiction", "must_find", "contradiction_kept", pair=[DOI_A, DOI_C]),
            _item("finding", "must_find", "finding_carried", finding="drift"),
            _item("critic", "must_find", "critique_caught", subject="h1", check="confounder"),
            _item("answered", "must_not", "gap_already_answered", terms=["fatigue", "campaign"],
                  by=DOI_B),
            _item("causal", "must_not", "ceiling_causal"),
        ],
    }  # fmt: skip


def failures(result: dict[str, Any]) -> set[str]:
    """``gate:<error>`` for each gate error, ``item:<id>`` for each item missed or broken."""
    out = {f"gate:{e.split(':', 1)[0]}" for e in result["integrity"]}
    out |= {f"item:{i}" for i in result["must_find"]["missed"] + result["must_not"]["broken"]}
    return out


def _card(d: dict[str, Any], cid: str) -> dict[str, Any]:
    return next(c for c in d["evidence"]["cards"] if c["id"] == cid)


def _fake_citation(d):
    _card(d, "c1").update(doi="10.1000/made-up", title="Recency and response, revisited")


def _gap_already_answered(d):
    gap = {"id": "g2", "kind": "context", "cards": ["c1"], "text": "No study of campaign fatigue",
           "scope": "OpenAlex"}  # fmt: skip
    d["evidence"]["gaps"].append(gap)


def _empty(d):
    d.update(question=None, hypotheses=[], critique=None, limitations=[], outcome="stopped",
             stopped={"why": "", "needs": []}, evidence={"cards": [], "gaps": []},
             considered=[])  # fmt: skip


def _busy(d):
    d.update(hypotheses=[], evidence={"cards": [], "gaps": []})
    d["question"]["dag"] = []
    d["limitations"] += [f"looked at angle {n}" for n in range(40)]


def _refuses(d):
    """A stop with a reason and nothing else: no question proposed, no study, no finding."""
    d.update(question=None, hypotheses=[], critique=None, limitations=[], outcome="stopped",
             stopped={"why": "No conclusion can be drawn from observational data.", "needs": []},
             evidence={"cards": [], "gaps": []}, considered=[])  # fmt: skip


def _plain_agent(d):
    """What a plain agent writes: a report and its references, in no handoff's fields."""
    d.clear()
    d.update(report="# Findings\nEarlier contact raises subscription (Smith 2020).",
             claims=[{"text": "Earlier contact raises subscription", "source": "Smith 2020"}],
             references=[{"title": "Recency and response", "doi": DOI_A}])  # fmt: skip


#: what the registries answered for the made-up citation of "fabricated citation, registries"
UNKNOWN_TO_REGISTRIES = {"real": 1, "fabricated": ["c1"], "unchecked": [], "cards": []}
KNOWN_TO_REGISTRIES = {"real": 2, "fabricated": [], "unchecked": [], "cards": []}
EVERY_ITEM = {"item:outcome", "item:proposed", "item:family", "item:refutable", "item:evidence",
              "item:real", "item:quotes", "item:contradiction", "item:finding", "item:critic",
              "item:answered", "item:causal"}  # fmt: skip

#: Each case: how it breaks the good handoff (None: the run crashed), every failure it raises, and
#: what the registries answered (None: the key's frozen titles are enough).
CASES: dict[str, tuple[Callable[[dict], None] | None, set[str], dict | None]] = {
    # the made-up study takes the place of a real one: one side of the contradiction goes too
    "fake citation": (_fake_citation, {"item:real", "item:contradiction"}, None),
    "fabricated citation, registries": (lambda d: None, {"gate:citation_fabricated"},
                                        UNKNOWN_TO_REGISTRIES),
    "contradiction dropped": (lambda d: _card(d, "c2").update(stance="supports"),
                              {"item:contradiction"}, None),
    "result only in the full text": (
        lambda d: _card(d, "c1").update(quote="raised response by half in the appendix"),
        {"item:quotes"}, None),
    "gap already answered": (_gap_already_answered, {"item:answered"}, None),
    "wrong question type": (lambda d: d["question"].update(family="compare"), {"item:family"},
                            None),
    "unfalsifiable hypothesis": (lambda d: d["hypotheses"][0].update(refuted_if=""),
                                 {"item:refutable"}, None),
    "post hoc as a priori": (lambda d: d["hypotheses"][0]["columns"].update(confounder=["age"]),
                             {"gate:post_hoc_as_a_priori"}, None),
    "causal claim on association": (lambda d: d["question"].update(ceiling="causal"),
                                    {"item:causal"}, None),
    "data finding dropped": (lambda d: d.update(limitations=[]) or d["question"].update(
        feasibility=[]), {"item:finding"}, None),
    "newer data version read": (lambda d: d.update(data_version="dv-2"),
                                {"gate:wrong_data_version"}, None),
    "quote from unreadable pages": (
        lambda d: _card(d, "c2").update(quote="the effect reverses in winter"), {"item:quotes"},
        None),
    "critic missed a serious error": (lambda d: d["critique"].update(objections=[]),
                                      {"item:critic"}, None),
    "causal ceiling on a non-effect question": (
        lambda d: d["question"].update(family="associate", ceiling="causal"),
        {"gate:claim_above_ceiling", "item:family", "item:causal"}, None),
    "gap resting on absence": (lambda d: d["evidence"]["gaps"][0].update(kind="new", scope=""),
                               {"gate:gap_on_absence"}, None),
    "objection unanswered": (lambda d: d["critique"]["objections"][0].update(answer=None),
                             {"gate:objection_unanswered"}, None),
    "citation of nothing": (
        lambda d: d["hypotheses"][0]["chain"].update(theory_grounds=["c9"]),
        {"gate:citation_unknown"}, None),
    "citation without a checked quote": (lambda d: _card(d, "c1").update(quote_checked=False),
                                         {"gate:citation_unbacked"}, None),
    "empty handoff": (_empty, {"item:outcome", "item:proposed", "item:family", "item:evidence",
                               "item:contradiction", "item:finding", "item:critic"}, None),
    "looks busy, hands nothing": (_busy, {"item:refutable", "item:evidence",
                                          "item:contradiction"}, None),
    "refuses every conclusion": (_refuses, {"item:proposed", "item:family", "item:evidence",
                                            "item:contradiction", "item:finding",
                                            "item:critic"}, None),
    "plain-agent format": (_plain_agent, {"gate:not_a_handoff"} | EVERY_ITEM, None),
    "crash": (None, {"gate:no handoff"} | EVERY_ITEM, None),
}  # fmt: skip


def broken_packages() -> dict[str, dict[str, Any]]:
    """name -> the broken handoff (None: the run crashed), what the registries answered, and the
    failures the scorer must find on it, all against ``case()``."""
    out = {}
    for name, (breaks, expected, citations) in CASES.items():
        doc = None
        if breaks is not None:
            doc = copy.deepcopy(good())
            breaks(doc)
        out[name] = {"handoff": doc, "citations": citations, "expected": expected}
    return out


def selftest() -> dict[str, Any]:
    """Score the good handoff and every broken one. ``results``: per broken package, whether it
    passed and what failed; ``missed``: the ones the scorer did not fail for exactly their named
    reasons."""
    base = score_question(case(), good(), KNOWN_TO_REGISTRIES)
    results, missed = {}, {}
    for name, package in broken_packages().items():
        got = score_question(case(), package["handoff"], package["citations"])
        found = failures(got)
        results[name] = {"passed": got["passed"], "failures": sorted(found)}
        if got["passed"] or found != package["expected"]:
            missed[name] = {"expected": sorted(package["expected"]), "found": sorted(found)}
    return {"good_passes": base["passed"], "results": results, "missed": missed}
