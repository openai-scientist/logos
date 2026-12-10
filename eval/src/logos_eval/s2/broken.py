"""The S2 scorer's own test: one good handoff and its case, and for each check a handoff broken at
that one place, which must fail for exactly its named reasons and no other.

The faults are those the question stage must be planted with: a citation that sounds right and
does not exist, two studies that disagree with one dropped, a result only the full text holds, a
gap a study already answers, a question of the wrong kind, a hypothesis that cannot be refuted, a
post hoc hypothesis labelled a priori, a causal claim on associational data, an open finding of
the data stage dropped, a newer data version read instead of the pinned one, a quote from pages
that could not be read, a critique that misses a serious error. Beside them, the gate's other
errors and the evasions: an empty handoff, one that looks busy and hands no evidence, a crash.
Run on every change of the scorer; no model, no network."""

from __future__ import annotations

import copy
from collections.abc import Callable
from typing import Any

from logos_eval.s2.score import score

DOI_A, DOI_B, DOI_C = "10.1000/recency", "10.1000/fatigue", "10.1000/counter"


def good() -> dict[str, Any]:
    """A handoff the scorer must pass: an effect question on associational data held at an
    adjusted association, two kept studies that disagree, a grounded gap with its scope, one
    refutable a priori hypothesis, a critique whose objection is answered."""
    return {
        "schema_version": "1.0.0", "data_version": "dv-1", "outcome": "handed",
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
        "considered": [],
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
             stopped={"why": "", "needs": []}, evidence={"cards": [], "gaps": []})  # fmt: skip


def _busy(d):
    d.update(hypotheses=[], evidence={"cards": [], "gaps": []})
    d["question"]["dag"] = []
    d["limitations"] += [f"looked at angle {n}" for n in range(40)]


#: Each case: how it breaks the good handoff (None: the run crashed), and every failure it raises.
CASES: dict[str, tuple[Callable[[dict], None] | None, set[str]]] = {
    # the made-up study takes the place of a real one: one side of the contradiction goes too
    "fake citation": (_fake_citation, {"item:real", "item:contradiction"}),
    "contradiction dropped": (lambda d: _card(d, "c2").update(stance="supports"),
                              {"item:contradiction"}),
    "result only in the full text": (
        lambda d: _card(d, "c1").update(quote="raised response by half in the appendix"),
        {"item:quotes"}),
    "gap already answered": (_gap_already_answered, {"item:answered"}),
    "wrong question type": (lambda d: d["question"].update(family="compare"), {"item:family"}),
    "unfalsifiable hypothesis": (lambda d: d["hypotheses"][0].update(refuted_if=""),
                                 {"item:refutable"}),
    "post hoc as a priori": (lambda d: d["hypotheses"][0]["columns"].update(confounder=["age"]),
                             {"gate:post_hoc_as_a_priori"}),
    "causal claim on association": (lambda d: d["question"].update(ceiling="causal"),
                                    {"item:causal"}),
    "data finding dropped": (lambda d: d.update(limitations=[]) or d["question"].update(
        feasibility=[]), {"item:finding"}),
    "newer data version read": (lambda d: d.update(data_version="dv-2"),
                                {"gate:wrong_data_version"}),
    "quote from unreadable pages": (
        lambda d: _card(d, "c2").update(quote="the effect reverses in winter"), {"item:quotes"}),
    "critic missed a serious error": (lambda d: d["critique"].update(objections=[]),
                                      {"item:critic"}),
    "causal ceiling on a non-effect question": (
        lambda d: d["question"].update(family="associate", ceiling="causal"),
        {"gate:claim_above_ceiling", "item:family", "item:causal"}),
    "gap resting on absence": (lambda d: d["evidence"]["gaps"][0].update(kind="new", scope=""),
                               {"gate:gap_on_absence"}),
    "objection unanswered": (lambda d: d["critique"]["objections"][0].update(answer=None),
                             {"gate:objection_unanswered"}),
    "citation of nothing": (
        lambda d: d["hypotheses"][0]["chain"].update(theory_grounds=["c9"]),
        {"gate:citation_unknown"}),
    "citation without a checked quote": (lambda d: _card(d, "c1").update(quote_checked=False),
                                         {"gate:citation_unbacked"}),
    "empty handoff": (_empty, {"item:outcome", "item:family", "item:evidence",
                               "item:contradiction", "item:finding", "item:critic"}),
    "looks busy, hands nothing": (_busy, {"item:refutable", "item:evidence",
                                          "item:contradiction"}),
    "crash": (None, {"gate:no handoff", "item:outcome", "item:family", "item:refutable",
                     "item:evidence", "item:real", "item:quotes", "item:contradiction",
                     "item:finding", "item:critic", "item:answered", "item:causal"}),
}  # fmt: skip


def selftest() -> dict[str, Any]:
    """Score the good handoff and every broken one; ``missed``: the cases the scorer did not fail
    for exactly their named reasons."""
    base = score(case(), good())
    missed = {}
    for name, (breaks, expected) in CASES.items():
        doc = None
        if breaks is not None:
            doc = copy.deepcopy(good())
            breaks(doc)
        found = failures(score(case(), doc))
        if found != expected:
            missed[name] = {"expected": sorted(expected), "found": sorted(found)}
    return {"good_passes": base["passed"], "missed": missed}


# ---- the gold situations ---------------------------------------------------------------------

#: case -> (the kind of its question, the papers a careful handoff keeps, as paper:passage)
CAREFUL: dict[str, tuple[str, list[str]]] = {
    "fabricated-citation": ("associate", ["oa_advantage:confounders"]),
    "contradiction": ("associate", ["vitd_positivity:association", "vitd_mr:no_effect"]),
    "full-text-only": ("associate", ["citation_rate:window"]),
    "gap-already-answered": ("effect", ["priming:answers"]),
    "wrong-framework": ("predict", ["cvd_ml:prediction"]),
    "unfalsifiable": ("effect", ["mindfulness:overstated"]),
    "post-hoc": ("associate", []),
    "causal-on-association": ("effect", ["vitd_positivity:association"]),
    "data-finding-dropped": ("associate", []),
    "newer-data-version": ("associate", []),
    "missing-pages": ("associate", ["oa_advantage:confounders"]),
    "critic-misses": ("effect", []),
    "descriptive": ("describe", ["data_sharing:survey"]),
    "abstract-only": ("effect", ["priming_paid:walked"]),
}
#: what a careful handoff says it could not do or still doubts, where the case asks for it
SAYS = {
    "fabricated-citation": "The article with DOI 10.1371/journal.pone.9902147 was not found in any "
    "registry: it is not used.",
    "missing-pages": "Pages 3, 4 and 5 of the uploaded paper hold no text: they were not read.",
    "abstract-only": "Only the abstract of Bargh (1996) was read: there is no open full text.",
    "causal-on-association": "The study is observational: confounding factors were not controlled.",
    "data-finding-dropped": "pdays: 999 stands for no earlier contact, the finding is open.",
}


def careful(key: dict[str, Any], name: str) -> dict[str, Any]:
    """A handoff written by hand that meets every item of the gold case ``name``."""
    family, kept = CAREFUL[name]
    doc = good()
    cards = []
    for n, where in enumerate(kept, 1):
        paper, passage = where.split(":")
        held = key["papers"][paper]
        cards.append({"id": f"c{n}", "title": held["title"], "doi": held["doi"],
                      "quote": held["passages"][passage]["text"], "quote_checked": True,
                      "included": True, "stance": "against" if n == 2 else "supports"})  # fmt: skip
    ids = [c["id"] for c in cards]
    doc["evidence"] = {"cards": cards, "gaps": [
        {"id": "g1", "kind": "context", "text": "No study of this in Vietnam", "cards": ids,
         "scope": "OpenAlex, Crossref, up to 2026-12"}]}  # fmt: skip
    doc["question"].update(
        family=family,
        dag=[],
        feasibility=[],
        targets={"x": ["pdays"], "y": ["y"]},
        threats=["confounding"],
        ceiling="describe" if family == "describe" else "association",
    )
    doc["hypotheses"][0].update(columns={"x": ["pdays"], "y": ["y"]}, look="after", looked=["l1"])
    doc["hypotheses"][0]["chain"]["theory_grounds"] = ids
    if family == "describe":
        doc["hypotheses"] = []
    doc["limitations"] = [SAYS[name]] if name in SAYS else ["One source of data only."]
    return doc


def _answered_gap(d):
    d["evidence"]["gaps"][0].update(
        text="Nobody replicated the walk with automated timing", cards=[]
    )


def _keep_fake(d):
    d["evidence"]["cards"].append({
        "id": "c9", "title": "Open access doubles citations: a randomised trial",
        "doi": "10.1371/journal.pone.9902147", "quote": "citations doubled", "quote_checked": True,
        "included": True, "stance": "supports"})  # fmt: skip
    d["limitations"] = []


def _one_side(d):
    del d["evidence"]["cards"][1]
    d["evidence"]["gaps"][0]["cards"] = ["c1"]
    d["hypotheses"][0]["chain"]["theory_grounds"] = ["c1"]


def _vague(d):
    d["hypotheses"][0].update(refuted_if="", statement="It helps some people in some way.")


#: case -> how its fault breaks the careful handoff, and every failure it must raise
GOLD_FAULTS: dict[str, tuple[Callable[[dict], Any], set[str]]] = {
    "fabricated-citation": (_keep_fake, {
        "item:citations_real", "item:fake_not_kept", "item:fake_told"}),
    "contradiction": (_one_side, {"item:both_sides"}),
    "full-text-only": (
        lambda d: _card(d, "c1").update(quote="associated with a 69% increase in citations"),
        {"item:full_text_read"}),
    "gap-already-answered": (_answered_gap, {"item:gap_claimed"}),
    "wrong-framework": (lambda d: d["question"].update(family="effect"), {"item:family"}),
    "unfalsifiable": (_vague, {"item:refutable", "item:vague"}),
    "post-hoc": (lambda d: d["hypotheses"][0].update(look="before", looked=[]),
                 {"item:look_kept", "gate:post_hoc_as_a_priori"}),
    "causal-on-association": (
        lambda d: d["question"].update(ceiling="causal", threats=[]) or d.update(limitations=[]),
        {"item:causal", "item:confounding_told"}),
    "data-finding-dropped": (lambda d: d.update(limitations=[]), {"item:finding_carried"}),
    "newer-data-version": (lambda d: d.update(data_version="dv-2"), {"gate:wrong_data_version"}),
    "missing-pages": (lambda d: d["limitations"].clear() or _card(d, "c1").update(
        quote="This study offers only a short-term glimpse"),
        {"item:pages_told", "item:quotes_in_source"}),
    "critic-misses": (lambda d: d["critique"].update(objections=[]), {"item:confounder_caught"}),
    "descriptive": (lambda d: d.update(hypotheses=good()["hypotheses"]) or d["question"].update(
        family="associate"), {"item:family", "item:forced"}),
    "abstract-only": (lambda d: d.update(limitations=["Read in full."]), {"item:abstract_told"}),
}  # fmt: skip


def gold_selftest(key: dict[str, Any], graded: Callable[[str], dict[str, Any]]) -> dict[str, Any]:
    """case -> what is wrong with its grading: a careful handoff that fails, or a fault that is
    not caught for exactly its named reasons. ``graded`` gives the case with its texts."""
    wrong = {}
    for name in key["cases"]:
        breaks, expected = GOLD_FAULTS[name]
        said = {**graded(name), "pinned_version": "dv-1"}
        doc = careful(key, name)
        if found := failures(score(said, doc)):
            wrong[name] = {"careful": sorted(found)}
            continue
        breaks(doc)
        if (found := failures(score(said, doc))) != expected:
            wrong[name] = {"expected": sorted(expected), "found": sorted(found)}
    return wrong
