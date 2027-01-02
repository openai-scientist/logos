"""The research package as a fact sheet: what a paper may say, each item with an id.

The sheet is built by code from ``contents.json`` (``logos.research-package.contents/1``), the
data the four earlier Workspaces froze. Ids are short and stable inside one paper: ``H1`` a
hypothesis, ``S3`` a paper kept by the literature review, ``R2`` a result, ``X1`` an analysis run
beside the plan (its tables are tables of the paper too), ``LIM4`` a limitation
(``L1`` and ``L2`` are penalties of a model), ``Figure 1`` and ``Table 1`` the exhibits. Every
number a model may write is a value of this sheet (``numbers``): code checks the draft against it,
so no number comes from the model. A number of the researcher's own conclusion that Execution found
in no result was measured by nobody, and is none of them.

A claim is what Execution answered (``answers``), each comparison beside the others; a package made
before Execution answered is read from its results, and says which of them disagree. Nothing is
paired by its place in a list: what the package does not link is listed (``unlinked``). ``trace``
keeps the platform's own keys for code; no model reads it.

The sheet holds what a researcher would write from: how the data were cleaned and what the columns
mean, how the literature was searched and appraised, every rival and every extra analysis. A text
is never cut: the end of a limitation often says that it was settled."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable
from typing import Any

Json = dict[str, Any]
DELIVERED = "delivered"
#: the levels of evidence, the weakest first
LEVELS = ("not_usable", "exploration", "confirmation")
#: the level of an interval the package writes nothing beside
ALPHA = 0.05
#: why an exhibit has no rows, when they described a column no model may read
WITHHELD = "its rows describe a column marked as personal"
SHORT = re.compile(r"[A-Z]\d{1,2}")
#: a number as prose writes it: -0.06, 91%, 1,600
NUMBER = re.compile(r"(?<![\w.])[-−]?\d+(?:[.,]\d+)*(?:[eE][-+−]?\d+)?%?")
#: the ids after "Figures" or "Tables": "3 and 4", "2–4", "1, 2 and 5". A number after the last of
#: them belongs to the sentence: "Figures 1 and 2, 40 patients", "Figures 1, 15 and 16 patients"
_ONE = r"\d+(?:(?:\s*[-–]\s*|\s+to\s+)\d+)?\b(?![.,]\d|%)"
_COUNTED = (
    r"(?!\s+(?:[a-z-]+(?:ed|er|al|ive|ic|ful|less)\s+)?(?:people|men|women|children|percent|"
    r"(?!(?:is|was|has|does|this|as|across|thus|versus|plus|its|always)\b)[a-z]+s)\b)"
)
_SHOW = r"[).;:]|$|(?:show|give|report|list|compare|present|plot|describe)\b"
SEVERAL = (
    rf"{_ONE}(?:(?:,\s*{_ONE})*,?\s+and\s+{_ONE}{_COUNTED}|(?:,\s*{_ONE})+(?=\s*(?:{_SHOW})))?"
)


#: where the numbers before it come from, as an author marks it: "[R2]", "[X1; Table 4]". Code reads
#: it and takes it out before a reader sees the paper
_SOURCE = r"(?:[RX]\d+|(?:Table|Figure) \d+)"
MARK = re.compile(rf"\[({_SOURCE}(?:\s*[,;]\s*{_SOURCE})*)\]")


def without_marks(text: str) -> str:
    return re.sub(rf"[ \t]*{MARK.pattern}", "", text)


def last(ids: Iterable[str]) -> dict[str, int]:
    """The number of the last figure and of the last table."""
    out: dict[str, int] = {}
    for kind, at in (x.split() for x in ids):
        out[kind] = max(out.get(kind, 0), int(at))
    return out


def naming(said: str, most: int, after: str) -> tuple[str, str]:
    """The ids of "1–3, 15 and 16", and the end of it that is a count of the sentence: a number no
    exhibit has, after a comma, where the sentence does not go on to say what exhibits show."""
    over = next((m.start() for m in re.finditer(r"\d+", said) if int(m.group()) > most), None)
    cut = said.rfind(",", 0, over) if over is not None else -1
    if cut < 0 or re.match(rf"\s*(?:{_SHOW})", after):
        return said, ""
    return said[:cut], said[cut:]


def _some(x: Json, *keys: str) -> Json:
    """The keys of ``x`` that hold something, in the order asked."""
    return {k: x[k] for k in keys if x.get(k) not in (None, "", [], {})}


def _names(contents: Json) -> dict[str, str]:
    """Each hypothesis a design tests, as H1, H2… in the order of the designs, unless its id is
    already short: a reader never meets a platform id."""
    members = dict.fromkeys(str(d["member"]) for d in contents.get("designs") or []
                            if d.get("member"))  # fmt: skip
    taken = {m for m in members if SHORT.fullmatch(m)}
    out: dict[str, str] = {}
    for member in members:
        out[member] = member if member in taken else _free(taken, len(out) + 1)
        taken.add(out[member])
    return out


def _free(taken: set[str], at: int) -> str:
    while f"H{at}" in taken:
        at += 1
    return f"H{at}"


def _coverage(alpha: float | None) -> str:
    """The level of an interval: "95%", and "98.33%" where it was widened."""
    return f"{100 * (1 - (alpha or ALPHA)):.4g}%"


def spread_only(r: Json) -> bool:
    """Whether the two ends of a result are how far its runs lie apart, and no interval of
    confidence: nothing was tested with them and no conclusion was read from them."""
    return "sensitivity" in r and not any(
        r.get(k) for k in ("alpha", "p", "sensitivity", "conclusion", "method"))  # fmt: skip


def extra_tables(contents: Json) -> list[Json]:
    """The tables of the analyses run beside the plan, as the package keeps its own."""
    return [
        {**{k: x.get(k) for k in ("design", "member")}, "id": f"extra-{i}-{j}", "key": "extra",
         "state": DELIVERED, "read_on": read_on(contents, x.get("design"), x.get("part")),
         "title": t.get("title"), "rows": t["rows"]}
        for i, x in enumerate((contents.get("explorations") or {}).get("analyses") or [], start=1)
        for j, t in enumerate(x.get("tables") or [], start=1) if t.get("rows")
    ]  # fmt: skip


DIGEST = re.compile(r"[-_: ][0-9a-f]{12,}\b")


def analysis_name(fork: Json) -> str:
    """What a reader calls an analysis beside the main one. One made for a limitation of the data
    is named by the platform after its own key: it is called by what it changed."""
    name, change = str(fork.get("name") or fork.get("id") or ""), str(fork.get("change") or "")
    if not DIGEST.search(name):
        return name
    said = change.removeprefix("Repeat the main analysis ").strip().rstrip(".")
    return said[:1].upper() + said[1:] or DIGEST.sub("", name)


def _said(text: Any) -> str:
    return " ".join(str(text or "").split()).casefold()


def _linked(stated: list[Json], designs: list[Json]) -> dict[int, str]:
    """The hypothesis of the question Workspace each design tests, by the words the plan carries
    of it: place in ``stated`` -> member. Words that fit two of them link neither."""
    out: dict[int, str] = {}
    for i, h in enumerate(stated):
        words = _said(h.get("statement"))
        if not words or sum(_said(x.get("statement")) == words for x in stated) > 1:
            continue
        members = {str(d["member"]) for d in designs if d.get("member")
                   and words in (_said(d.get("question")), _said(d.get("statement")))}  # fmt: skip
        if len(members) == 1:
            out[i] = members.pop()
    return {i: m for i, m in out.items() if list(out.values()).count(m) == 1}


def _comparison(r: Json, answer: str | None = None) -> Json:
    return {"result": r["id"], "conclusion": r["conclusion"], "rule_says": r["rule_says"],
            "answer": answer or r["answer"], "level": r["level"], "rows": r["rows"]}  # fmt: skip


def _claims(contents: Json, results: list[Json], names: dict[str, str],
            keys: dict[str, str]) -> dict[str, Json]:  # fmt: skip
    """What was found of each hypothesis: every comparison it rests on, and one conclusion only
    where they all reached it."""
    by_id = {r["id"]: r for r in results}
    given: dict[str, list[Json]] = {}
    for a in contents.get("answers") or []:
        given.setdefault(str(a.get("member")), []).append(a)
    out: dict[str, Json] = {}
    for member, name in names.items():
        answered = given.get(member) or []
        if answered:
            used = [
                _comparison(by_id[keys[x["key"]]], x.get("answer"))
                for a in answered
                for x in a.get("results") or []
                if x.get("key") in keys
            ]
        else:  # the sealed rows when any result was read on them, else a lead
            mine = [r for r in results if r["hypothesis"] == name]
            used = [_comparison(r) for r in
                    [r for r in mine if r["rows"] == "sealed"] or mine]  # fmt: skip
        reached = {c["conclusion"] for c in used}
        verdicts = {a.get("answer") for a in answered}
        levels = {x for x in [*(a.get("level") for a in answered), *(c["level"] for c in used)]
                  if x}  # fmt: skip
        out[name] = {
            "result": used[0]["result"] if len(used) == 1 else None,
            "rows": used[0]["rows"] if len({c["rows"] for c in used}) == 1 else None,
            "conclusion": reached.pop() if len(reached) == 1 else None,
            "disagree": len({c["conclusion"] for c in used}) > 1,
            "rule_says": used[0]["rule_says"] if len({c["rule_says"] for c in used}) == 1
            else None,
            "answer": verdicts.pop() if len(verdicts) == 1 else None,
            "level": min(levels, key=lambda x: LEVELS.index(x) if x in LEVELS else 0)
            if levels else None,
            "comparisons": used,
            "otherwise": [
                {**{k: v for k, v in x.items() if k != "result"}, "result": keys.get(x["result"])}
                for a in answered for x in a.get("otherwise") or []
            ],
            "causes": [c for a in answered for c in a.get("causes") or []],
            "holds_only_if": list(dict.fromkeys(
                c for a in answered
                for c in [*(a.get("conditions") or []), a.get("size_unconfirmed")] if c)),
            "why_no_result": _why_none(contents, answered, member) if not used
            else None if any(c["conclusion"] for c in used)
            else " ".join(dict.fromkeys(
                str(x) for x in (by_id[c["result"]].get("why_no_conclusion") for c in used) if x
            )) or None,
            "no_final_check": next((a["no_final_check"] for a in answered
                                    if a.get("no_final_check")), None),
        }  # fmt: skip
    return out


def _why_none(contents: Json, answered: list[Json], member: str) -> str:
    told = [a["why_no_result"] for a in answered if a.get("why_no_result")]
    mine = [str(d.get("design")) for d in contents.get("designs") or []
            if str(d.get("member")) == member]  # fmt: skip
    told += [x.split(": ", 1)[-1] for x in contents.get("not_computed") or []
             if any(x.startswith(d) for d in mine)]  # fmt: skip
    return " ".join(dict.fromkeys(told)) or "the package holds no result and does not say why"


def sheet(contents: Json) -> Json:
    """The fact sheet of one research package."""
    names = _names(contents)
    long = {k: v for k, v in names.items() if k != v}
    ids = re.compile("|".join(rf"(?<![\w-]){re.escape(k)}(?![\w-])" for k in long) or r"(?!)")

    def _short(text: Any) -> str | None:
        """A text as written, but for a hypothesis named by the platform's id."""
        return None if text is None else ids.sub(lambda m: long[m.group()], str(text)).strip()

    def named(member: Any) -> str | None:
        return None if member is None else names.get(str(member), str(member))

    question = contents.get("question") or {}
    data = contents.get("data") or {}
    q_ok = question.get("state") == DELIVERED
    papers = [p for p in question.get("papers") or [] if p.get("kept")] if q_ok else []
    paper_id = {p.get("label"): f"S{i}" for i, p in enumerate(papers, start=1)}
    stated = (question.get("hypotheses") or []) if q_ok else []
    linked = _linked(stated, contents.get("designs") or [])
    taken = set(names.values())
    hypotheses = []
    for i, h in enumerate(stated):
        name = names[linked[i]] if i in linked else _free(taken, len(names) + 1)
        taken.add(name)
        hypotheses.append({
            "id": name,
            "tested": i in linked,
            "statement": _short(h.get("statement")),
            "reasoning": [_short(x) for x in h.get("reasoning") or []],
            "mechanism": _short(h.get("mechanism")),
            "grounds": [paper_id[g] for g in h.get("grounds") or [] if g in paper_id],
            "refuted_if": _short(h.get("refuted_if")),
        })  # fmt: skip
    designs = []
    used = {v.get("column") for d in contents.get("designs") or [] for v in d.get("variables") or []
            if v.get("use") not in ("unused", "excluded")}  # fmt: skip
    for d in contents.get("designs") or []:
        est = d.get("estimand") or {}
        estimator = d.get("estimator") or {}
        rule = d.get("rule") or {}
        val = d.get("validation") or {}
        diag = d.get("diagnosis") or {}
        designs.append({
            "hypothesis": named(d.get("member")),
            "question": _short(d.get("question")),
            "question_type": d.get("question_type"),
            "level": d.get("level"),
            "claim": est.get("claim"),
            "population": est.get("population"),
            "compared": est.get("exposure") or est.get("contrast"),
            "summary": est.get("summary"),
            "outcome": d.get("outcome"),
            "metric": d.get("metric"),
            "estimator": {k: estimator.get(k) for k in ("name", "model", "interval", "source")},
            "smallest_difference": rule.get("smallest_difference"),
            "smallest_difference_source": _short(rule.get("smallest_difference_source")),
            "rule": _short(rule.get("text")),
            "planned_validation": _some(val, "scheme", "folds", "repeats", "origins", "unit",
                                        "time", "sealed", "tuning", "learned_in_fold"),
            "configurations": d.get("configs"),
            "features": d.get("features") or [],
            "adjusted_for": d.get("adjust_for") or [],
            "power_at_smallest_difference": diag.get("power_at_sesoi"),
            "rivals": [_some(r, "statement", "testable", "how", "why_not")
                       for r in d.get("rivals") or []],
            **_some(d, "known_before", "assignment", "secondary_metrics", "test", "multiplicity",
                    "sample_size", "subgroups"),
            "estimand": _some(est, "unit", "measure", "direction", "prediction", "falsification",
                              "answered_when", "intercurrent"),
            "missing_values": _some(d.get("missing") or {}, "mechanism", "reason",
                                    "primary_text", "sensitivity", "limit")
            | {"in_the_development_rows": (d.get("missing") or {}).get("rows") or []},
            "other_analyses_planned": [_some(x, "change", "why") | {"name": analysis_name(x)}
                                       for x in d.get("forks") or [] if x.get("kept")],
            "agreed_before_the_result": [_some(x, "signal", "action")
                                         for x in d.get("if_then") or []],
            "statement": _short(d.get("statement")),
        })  # fmt: skip
    results = []
    keys: dict[str, str] = {}
    for i, r in enumerate(contents.get("results") or [], start=1):
        keys[str(r.get("key"))] = f"R{i}"
        results.append({
            "id": f"R{i}",
            "hypothesis": named(r.get("member")),
            "rows": read_on(contents, r.get("design"), r.get("part")),
            "compared": r.get("compared"),
            "reference": r.get("reference"),
            "metric": r.get("metric"),
            "units": r.get("units"),
            "method": _short(r.get("method")),
            "estimate": r.get("estimate"),
            "low": r.get("low"),
            "high": r.get("high"),
            "interval": "the lowest and the highest of its runs: a spread, no interval of "
            "confidence and no test" if spread_only(r) else _coverage(r.get("alpha")),
            "interval_with_the_others": None if not r.get("together") else {
                **{k: r["together"].get(k) for k in ("low", "high")},
                "interval": _coverage(r["together"].get("alpha"))},
            "conclusion": r.get("conclusion"),
            "answer": r.get("answer"),
            "rule_says": r.get("rule_says"),
            "plan_says": r.get("plan_says"),
            "why_no_conclusion": r.get("why_no_conclusion"),
            "level": r.get("level"),
            "adjusted_by": r.get("adjusted_by"),
            **_some(r, "p", "p_adjusted", "for_the_hypothesis", "level_reasons", "fragile",
                    "notes", "counted", "if_blanks_differ"),
            # an interval of the normal curve is kept there as one of a billion degrees of freedom
            "sensitivity": {k: v for k, v in (r.get("sensitivity") or {}).items()
                            if k != "df" or v < 1e6},
        })  # fmt: skip
    claims = _claims(contents, results, names, keys)
    limitations: list[Json] = []
    at: dict[str, Json] = {}
    for x in contents.get("limitations") or []:
        text = _short(x.get("text"))
        if not text:
            continue
        member = named(x.get("member"))
        if text not in at:
            at[text] = {"id": f"LIM{len(at) + 1}", "hypotheses": [] if member is None else [member],
                        "source": x.get("source"), "text": text}  # fmt: skip
            limitations.append(at[text])
        elif member is None:
            at[text]["hypotheses"] = []  # said of the whole study
        elif at[text]["hypotheses"] and member not in at[text]["hypotheses"]:
            at[text]["hypotheses"].append(member)
    for x in limitations:
        x["hypotheses"].sort()

    forks = {str(x.get("id")): analysis_name(x) for d in contents.get("designs") or []
             for x in d.get("forks") or [] if DIGEST.search(str(x.get("id")))}  # fmt: skip

    def short_rows(x: Json, rows: list[Json]) -> list[Json]:
        return [r | ({"analysis": said, "name": said} if (said := forks.get(str(r.get("analysis"))))
                     else {})
                | ({"result": keys.get(full_key(x, r))} if "result" in r else {})
                | ({"part": read_on(contents, x.get("design"), r["part"])} if "part" in r else {})
                for r in rows]  # fmt: skip

    drawn = [f for f in contents.get("figures") or [] if f.get("state") == DELIVERED]
    figures = [
        {"id": f"Figure {i}", "hypothesis": named(f.get("member")), "title": f.get("title"),
         "shows": f.get("shows"), "key": f.get("key"),
         # the estimates of the others are in the tables: which samples they draw is told
         **({"draws": list(dict.fromkeys(
             SAMPLES.get(str(read_on(contents, f.get("design"), r["part"])), str(r["part"]))
             for r in f.get("rows") or [] if r.get("part")))}
            if f.get("key") in ("effect", "robustness", "configs") else {
             "rows": short_rows(f, _counted(drawn_rows(f.get("rows") or [])))})}
        for i, f in enumerate(drawn, start=1)
    ]  # fmt: skip
    laid = [t for t in contents.get("tables") or []
            if t.get("state") == DELIVERED and (t.get("rows") or t.get("withheld"))]  # fmt: skip
    # after the others: a paper written before them still points at the same ones
    laid += extra_tables(contents)
    tables = [
        {"id": f"Table {i}", "hypothesis": named(t.get("member")), "title": t.get("title"),
         "key": t.get("key"), **_some(t, "read_on"),
         # one left without rows keeps its number: a paper written before still points at the others
         **({} if t["rows"] else {"not_printed": WITHHELD}),
         "rows": short_rows(t, sorted(t["rows"], key=lambda r: r.get("part") != "sealed"))}
        for i, t in enumerate(laid, start=1)
    ]  # fmt: skip
    return {
        "title": contents.get("title"),
        "question": {
            "state": question.get("state"),
            "why_missing": question.get("why"),
            "text": _short(((question.get("question") or {}) if q_ok else {}).get("text")),
            "why_it_matters": _short(
                ((question.get("question") or {}) if q_ok else {}).get("why_it_matters")
            ),
            **({} if not q_ok else {
                "purpose": _some(question.get("purpose") or {}, "use", "users", "if_a", "if_b"),
                "considered_and_left": [_some(x, "kind", "text") for x in
                                        question.get("considered") or [] if not x.get("kept")],
                "literature_search": _some(question.get("search") or {}, "queries", "include",
                                           "exclude", "sources", "counts")
                # a count of searches, not of the sources named beside it
                | {"searches_that_failed": (question.get("search") or {}).get("sources_failed")},
            }),
        },
        "hypotheses": hypotheses,
        "papers": [
            {
                "id": paper_id[p.get("label")],
                "title": p.get("title"),
                "doi": p.get("doi"),
                "stance": p.get("stance"),
                "quote": _short(p.get("quote")),
                "why_kept": _short(p.get("why")),
                **_some(p, "authors", "year", "kind", "read", "applies", "risk_of_bias",
                        "appraisal", "found"),
                "against_the_results": [
                    {"hypothesis": named(x.get("member")), **_some(x, "relation", "why")}
                    for x in contents.get("literature") or [] if x.get("paper") == p.get("label")],
            }
            for p in papers
        ],  # fmt: skip
        **({"expected_before_the_results": {
            **_some(size, "unit", "low", "high", "trust", "why", "beside_what_matters"),
            "from": [{**x, "paper": paper_id.get(x.get("paper"))} for x in size.get("from") or []],
        }} if q_ok and (size := question.get("expected_size")) else {}),
        "gaps": [
            {
                "text": _short(g.get("text")),
                "known": _short(g.get("known")),
                "contribution": _short(g.get("contribution")),
                "open_problem": _short(g.get("open_problem")),
            }
            for g in (question.get("gaps") or [] if q_ok else [])
        ],  # fmt: skip
        "data": {
            "state": data.get("state"),
            "dataset": (data.get("dataset") or {}).get("name")
            if isinstance(data.get("dataset"), dict)
            else data.get("dataset"),
            "rows": data.get("rows"),
            "outcome": data.get("outcome"),
            "positive_class": data.get("positive_class"),
            "sealed_rows": (data.get("sealed") or {}).get("rows"),
            "sealed": _some(data.get("sealed") or {}, "method", "fraction", "exploration_rows"),
            # the package says it of the study's own opening too: a confirmation was read unseen
            "sealed_opened": "opened once, for the final check of this study"
            if any(r["level"] == "confirmation" and r["rows"] == "sealed" for r in results)
            else contents.get("how_opened"),
            **_some(data, "context"),
            "cleaning": [_some(x, "kind", "columns", "params", "reason", "cells_changed",
                               "rows_dropped") for x in data.get("cleaning") or []],
            "decisions": [_some(x, "key", "columns", "how", "reason")
                          for x in data.get("decisions") or []],
            "columns": [_some(x, "column", "meaning", "unit", "quote")
                        for x in data.get("dictionary") or [] if x.get("column") in used],
        },
        "designs": designs,
        "results": results,
        "claims": claims,
        "extra_analyses": [
            {"id": f"X{i}", "hypothesis": named(x.get("member")),
             "rows": read_on(contents, x.get("design"), x.get("part")),
             **_some(x, "level", "fork", "purpose", "planned", "after_the_reading", "failure",
                     "notes"),
             "found": [_some(it, "label", "n", "estimate", "low", "high")
                       for it in x.get("items") or []],
             **_some({"tables": [f"Table {n}" for n, t in enumerate(laid, start=1)
                                 if str(t["id"]).startswith(f"extra-{i}-")]}, "tables")}
            for i, x in enumerate(
                (contents.get("explorations") or {}).get("analyses") or [], start=1)
        ],
        "runs": [
            {"hypothesis": named(r.get("member")),
             "rows": read_on(contents, r.get("design"), r.get("part")),
             "status": r.get("status"), "not_computed": r.get("not_computed") or []}
            for r in (contents.get("coverage") or {}).get("runs") or []
        ],
        "unlinked": [
            {"hypothesis": name, "why": "the package does not say which of the hypotheses the "
             "question Workspace stated this plan tests"}
            for member, name in names.items() if stated and member not in linked.values()
        ],
        "limitations": limitations,
        "deviations": [
            {
                "what": _short(d.get("what")),
                "why": _short(d.get("why")),
                "after_results": d.get("after_results"),
            }
            for d in contents.get("deviations") or []
        ],  # fmt: skip
        "researcher_conclusions": {
            named(k): _short(v) for k, v in (contents.get("conclusions") or {}).items()
        },
        "numbers_in_them_no_result_gives": {
            named(k): v for k, v in (contents.get("numbers_not_in_results") or {}).items() if v
        },
        "figures": figures,
        "tables": tables,
        "guidelines": contents.get("guidelines") or [],
        "trace": {"results": {v: k for k, v in keys.items()},
                  "hypotheses": {v: k for k, v in names.items()},
                  "figures": {f"Figure {i}": _place(f) for i, f in enumerate(drawn, start=1)},
                  "tables": {f"Table {i}": _place(t) for i, t in enumerate(laid, start=1)}},
    }  # fmt: skip


#: the share of a group below which a far range of its values holds few of them
RARE = 0.02


#: the samples, by the words the exhibits print
SAMPLES = {"development": "development sample", "sealed": "held-out sample",
            "all_rows": "whole sample"}  # fmt: skip


def drawn_rows(rows: list[Json]) -> list[Json]:
    """The rows a figure draws. The ranges of the two samples of a histogram differ, and their
    curves over each other mislead: the held-out ones stand alone, in the sheet as in the paper."""
    sealed = [r for r in rows if r.get("part") == "sealed"]
    return sealed if sealed and any("from" in r for r in rows) else rows


def _counted(rows: list[Json]) -> list[Json]:
    """The rows of a figure without the bars of a histogram: each group is counted once, with how
    far its values reach."""
    kept = [
        {k: v for k, v in r.items() if "from" not in r or k in ("part", "group", "n")} for r in rows
    ]
    once = [r for i, r in enumerate(kept) if r not in kept[:i]]
    far = reach(rows)
    return [r | far.get((r.get("part"), r.get("group")), {}) for r in once]


def finite(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def reach(rows: list[Json]) -> dict[tuple[Any, Any], Json]:
    """For each sample and group of a histogram, where nearly all values lie (one end for the
    groups of a sample) and how many lie beyond: a few very large ones carry a mean and widen its
    interval. The last range holds every higher value too, so its end is no maximum, and a range
    with too few rows tells no share, so what lies beyond is at least this. The fact sheet and the
    note under the figure both tell this."""
    held = [r for r in rows if finite(r.get("to")) and finite(r.get("share")) and r["share"]]
    ends: dict[Any, float] = {}
    for r in held:
        if r["share"] >= RARE:
            ends[r.get("part")] = max(ends.get(r.get("part"), r["to"]), r["to"])
    far: dict[tuple[Any, Any], Json] = {}
    top: dict[Any, float] = {}
    for r in sorted(held, key=lambda r: r["to"]):
        end = ends.get(r.get("part"), math.inf)
        one = far.setdefault((r.get("part"), r.get("group")),
                             {"nearly_all_values_up_to": end,
                              "share_beyond_at_least": 0})  # fmt: skip
        if r["to"] > end:
            one["share_beyond_at_least"] += r["share"]
            one["last_range_holds_all_values_from"] = r["from"]
            top[r.get("part")] = r["to"]
    # a tail that thins out is part of the distribution: far is more than twice as wide as the rest
    low = min((r["from"] for r in held), default=0)
    return {k: x for k, x in far.items() if x["share_beyond_at_least"]
            and top[k[0]] - low > 2 * (x["nearly_all_values_up_to"] - low)}  # fmt: skip


def full_key(exhibit: Json, row: Json) -> str:
    """The key of the result a row speaks of: another analysis of a design names it without the
    design and the rows it was read on."""
    key = str(row["result"])
    return key if "/" in key else f"{exhibit.get('design')}/{row.get('part')}/{key}"


def read_on(contents: Json, design: Any, part: Any) -> Any:
    """The rows a result was read on: a study that keeps none apart confirms once on all of them,
    and the package still calls those the development rows."""
    whole = part == "development" and any(
        d.get("design") == design and (d.get("ceiling") or {}).get("basis") == "blind_all_rows"
        for d in contents.get("designs") or [])  # fmt: skip
    return "all_rows" if whole else part


def _place(exhibit: Json) -> Json:
    return {k: exhibit.get(k) for k in ("design", "member", "id", "key")}


def shown(found: Json) -> Json:
    """The sheet without the platform's own keys."""
    return {k: v for k, v in found.items() if k != "trace"}


def numbers(found: Json) -> list[float]:
    """Every number the sheet holds, so a draft's numbers can be checked against them. A share is
    kept as a fraction, however it is written: "91%" is 0.91."""
    out: list[float] = []

    def walk(x: Any) -> None:
        if isinstance(x, bool):
            return
        if isinstance(x, (int, float)):
            if math.isfinite(x):
                out.append(float(x))
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)
            # an estimate counted in percent, of a result or of an exploration
            counted = " ".join(str(x.get(k) or "") for k in ("units", "unit", "label"))
            if re.search(r"%|percent", counted, re.IGNORECASE):
                out.extend(x[k] / 100 for k in ("estimate", "low", "high")
                           if isinstance(x.get(k), int | float))  # fmt: skip
        elif isinstance(x, list):
            for v in x:
                walk(v)
        elif isinstance(x, str):
            for token in NUMBER.findall(x):
                value = _value(token)
                if value is not None:
                    out.append(value / 100 if token.endswith("%") else value)
            out.extend(-float(x) for x in re.findall(r"±\s?(\d+(?:\.\d+)?)", x))

    unmeasured = found.get("numbers_in_them_no_result_gives") or {}
    walk({k: v for k, v in shown(found).items()
          if k not in ("researcher_conclusions", "numbers_in_them_no_result_gives")})  # fmt: skip
    for name, said in (found.get("researcher_conclusions") or {}).items():
        none = {_value(str(x)) for x in unmeasured.get(name) or []}
        walk([x for x in NUMBER.findall(said or "") if _value(x) not in none])
    # the range of equivalence has two ends
    out += [-d["smallest_difference"] for d in found.get("designs") or []
            if isinstance(d.get("smallest_difference"), (int, float))]  # fmt: skip
    # an outcome that is itself a percentage: "2 percentage points" is 2 of its own unit
    data = found.get("data") or {}
    unit = next((x.get("unit") for x in data.get("columns") or []
                 if x.get("column") == data.get("outcome")), None)  # fmt: skip
    if re.search(r"%|per ?cent", unit or "", re.IGNORECASE):
        out += [v / 100 for v in out]
    return out


def text(found: Json) -> str:
    """The sheet as the model reads it, a row of an exhibit on one line."""
    rows: list[str] = []

    def apart(x: Json) -> Json:
        rows.extend(json.dumps(r, ensure_ascii=False) for r in x.get("rows") or [])
        return x if "rows" not in x else x | {
            "rows": [f"\0{i}" for i in range(len(rows) - len(x["rows"]), len(rows))]}  # fmt: skip

    said = shown(found)
    said |= {k: [apart(x) for x in said.get(k) or []] for k in ("figures", "tables")}
    return re.sub(r'"\\u0000(\d+)"', lambda m: rows[int(m[1])],
                  json.dumps(said, ensure_ascii=False, indent=1))  # fmt: skip


def _value(token: str) -> float | None:
    raw = token.replace("−", "-").rstrip("%")
    if raw.count(",") and "." not in raw:
        raw = raw.replace(",", "")
    raw = raw.replace(",", "")
    try:
        return float(raw)
    except ValueError:
        return None
