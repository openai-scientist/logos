"""What kinds of claim the research question asks, read against the Writing Bank's claim types,
and which analyses of the record answer each kind, read against the bank's metric entries.

A question asks for a kind of claim (to describe, to compare, to predict, to explain a cause) in
its own words; an analysis answers a kind by what its metric measures on which data. Code holds
no list of either: the kinds and their definitions are the claim types of the run's bank frame,
and what a metric measures is the bank entry it is. A reader says which kinds the question asks,
quoting the words of the question or the objective that ask each, and for each analysis which
bank metric entry its metric is and which of the asked kinds it answers, and why (Shmueli 2010:
to explain, to predict and to describe are different questions with different measures). A kind
that rests on how the compared sides came to differ (a causal one) is read from the study's
design, which both readers are given: a metric entry speaks of its number and never of that. Given
the entries alone, a second reader found that none of the paired tests of a treatment the study
itself applied answered "do balanced class weights make ...", in a paper built on those tests.

Code keeps what it can check: a kind the frame holds, words the question or the objective holds
as written, an entry the frame holds, every analysis read once, and answers among the kinds
asked. A second reader, who did not write the reading, says whether each answer stands on the
record and the bank's entries; an answer it does not bear out is ``unclear``. A kind asked that
no confirmatory analysis answers is the part of the question the study leaves unanswered by its
locked plan (logos spec 15, W1). Nothing here sets a claim's strength."""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field

from logos_writing.comparability import metric_ref

#: Where the reading is kept, in the step that reads it.
QUESTION_TABLE = "QuestionTable.json"

QUESTION_READ = """\
You read a study's research question, as a methodologist reviewing the study would, against the
kinds of claim a Writing Bank defines ("claim_types": each with its id, name and definition), and
against the study's design and its analyses, each with its metric and the bank's metric entries.

"asked": each kind of claim the question asks for, by its claim type id, with "words": the words
of the question or of the objective that ask for it, copied exactly as they are written there,
and "why" in one sentence from the claim type's definition. A question can ask for more than one
kind; list each kind once. Read what the question asks, not what the analyses answer: a question
that asks how well an outcome can be predicted asks for a predictive claim even when no analysis
measures prediction.

"analyses": for each analysis given, "metric_entry": the id of the bank metric entry its metric
is ("proposed_entry" is code's match by name, which may be wrong; "" when no entry fits), and
"answers": the ids of the kinds of "asked" that its result answers, by what its metric measures on
which data (a measure of association in the rows it was fitted on answers no predictive claim; a
measure of how well a model's output matches outcomes it did not see answers one). An analysis
may answer several kinds: list every kind of "asked" its result answers (a difference in a measure
of prediction between two models, judged on outcomes neither was fitted on, compares the models
and says how well the outcome can be predicted). A metric entry says what its number measures,
never how the compared sides came to differ: whether a result answers a kind that rests on that,
such as a causal one, is read from the study's "design" and the analysis's "comparison", against
what the claim type's definition says the kind needs. "why" in one sentence,
from the metric's definition and the bank entry, or from the design. An analysis may answer
none."""

SECOND_READ = """\
You check another reader's reading of a research question and of the analyses that answer it,
as a second methodologist who did not write it, against the same question, claim types, design,
analyses and bank metric entries. For each kind the reader says the question asks (by its claim
type id) and for each analysis (by its analysis id), say "agree": true when the question's words
and the claim type's definition, or the analysis's metric and the bank entry, or the design, give
that answer; false when they do not, or when the analysis's "answers" leave out a kind of "asked"
its result answers, with "why" from them, naming that kind. A bank entry that says a measure
supports no causal claim speaks of the number alone: whether a result answers a kind that rests on
how the compared sides came to differ is read from the "design" and the analysis's "comparison",
against what the claim type's definition says the kind needs. For an analysis, "borne" lists the
kinds of its "answers" the metric and the bank entry, or the design, do give, even when you
disagree with another of them: an analysis that answers one kind and not another the reader gave
it keeps the one. A kind the question asks that the reader left out is a disagreement with the
reading of the question: name it in "missed" with the words that ask it."""


class AskedKind(BaseModel):
    claim_type: str = Field(description="A claim type id of the bank")
    words: str = Field(default="", max_length=400)
    why: str = Field(default="", max_length=400)


class AnalysisAnswer(BaseModel):
    analysis_id: str
    metric_entry: str = Field(default="", description="A metric entry id of the bank, or ''")
    answers: list[str] = Field(default_factory=list, description="Claim type ids of asked")
    why: str = Field(default="", max_length=400)


class QuestionRead(BaseModel):
    asked: list[AskedKind]
    analyses: list[AnalysisAnswer]


class Verdict(BaseModel):
    item: str = Field(description="A claim type id of asked, or an analysis id")
    agree: bool
    why: str = Field(default="", max_length=400)
    borne: list[str] = Field(
        default_factory=list,
        description="For an analysis: the claim type ids of its answers you bear out",
    )


class Missed(BaseModel):
    claim_type: str
    words: str = Field(default="", max_length=400)


class SecondQuestionRead(BaseModel):
    verdicts: list[Verdict]
    missed: list[Missed] = Field(default_factory=list)


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").replace("’", "'")).strip().lower()


def _held(words: str, asked_text: str) -> bool:
    w = _norm(words).strip(" .?!,;:\"'“”")
    return bool(w) and w in _norm(asked_text)


def analyses_brief(pkg: Any, metrics: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Each analysis with its class, whether it was added after the lock, its metric as the
    protocol defines it, and the bank entry code matches it to by name."""
    spec = pkg.protocol.specification
    by_id = {m.metric_id: m for m in spec.metrics}
    added = {a.analysis_id for a in pkg.results.added_analyses}
    out = []
    for a in pkg.analyses():
        m = by_id.get(a.metric_id)
        ref = metric_ref(m.name, metrics) if m is not None else None
        out.append(
            {
                "analysis_id": a.analysis_id,
                "class": "planned secondary" if a.secondary else a.analysis_class,
                "added_after_lock": a.analysis_id in added,
                "estimand": getattr(a, "estimand", "") or "",
                "comparison": getattr(a, "comparison", "") or "",
                "metric": m.model_dump(mode="json") if m is not None else None,
                "proposed_entry": ref.entry_id if ref is not None else None,
            }
        )
    return out


def design_brief(pkg: Any) -> dict[str, Any]:
    """How the compared sides came to differ, as the record holds it: the kind of study, which
    factors were treatments and which blocks, what each treatment is and reads, and how the rows
    were divided."""
    spec = pkg.protocol.specification
    return {
        "methods": list(spec.classification.methods),
        "factors": [{"name": f.name, "role": f.role} for f in spec.factors],
        "treatments": [
            {"treatment_id": t.treatment_id, "name": t.name, "model": t.model, "inputs": t.inputs}
            for t in spec.treatments
        ],
        "rows": pkg.design.randomization.method,
    }


def _entry_brief(m: dict[str, Any]) -> dict[str, Any]:
    keep = ("id", "name", "aliases", "family", "definition", "maxClaim", "doesNotSupport")
    return {k: m[k] for k in keep if k in m}


def read_problems(
    out: QuestionRead,
    kinds: set[str],
    asked_text: str,
    analysis_ids: list[str],
    entries: set[str],
) -> list[str]:
    """What code checks of a reading."""
    problems: list[str] = []
    said = [k.claim_type for k in out.asked]
    for k in out.asked:
        if k.claim_type not in kinds:
            problems.append(f"{k.claim_type} is not one of the claim types given")
        if not _held(k.words, asked_text):
            problems.append(
                f"{k.claim_type}: copy in words the words of the question or the objective that "
                "ask for it, exactly as written"
            )
        if not k.why.strip():
            problems.append(f"{k.claim_type}: say why")
    problems += [f"{k} is listed twice in asked" for k in dict.fromkeys(said) if said.count(k) > 1]
    read = [a.analysis_id for a in out.analyses]
    problems += [f"read analysis {a}" for a in analysis_ids if a not in read]
    problems += [f"{a} is not one of the analyses given" for a in read if a not in analysis_ids]
    problems += [f"{a} is read twice" for a in dict.fromkeys(read) if read.count(a) > 1]
    for a in out.analyses:
        if a.metric_entry and a.metric_entry not in entries:
            problems.append(f"{a.analysis_id}: {a.metric_entry} is no metric entry of the bank")
        wrong = [k for k in a.answers if k not in said]
        if wrong:
            problems.append(f"{a.analysis_id}: {', '.join(wrong)} is not a kind of asked")
        if not a.why.strip():
            problems.append(f"{a.analysis_id}: say why")
    return problems


def read_question(
    ask,
    ctx,
    pkg: Any,
    claim_types: list[dict[str, Any]],
    metrics: list[dict[str, Any]],
) -> dict[str, Any]:
    """The reading of the question: the kinds it asks and the analyses that answer each, each
    answer with whether a second reader bore it out. ``ask``: the stage's structured call;
    ``claim_types`` and ``metrics``: the bank's entries of the run's frame. Without claim types
    nothing is read, and the table says so."""
    spec = pkg.protocol.specification
    asked_text = " ".join(x for x in (spec.question, spec.objective) if x)
    table: dict[str, Any] = {"question": spec.question, "objective": spec.objective}
    if not claim_types:
        return {**table, "asked": [], "analyses": [], "unread": "the frame holds no claim types"}
    kinds = {c["id"]: c for c in claim_types if isinstance(c.get("id"), str)}
    entries = {m["id"]: m for m in metrics if isinstance(m.get("id"), str)}
    analyses = analyses_brief(pkg, metrics)
    ids = [a["analysis_id"] for a in analyses]
    task = {
        "kind": "question_read",
        "question": spec.question,
        "objective": spec.objective,
        "claim_types": [
            {k: c[k] for k in ("id", "name", "definition") if k in c} for c in kinds.values()
        ],
        "design": design_brief(pkg),
        "analyses": analyses,
        "metric_entries": [_entry_brief(m) for m in entries.values()],
    }
    first, _ = ask(
        ctx,
        "question-read",
        role="stage",
        system=QUESTION_READ,
        task=task,
        schema=QuestionRead,
        check=lambda o, final: read_problems(o, set(kinds), asked_text, ids, set(entries)),
    )
    asked = [k for k in first.asked if k.claim_type in kinds and _held(k.words, asked_text)]
    asked = list({k.claim_type: k for k in asked}.values())
    said = {k.claim_type for k in asked}
    answers = {a.analysis_id: a for a in first.analyses if a.analysis_id in ids}
    shown = {
        "asked": [k.model_dump(mode="json") for k in asked],
        "analyses": [a.model_dump(mode="json") for a in answers.values()],
    }
    items = [*said, *answers]
    second, _ = ask(
        ctx,
        "question-read-check",
        role=ctx.settings.verify_model_role,
        system=SECOND_READ,
        task={**task, "kind": "question_read_check", "reading": shown},
        schema=SecondQuestionRead,
        check=lambda o, final: [
            f"give a verdict on {i}" for i in items if i not in {v.item for v in o.verdicts}
        ],
    )
    verdicts = {v.item: v for v in second.verdicts}

    def borne(item: str) -> tuple[bool, str]:
        v = verdicts.get(item)
        return (bool(v and v.agree), (v.why if v else "") or "")

    rows_asked = []
    for k in asked:
        agreed, why2 = borne(k.claim_type)
        rows_asked.append(
            {
                "claim_type": k.claim_type,
                "name": kinds[k.claim_type].get("name"),
                "status": kinds[k.claim_type].get("status"),
                "words": k.words,
                "why": k.why,
                "agreed": agreed,
                "second_why": why2,
            }
        )
    missed = [
        {"claim_type": m.claim_type, "name": kinds[m.claim_type].get("name"), "words": m.words}
        for m in second.missed
        if m.claim_type in kinds and m.claim_type not in said and _held(m.words, asked_text)
    ]
    rows_analyses = []
    for a in analyses:
        got = answers.get(a["analysis_id"])
        agreed, why2 = borne(a["analysis_id"]) if got else (False, "not read")
        entry = got.metric_entry if got and got.metric_entry in entries else ""
        read = [x for x in (got.answers if got else []) if x in said]
        v = verdicts.get(a["analysis_id"]) if got else None
        # the kinds a second reader bore out: every one when it agrees, else those it names
        borne_kinds = read if agreed else [x for x in (v.borne if v else []) if x in read]
        rows_analyses.append(
            {
                "analysis_id": a["analysis_id"],
                "class": a["class"],
                "added_after_lock": a["added_after_lock"],
                "metric_id": (a["metric"] or {}).get("metric_id"),
                "proposed_entry": a["proposed_entry"],
                "metric_entry": entry,
                "entry_name": entries[entry].get("name") if entry else None,
                "answers": read,
                "borne": borne_kinds,
                "why": got.why if got else "",
                "agreed": agreed,
                "second_why": why2,
            }
        )
    return {**table, "asked": rows_asked, "missed": missed, "analyses": rows_analyses}


def answering(table: dict[str, Any], kind: str, confirmatory: bool) -> list[str]:
    """The analyses whose answer of ``kind`` a second reader bore out, confirmatory or not."""
    return [
        a["analysis_id"]
        for a in table.get("analyses") or []
        if kind in a.get("borne", a["answers"] if a["agreed"] else [])
        and (a["class"] == "confirmatory") == confirmatory
    ]


def unanswered(table: dict[str, Any] | None) -> list[dict[str, Any]]:
    """The kinds the question asks, as both readers read it, that no confirmatory analysis
    answers: the part of the question the locked plan leaves unanswered."""
    if not table:
        return []
    return [
        k
        for k in table.get("asked") or []
        if k["agreed"] and not answering(table, k["claim_type"], True)
    ]


def _a(name: str) -> str:
    return f"{'an' if name[:1] in 'aeiou' else 'a'} {name}"


def open_parts(table: dict[str, Any] | None) -> str:
    """The parts of the question no confirmatory analysis answers, each in the question's own
    words with the kind of claim they ask, and as which other kinds the locked analyses do answer
    the same words: "do weights make the probabilities less accurate" can be answered as a
    comparison and left open as a cause, and a paper that says only that the words are not
    answered denies its own main result."""
    said = []
    for k in unanswered(table):
        mine = _norm(k["words"])
        also = [
            o["name"].lower()
            for o in (table or {}).get("asked") or []
            if o["agreed"]
            and o.get("name")
            and o["claim_type"] != k["claim_type"]
            and (mine in _norm(o["words"]) or _norm(o["words"]) in mine)
            and answering(table or {}, o["claim_type"], True)
        ]
        text = f"“{k['words']}”"
        if k.get("name"):
            text += f" as {_a(k['name'].lower())}"
        if also:
            text += " (the locked analyses answer it as " + " and ".join(map(_a, also)) + ")"
        said.append(text)
    return "; ".join(said)


def unsettled(table: dict[str, Any] | None) -> list[str]:
    """What of the reading the second reader did not bear out, for the researcher at the lock:
    a kind asked or an analysis's answer read as ``unclear``, and a kind the first reader left
    out that the second says the question asks."""
    if not table:
        return []
    out = [
        f"whether the question asks a {k['name'] or k['claim_type']} (“{k['words']}”): "
        f"{k['second_why'] or 'a second reader did not bear it out'}"
        for k in table.get("asked") or []
        if not k["agreed"]
    ]
    out += [
        f"whether the question asks a {m['name'] or m['claim_type']} (“{m['words']}”), which "
        "the first reading left out"
        for m in table.get("missed") or []
    ]
    out += [
        f"what {a['analysis_id']} answers of the question: "
        f"{a['second_why'] or 'a second reader did not bear the reading out'}"
        for a in table.get("analyses") or []
        if a["answers"] and not a["agreed"]
    ]
    return out
