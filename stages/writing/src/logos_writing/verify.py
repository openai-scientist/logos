"""The verifier: every sentence a model wrote is checked against what it rests on, before the
paper can be ready.

A sentence's premises are the values its marks print (with what each value is), the statements
it carries, the verdicts and the study record as code wrote it (Data and Methods). Code rules run
first. Then two separate calls that never see each other: pass A reads the premises first and
asks whether the sentence follows; pass B reads the sentence first and lists every claim in it,
each with the premise it rests on and a verbatim span of that premise, which code checks. A
sentence is kept as ``entailed`` only when the code rules, pass A and every claim of pass B hold.

The verifier is itself tested on every run: code writes false sentences from the paper's own
values (canaries) and mixes them in; one that passes makes the run's verification unreliable.
And a sample of passed sentences is asked again with the premise they rest on removed; one that
still passes does the same. A sentence that fails is rewritten from its problem; one that fails
again is dropped, or kept as ``failed`` when its paragraph has nothing else or the paper without
it breaks a rule it kept, so the paper stays a draft. Nothing the verifier could not check counts
as checked.
"""

from __future__ import annotations

import functools
import hashlib
import json
import random
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Literal

from logos_engine import RunContext
from pydantic import BaseModel, Field

from logos_writing import craft
from logos_writing.argument import Statement
from logos_writing.cards import NOT_REPORTED
from logos_writing.clock import out_of_time
from logos_writing.edits import Faults, broken_form, with_text
from logos_writing.evidence import (
    COMPARED,
    VERDICT_WORDS,
    flag_readings,
    said_by_flag,
    verdict_said,
)
from logos_writing.exhibits import exhibit_of
from logos_writing.limit_weighing import ASIDE_TABLE
from logos_writing.paper import (
    NAMED_ONLY,
    POINTER_GROUP,
    READ_AS_FOUND,
    STORY_ROLES,
    Frame,
    Front,
    Paper,
    Sentence,
    WrittenSection,
    _ack_parts,
    abstract_opening_problems,
    abstract_scope,
    abstract_side_problems,
    abstract_verdict_problems,
    analysis_id_problems,
    analysis_ids,
    free_paragraph,
    front_problems,
    hypothesis_label_problems,
    introduced_hypotheses,
    new_problems,
    one_sentence_problems,
    reviewed_keys,
    reviewed_scope,
    stated_verdicts,
    story_sentence_problems,
    table_title,
)
from logos_writing.parallel import even_parts, side_by_side
from logos_writing.studies import several, with_interval
from logos_writing.style import (
    FUNCTION_WORDS,
    SPECULATION,
    places,
    setting_nouns,
    split_sentences,
    stems,
    strength_of,
    words,
)
from logos_writing.tokens import VALUE_KINDS, cite_keys, printed, render, token_keys
from logos_writing.verbalize import result_sentence as core_result
from logos_writing.verbalize import supplementary_of, without_ids

Check = Literal["code", "entailed", "speculative", "template", "dropped", "failed", "pending"]
KEPT = ("code", "entailed", "speculative", "template", "dropped")
#: Why a sentence of a section written free that did not pass stands in the paper.
FREE_WHY = {
    "ruled": "refused at two looks; it stands on the researcher's recorded ruling",
    "refused": "refused at two looks; kept for the researcher to rule on",
}


@functools.cache
def wide(extra: tuple[str, ...] = ()) -> re.Pattern[str]:
    """Words that widen a claim past the study; a premise must say them too. ``extra``: the
    setting nouns the record states (``setting_nouns``)."""
    where = places(extra)
    return re.compile(
        rf"\b(all|every|always|never|generally|universally|in general|any (?:{where})|"
        rf"other (?:{where})|everywhere)\b",
        re.I,
    )


WIDE = wide()
SPECULATE_SECTIONS = ("discussion", "limitations")
#: A widening word inside a denial ("does not establish ... other institutions") widens nothing.
DENIED = re.compile(
    r"\b(not|no|cannot|never|nor|without|rather than|whether|unknown|untested|beyond)\b", re.I
)
#: A rewrite that talks about the check instead of the study.
META = re.compile(
    r"\b(premises?|shared record|verifier|read-?back)\b|\b[MSRVXBK]:[A-Za-z0-9]", re.I
)


# ---------- what the model answers ----------
class Followed(BaseModel):
    sentence_id: str
    follows: bool
    unsupported: str = Field(default="", description="The words that do not follow, verbatim")


class PassA(BaseModel):
    sentences: list[Followed]


class Support(BaseModel):
    premise: str
    support_span: str


class Claim(BaseModel):
    claim: str
    label: Literal["supported", "contradicted", "insufficient_evidence", "not_assessable"]
    relation: Literal["restate", "aggregate", "compare", "generalize", "explain", "speculate"]
    premise: str = Field(description="The id of the premise the claim rests on, e.g. M:A1 or R:1")
    support_span: str = Field(description="Three or more words copied exactly from that premise")
    also: list[Support] = Field(
        default_factory=list,
        description="For what several cited sources share or where they differ, a range of two "
        "values, or a claim held within a limit: each other premise and its span",
    )


class Claims(BaseModel):
    sentence_id: str
    claims: list[Claim]


class PassB(BaseModel):
    sentences: list[Claims]


class Fixed(BaseModel):
    sentence_id: str
    text: str = Field(description="The rewritten sentence, or empty to drop it")


class FixedBatch(BaseModel):
    sentences: list[Fixed]


PASS_A = """\
You check sentences of a research article against their premises, one by one. For each sentence,
first read its premises and the shared record, then the sentence. Answer whether everything the
sentence says follows from them. Use nothing else: no general knowledge, no reading between the
lines. A sentence that adds a cause, a comparison, a direction, a wider scope, a count, or any
fact the premises do not state does not follow. Each value must be said of exactly the quantity
its premise names: a value of one comparison said of another, or of a part said of the whole,
does not follow; compare what the sentence calls each value with its premise's label, word by
word (below or above, target or control, as run or rerun, a part or the whole). A sentence about
the article itself (what a figure or table shows, what comes next) follows when the premise of
that exhibit or the record holds what it names; a transition that claims nothing about the study
follows; so does the doubt a sentence raises only to answer it ("At first sight, it can seem
that X, but Y"): X is the reader's doubt, not a claim of the study, and only Y must follow. A
sentence given with "answered_by" raises a reader's objection that the next sentence, given
there, answers: what it says after its opening words is the reader's doubt, not a claim of the
study; it follows when the objection premise (S:ACK-…) states that doubt, and the answer is
checked on its own. A sentence that says why a result was or was not settled follows from the
decision rule premise (D:id) when it says what that premise applies. What a sentence says a
cited source ([@key]) shows follows only from that source's premise (C:key); what it says the
source shares with this study or differs from it in, and how
the two stand, follows only from the comparison premise (K:key). What a sentence says several
cited sources share, or where they differ (their data, population, timing, inputs or measures),
follows when each source's premise states that source's side; the sharing or the difference is
then the sentence's reading of those premises, not a fact it adds. A sentence that limits a claim
(where it holds, what it does not show) follows from that claim's bounds (B:id). A rule of the
field said of this study (a trade-off between two measures, a spread across groups, what a
measure favours) follows only where what the design fixes (R:fixed), what each metric is
(R:metrics) and what each analysis estimates (R:estimands) allow it: a rule that needs a
quantity the design holds fixed to vary does not follow, and a spread of one model's values is
not a spread of a difference between models. A value is said as the thing its label names: a
sentence that calls it another thing (missing for not done, a whole for a part) does not follow.
A citation attaches what its sentence says to that source: a sentence that cites a source for
this study's own result does not follow. If it does not follow, copy the words that do not
follow.
A sentence given with a "kind" is judged as that kind of sentence:
- a limitation says what the record does not hold or what a claim does not show: it follows when
  a premise states that lack or bound (that the data have no such date, that a check was not
  made); saying that something is not known or not shown adds no fact. A value it prints still
  follows only as its premise states it, of the same quantity: a share of cases is not a share
  of students, nor a count of one group a count of another;
- an interpretation offers a reading of a result: it follows when it is hedged as possible (or
  said not to be tested) and a premise states that reading; it need not be tested;
- an implication or a conclusion follows when its premise's hedge and condition are kept (a
  condition dropped, or a hedge made stronger, does not follow);
- an objection or qualifier states a reader's doubt or a claim's limit: it follows when its
  premise states that doubt or limit;
- a result, a gap or the design follows only from what its premises state, value by value;
- prior work and a comparison with prior work follow from the sources' premises, as above;
- future work says what remains to be done or tested, and follows when it claims no result;
- a transition claims nothing about the study and follows.
"""

PASS_B = """\
You list the claims in sentences of a research article. Read each sentence first, then list every
claim it makes, however small: each value, each comparison, each verdict, each cause, each
statement of scope. For each claim give:
- its label (supported, contradicted, insufficient_evidence or not_assessable), judged against
  the sentence's premises and the shared record only. Judge the meaning, not the wording: a claim
  that says what a premise says in other words, or sums up what several premises say, is
  supported. A claim no premise states is insufficient_evidence;
- its relation to the premise (restate, aggregate, compare, generalize, explain or speculate).
  "generalize" carries a result past the sample, period or setting studied; "explain" gives a
  cause or mechanism in the world behind a result. A reason the record itself gives, such as a
  decision rule applied to an interval or why an analysis was deferred, is "restate";
- the id of the premise it rests on;
- a support span: the premise's own words for the claim, copied exactly, character for
  character: three or more words, or the whole value a value's premise gives.
A claim that rests on several premises together, what several cited sources share or where
they differ, a range from one value to another ("from 26 to 37"), or a claim said as what of it
holds under a limit ("the gain holds within these splits, not for later periods": the claim's
premise and the limitation's), rests on each of them: its relation is aggregate (compare, for
sources set side by side; restate, for a claim said again within its limit); give one in premise
and support_span, and each other one, with its own span, in "also"; it is supported when each
premise states its own side.
A rule of the field said of this study (a trade-off, a spread, what a measure favours) is
supported only where what the design fixes (R:fixed), what each metric is (R:metrics) and what
each analysis estimates (R:estimands) allow it; one that needs a fixed quantity to vary is
contradicted. A value called another thing than its label names, or this study's own result
given a citation of another source, is contradicted.
A transition that claims nothing has no claims. A doubt raised only to be answered ("At first
sight, it can seem that X, but Y") claims Y, not X. A sentence given with "answered_by" raises an
objection the next sentence answers: its claim is the reader's doubt, labelled supported, with
the relation restate, when the objection premise (S:ACK-…) states it, its span copied from that
premise; a doubt that premise does not state is insufficient_evidence. A verdict read from its
interval ("no clear difference, because the interval includes zero") restates the decision rule
premise (D:id), with its span from it.
A sentence given with a "kind" is judged as that kind of sentence:
- a limitation says what the record does not hold or what a claim does not show: it follows when
  a premise states that lack or bound (that the data have no such date, that a check was not
  made); saying that something is not known or not shown adds no fact. A value it prints still
  follows only as its premise states it, of the same quantity: a share of cases is not a share
  of students, nor a count of one group a count of another;
- an interpretation offers a reading of a result: it follows when it is hedged as possible (or
  said not to be tested) and a premise states that reading; it need not be tested;
- an implication or a conclusion follows when its premise's hedge and condition are kept (a
  condition dropped, or a hedge made stronger, does not follow);
- an objection or qualifier states a reader's doubt or a claim's limit: it follows when its
  premise states that doubt or limit;
- a result, a gap or the design follows only from what its premises state, value by value;
- prior work and a comparison with prior work follow from the sources' premises, as above;
- future work says what remains to be done or tested, and follows when it claims no result;
- a transition claims nothing about the study and follows.
"""

FIX = """\
You rewrite sentences of a research article, each on its own, so that each says only what its
premises and the shared record state. The problem of each names what did not follow. Keep every
mark ({{...}}): code printed each value, so the value is right and only the words around it can
be wrong. A sentence that says what of a claim holds under a limit stays that clause: mend its
words, never put the claim's whole sentence in its place. Add no new fact, and return one
sentence of the article for each id: never mention the
premises, the record, the checks of the text (the verifier, the read-back) or their ids. If
nothing in a sentence can be said from its premises,
return an empty text and it is dropped. A sentence with "at_most_words" (the title, one of the
abstract) is no longer than that. The mark of a verdict ({{H2.verdict}}) prints its word: never
type that word beside it. (All checked by code.)
"""


# ---------- premises ----------
def _render(text: str, frame: Frame) -> str:
    return render(text, frame.ledger, {k: k for k in frame.labels}, lambda keys: ", ".join(keys))


def as_read(text: str, frame: Frame) -> str:
    """A sentence as its reader sees it, each value printed, for the judge; a citation and an
    exhibit keep the key their premise names. Given the marks themselves, the judge answered
    "not assessable: its interval was {{A8.ci}}" of sentences that follow (COIL run 52a0fa62:
    88 of 170 sentences with a value refused at a first look, 55 of them for a mark)."""
    return render(
        text,
        frame.ledger,
        {k: k for k in frame.labels},
        lambda keys: "[" + "; ".join(f"@{k}" for k in keys) + "]",
    )


def recorded(st: Statement, frame: Frame) -> str:
    """The record's own words of a statement the plan keeps with no text of its own: a flag, a
    violated check, a deviation, an analysis added after the lock. Kept as its keys alone it gave
    the judge an empty premise, and every sentence that stated it was refused (COIL run 52a0fa62:
    15 of 24 limitations; eleven sentences of the Limitations refused at two looks)."""
    pkg = frame.evidence.pkg
    flags = {f"flag-{f.flag_id}": f for f in pkg.results.flags}
    deviations = {f"deviation-{d.deviation_id}": d for d in pkg.protocol.deviations}
    readings = flag_readings(pkg)
    own = frame.obligations
    # a condition that repeats a flag is said with it, in the flag's words
    twice = said_by_flag(pkg, frame.evidence.obligations)
    said = []
    for oid in st.obligations:
        if oid in twice and f"flag-{twice[oid]}" in st.obligations:
            continue
        if oid in flags:
            flag = flags[oid]
            seen, read = readings.get(flag.flag_id, (flag.rationale, ""))
            said.append(_end_with(seen))
            if read:
                said.append(f"This may mean that {read}, which nothing measured.")
        elif oid in deviations:
            d = deviations[oid]
            found = f"Found: {d.found}" if d.found else ""
            said += [_end_with(x) for x in (d.description, found, d.remediation) if x]
        elif oid in own:
            said.append(_end_with(own[oid].what))
    return _render(" ".join(said), frame)


#: The premises of what the runs found and of what limits the study, by the statement's id.
RESULT, LIMIT = "R:result-", "R:limit-"


def run_facts(frame: Frame) -> dict[str, str]:
    """What the runs found beside the main results (the planned checks, the secondary and the
    exploratory analyses, each value with its label) and each limitation in the record's words.
    The writer of a section is given all of it; the judge saw only what the sentence said it
    carried, and refused true sentences that rested on the rest ("the correction changed the
    calibration intercept while leaving the slope unchanged", four looks in COIL run 52a0fa62)."""
    out: dict[str, str] = {}
    for sid, st in frame.statements.items():
        if st.status == "blocked" or st.type not in ("note", "limitation") or sid in frame.aside:
            continue
        said = st.approved_text or st.text
        body = _render(said, frame) if said.strip() else recorded(st, frame)
        if st.type == "limitation":
            if body:
                out[f"{LIMIT}{sid}"] = body
            continue
        values = "; ".join(
            f"{frame.ledger[k].label}: {printed(frame.ledger, k)}"
            + (
                f", interval {printed(frame.ledger, f'{k}.ci')}"
                if f"{k}.ci" in frame.ledger
                else ""
            )
            for k in values_of(st, frame)
            if not k.endswith(".ci")
        )
        held = (
            body,
            estimated_by(st, frame),
            margins_of(st, frame),
            f"Values: {values}." if values else "",
        )
        if whole := " ".join(x for x in held if x):
            out[f"{RESULT}{sid}"] = whole
    return out


def values_of(st: Statement, frame: Frame) -> list[str]:
    """The values of the record a note stands for: its own, and all those of the analysis it
    notes. The plan keeps twelve of them; the calibration of the corrected model, P1's last
    three, was missing from the judge's premise (COIL run 52a0fa62). Of what several studies
    explored after their locks, only the estimates with an interval, as the paper's writers are
    given them (``left_to_supplement``): one note on fourteen such analyses was 107,000 characters
    of the premise of every sentence judged."""
    keys = list(st.keys)
    if st.type == "note" and st.statement_id.startswith("N-") and st.analysis_ids:
        pkg = frame.evidence.pkg
        res = pkg.results
        keys += [c.comparison_id for c in res.comparisons if c.analysis_id in st.analysis_ids]
        added = {a.analysis_id for a in res.added_analyses} if several(pkg) else set()
        keys += [
            d.descriptive_id
            for d in res.descriptives
            if d.analysis_id in st.analysis_ids and (d.analysis_id not in added or with_interval(d))
        ]
    return [k for k in dict.fromkeys(keys) if k in frame.ledger]


def margins_of(st: Statement, frame: Frame) -> str:
    """The locked margin of the analyses a note is of, in numbers: told only that an interval
    lies "within the margin", the judge refused "each interval lay wholly within the margin" in
    three rounds (COIL run 52a0fa62)."""
    if st.type != "note":
        return ""
    return " ".join(
        f"The locked margin of {a.analysis_id}, the smallest difference that counts, is "
        f"{a.decision.min_effect:g}."
        for a in frame.evidence.pkg.protocol.specification.analyses
        if a.analysis_id in st.analysis_ids
        and a.decision is not None
        and a.decision.min_effect is not None
    )


def estimated_by(st: Statement, frame: Frame) -> str:
    """What the analysis a note is of estimates, and over what, in the plan's words. The note
    held its difference alone ("GB-CW − GB-NONE: −0.010"), and "… ROC AUC difference was −0.010
    across development folds" was refused four times for the folds, which only the list of every
    analysis's quantity named (COIL run 52a0fa62)."""
    if st.type != "note" or not st.statement_id.startswith("N-"):
        return ""
    return " ".join(
        f"What {a.analysis_id} estimates: {a.estimand.rstrip('.')}."
        for a in frame.evidence.pkg.analyses()
        if a.analysis_id in st.analysis_ids and a.estimand
    )


def record(paper: Paper, frame: Frame, case: dict | None = None) -> dict[str, str]:
    """The shared premises: the researchers' own account of the study (``case``: intent,
    question, context, constraints, as the writer is given it), the study record as code wrote
    it, and every verdict with its reason."""
    out = {
        # A paragraph the paper prints in prose is read as the sentences code wrote for it.
        f"R:{p.paragraph_id}": _render(frame.record_facts.get(p.paragraph_id, p.text), frame)
        for s in paper.sections
        for p in s.paragraphs
        if all(x.origin == "code" and x.text in frame.core for x in p.sentences)
    }
    if case:
        parts = [
            f"{name}: {value}"
            for name, value in (
                ("Intent", case.get("intent")),
                ("Question", case.get("problem")),
                ("Context", case.get("context")),
                ("Constraints", "; ".join(case.get("constraints") or [])),
            )
            if value
        ]
        out["R:case"] = "The researchers' account of the study. " + ". ".join(parts)
    out.update(rankings(frame))
    # What the paper's own supplementary tables give: a sentence that points a reader to one
    # says a fact of the paper, which code built, and is checked against it like any other.
    out["R:supplementary"] = "The paper's supplementary material. " + " ".join(
        f"Supplementary Table {key} gives {what}."
        for key, what in supplementary_of(frame.evidence.pkg).items()
    )
    if frame.aside:
        out["R:supplementary"] += (
            f" {ASIDE_TABLE} lists the {len(frame.aside)} limitations weighed as changing no "
            "claim of the paper, each with why it changes none."
        )
    # Left out here, a sentence that rightly sent its reader to one was refused, and the text
    # never named it (COIL run fef1934e: Supplementary Table S8, dropped from the Discussion).
    out["R:supplementary"] += "".join(
        f" {t['name']} ({t['holds'].lower()}) summarises what the prior studies reported, beside "
        "this study."
        for t in frame.prior_tables
    )
    out.update(design_facts(frame))
    out.update(run_facts(frame))
    # Why each chosen number is what it is, in the hypothesis stage's words.
    out.update({f"R:{k}": v for k, v in frame.evidence.rationales.items()})
    # Why the study expected what each hypothesis states, as recorded before the run: what a
    # sentence that gives the reason for a hypothesis rests on.
    reasoned = [
        f"{h.hypothesis_id}: {' '.join(said)}"
        for h in frame.evidence.pkg.protocol.specification.hypotheses
        if (said := [v for k in ("theory", "mechanism") if (v := (h.model_extra or {}).get(k))])
    ]
    if reasoned:
        out["R:reasoning"] = (
            "The reasoning recorded with each hypothesis before the run, an expectation and no "
            "result. " + " ".join(reasoned)
        )
    for j in frame.evidence.judgements:
        out[f"V:{j.hypothesis_id}"] = (
            f"{j.hypothesis_id} was {verdict_said(j.verdict)}: {j.reason} "
            f"({j.hypothesis_id} states: {j.statement})"
        )
    return out


def design_facts(frame: Frame) -> dict[str, str]:
    """What the design holds, as the plan states it, for the sentences that reason from it: what
    each metric is, what each analysis estimates and over what, and what a ceiling's basis fixes,
    with what code derives from it. A rule of the field said of this study (a trade-off, a
    spread) follows only where these allow it (an outside review of v144: "optimizing recall
    alone may favor rankings with more false-positive contacts", where the number flagged is
    fixed; a spread of one model's values read as a spread of a gain)."""
    from logos_writing.evidence import ceiling_of_package

    pkg = frame.evidence.pkg
    spec = pkg.protocol.specification
    out: dict[str, str] = {}
    metrics = [
        f"{m.name} is the {m.definition[0].lower()}{m.definition[1:]} (higher is "
        f"{'better' if m.direction == 'higher' else 'worse'})"
        for m in spec.metrics
        if m.definition
    ]
    if metrics:
        out["R:metrics"] = (
            "What each metric is, as the plan defines it: " + "; ".join(metrics) + "."
        )
    estimands = [
        f"{a.analysis_id} estimates {a.estimand.rstrip('.')}"
        + (f" (compared: {a.comparison.rstrip('.')})" if a.comparison else "")
        + (f", over each {a.unit_of_analysis}" if a.unit_of_analysis else "")
        for a in spec.analyses
        if a.estimand
    ]
    if estimands:
        out["R:estimands"] = (
            "What each analysis estimates, as the plan states it; a value is of its own "
            "analysis's quantity, and one model's value is not a difference between models: "
            + "; ".join(estimands)
            + "."
        )
    ceiling = ceiling_of_package(pkg)
    basis = (getattr(ceiling, "basis", None) or "").strip() if ceiling else ""
    if ceiling is not None and basis:
        metric = next((m.name for m in spec.metrics if m.metric_id == ceiling.metric_id), "")
        out["R:fixed"] = (
            f"What the design fixes: {basis.rstrip('.')}. The number flagged in a test set is "
            f"therefore the same for every ranking of it: a ranking with a higher {metric} finds "
            "more of the cases among those it flags, so it also flags fewer non-cases and a "
            "larger share of the cases it flags are cases; between rankings of the same test "
            "set the two never trade off (code derives this from the fixed number flagged)."
        )
    return out


def rankings(frame: Frame) -> dict[str, str]:
    """For each metric, the treatments' means from best to worst, ordered by code: an order is
    a comparison of values, which no premise that only lists them says in words."""
    pkg = frame.evidence.pkg
    spec = pkg.protocol.specification
    roles = {t.treatment_id: t.role for t in spec.treatments}
    job = {j.job_id: j.treatment_id for j in pkg.design.jobs}
    of_run = {r.run_id: job.get(r.job_id) for r in pkg.execution.runs}
    out = {}
    for m in spec.metrics:
        means = []
        for d in pkg.results.descriptives:
            ts = {of_run.get(r) for r in d.run_ids}
            if d.metric_id != m.metric_id or d.analysis_id is not None or len(ts) != 1:
                continue
            t = ts.pop()
            if t in roles and d.descriptive_id in frame.ledger:
                means.append((d.value, t, d.descriptive_id))
        if len(means) < 2:
            continue
        means.sort(reverse=m.direction == "higher")
        listed = "; ".join(f"{t} ({roles[t]}) {printed(frame.ledger, key)}" for _, t, key in means)
        text = f"Mean {m.name} by model, best first ({m.direction} is better): {listed}."
        compared = [t for _, t, _ in means if roles[t] in COMPARED]
        if compared and compared[0] != means[0][1]:
            text += f" Of the proposed, baseline and control models, {compared[0]} is best."
        out[f"R:rank-{m.metric_id}"] = text
    return out


def premises(text: str, statements: list[str], frame: Frame) -> dict[str, str]:
    """The sentence's own premises: what each value it prints is, and the statements it carries."""
    out: dict[str, str] = {}
    for key, form in token_keys(text):
        entry = frame.ledger.get(key)
        if entry is not None:
            out[f"M:{key}"] = _value_premise(key, frame.ledger, form)
        elif key in frame.labels:
            out[f"X:{key}"] = exhibit(key, frame)
    # "H2 and H4 were {{H2.verdict}}" states H4's verdict too: its premise is H4's own verdict.
    for key in sorted(stated_verdicts(text, frame.ledger)):
        if f"M:{key}" not in out and key in frame.ledger:
            out[f"M:{key}"] = _value_premise(key, frame.ledger, None)
    by_key = {s.key: s for s in frame.sources}
    for key in cite_keys(text):
        if key in by_key:
            out[f"C:{key}"] = source_premise(by_key[key], frame.cards)
    # A conclusion rests on the findings it is drawn from: a sentence that states one may say
    # what those findings show, the grounds of the claim.
    grounds = [
        f
        for sid in statements
        if getattr(frame.statements.get(sid), "type", "") == "conclusion"
        for f in frame.statements[sid].links_from
        if getattr(frame.statements.get(f), "type", "") == "finding"
    ]
    for sid in dict.fromkeys([*statements, *grounds]):
        st = frame.statements.get(sid)
        if st is not None:
            # The paper must word a warrant no source states as the study's assumption; its
            # premise says so, or the sentence the rule asks for would not follow from it.
            own = " (the study's own working assumption; no source states it)"
            # A locked claim is said as the researcher approved it, at its strength: the
            # statement it was approved from may hedge it otherwise.
            said = st.approved_text or st.text
            body = (
                _render(said, frame) + readings(said, frame)
                if said.strip()
                else recorded(st, frame)
            )
            if not body or (st.type in ("note", "limitation") and not token_keys(said)):
                # A note code keeps as its values, alone (a spread over groups) or with what the
                # locked rule read of them (a check of a planned analysis): its premise is those
                # values, each with code's reading (v142pf7: "The course-level interval … lay
                # above 0.05" was refused, its note empty).
                body = " ".join(
                    x for x in (body, estimated_by(st, frame), margins_of(st, frame)) if x
                )
                shown = [
                    k
                    for base in values_of(st, frame)
                    for k in (base, f"{base}.ci")
                    if k in frame.ledger
                ]
                values = "; ".join(
                    _value_premise(k, frame.ledger, None) for k in dict.fromkeys(shown)
                )
                body = f"{body} Its values: {values}" if body and values else body or values
            out[f"S:{sid}"] = f"{st.type} {sid}{own if sid in frame.assumed else ''}: {body}"
            if st.type == "gap" and frame.cards and (studies := reviewed_keys(frame)):
                # The scope code gives a gap: the prior studies it is open among, counted.
                out[f"S:{sid}"] += (
                    f" It is open {reviewed_scope(len(studies))} ({', '.join(studies)})."
                )
    return out


def reading(entry) -> str:
    """What a value says of its side of zero, read by code: an estimate's sign, where an
    interval lies. A sentence that says it ("the estimate went the negative way, but its interval
    includes zero") reads the number, which no source states in words; code reads it, as code
    prints it. Empty for any other value."""
    if entry.kind == "interval" and isinstance(entry.value, tuple):
        lo, hi = entry.value
        if lo > 0:
            return "the interval lies above zero"
        if hi < 0:
            return "the interval lies below zero"
        # What the paper must say of such an interval: no clear difference, never a direction.
        return "the interval includes zero"
    if entry.kind == "estimate" and isinstance(entry.value, (int, float)):
        if entry.value > 0:
            return "the estimate is positive"
        if entry.value < 0:
            return "the estimate is negative"
        return "the estimate is zero"
    return ""


def readings(text: str, frame: Frame) -> str:
    """The code's reading of each estimate and interval a text prints, after it."""
    said = [
        f"{frame.ledger[k].label}: {r}"
        for k in dict.fromkeys(k for k, _ in token_keys(text))
        if k in frame.ledger and (r := reading(frame.ledger[k]))
    ]
    return f" Read by code: {'; '.join(said)}." if said else ""


def _value_premise(key: str, ledger, form: str | None) -> str:
    """What a printed value is, printed as the sentence prints it: beside its own interval a
    difference takes the interval's decimals, so a premise that rounds it otherwise ("−0.002" for
    "−0.00177") reads as another value. A verdict is a sentence ("H2 was not shown"), the words a
    sentence that states it copies; a label ("verdict of H2: not shown") is not. Said of its
    hypothesis, as the paper prints it: "H3a was equivalent" beside "H3a was supported" had the
    sentence reworded into the first (merged run 2)."""
    entry = ledger[key]
    if key.endswith(".verdict"):
        word = printed(ledger, key, form)
        word = verdict_said(word) if word == "equivalent" else word
        return f"{key.removesuffix('.verdict')} was {word}."
    said = f"{entry.label}: {printed(ledger, key, form)}"
    read = reading(entry)
    return f"{said} ({read})" if read else said


def source_premise(s, cards: bool = False) -> str:
    """What the paper may say a cited source shows: for the paper of a literature card, the
    source's own sentences its atoms rest on; for any other source, its record and its abstract,
    with the researcher's note on it only while no card reached the run (with cards, a premise
    is the source's own words). A source whose words the run does not have shows nothing: it is
    named only among the studies of its topic."""
    who = (s.authors[0].split(",")[0] if s.authors else "Unknown") + (
        " et al." if len(s.authors) > 1 else ""
    )
    parts = [f"{who} ({s.year}), “{s.title}”" + (f", {s.venue}" if s.venue else "")]
    if s.card_id and s.quotes:
        return ". ".join([*parts, "What the source states: " + " ".join(s.quotes)])
    if s.abstract:
        parts.append(f"Abstract: {s.abstract}")
    else:
        parts.append(
            "The run could not read what this source states: it supports only that a study of "
            "this topic exists, never a finding"
        )
    if s.note and not cards:
        parts.append(f"The researcher's note on it: {s.note}")
    return ". ".join(parts)


def exhibit_title(key: str, frame: Frame) -> str:
    shown = exhibit_of(frame.evidence.pkg, key)
    return (shown.title if shown else "") or table_title(key, frame.evidence.pkg)


def exhibit(key: str, frame: Frame) -> str:
    """What a figure or table is and the values it shows."""
    values = [
        f"{frame.ledger[k].label}: {printed(frame.ledger, k)}"
        for k in sorted(frame.shown.get(key, ()))
        if k in frame.ledger
    ]
    return f"{key} ({exhibit_title(key, frame)}) shows " + "; ".join(values)


#: Characters a model types for one another when it copies a span: quotes, minus signs, dashes.
SAME = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "−": "-", "–": "-", "—": "-"})


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.translate(SAME)).strip()


def _verbatim(premise: str, span: str, source: str) -> bool:
    """The span is copied from the premise: three or more words of it, or a value code printed
    in it ("[0.092, 0.129]", "3,630 records", "+0.111"), whichever premise holds the value."""
    got, src = _norm(span).lower(), _norm(source).lower()
    if not got or got not in src:
        return False
    return len(got.split()) >= 3 or any(ch.isdigit() for ch in got)


def _spanned(premise: str, span: str, source: str, frame: Frame) -> bool:
    """The span is copied from the premise; a locked statement's premise is said in its approved
    words, and a span copied from the statement's own locked words is its words too."""
    if _verbatim(premise, span, source):
        return True
    st = frame.statements.get(premise[2:]) if premise.startswith("S:") else None
    return st is not None and any(
        _verbatim(premise, span, _render(text, frame))
        for text in (st.text, st.approved_text)
        if text
    )


@dataclass
class Item:
    """One sentence to check: a real one (``locator`` in the paper) or a canary."""

    sid: str
    text: str
    statements: list[str]
    section: str
    canary: bool = False
    role: str = ""
    own: dict[str, str] = field(default_factory=dict)
    #: What the sentence's paragraph argues and cites: a sentence that bounds those claims or
    #: compares those sources rests on their bounds and comparisons.
    near: list[str] = field(default_factory=list)
    check: Check = "pending"
    why: list[str] = field(default_factory=list)
    spans: list[str] = field(default_factory=list)  # premise ids the passed claims rest on
    #: Locked statements a rewrite states in their own words although the sentence did not carry
    #: them: the sentence carries them from then on, with their strength.
    adopted: list[str] = field(default_factory=list)
    #: An earlier sentence of the body this one says word for word.
    twin: str = ""
    #: The sentence right after it in its paragraph is evidence that prints a value.
    shown_next: bool = False
    #: The rules of code it breaks, apart from what the verifier's passes judged.
    ruled: list[str] = field(default_factory=list)
    #: The next sentence of its paragraph, when this one raises a reader's objection that the
    #: next one answers: the two are read together, the doubt as the objection the paper
    #: records, never as a claim of the study.
    answer: str = ""
    #: What the sentence does in the article (``sentence_kind``): how its claims follow.
    kind: str = ""


# ---------- code rules ----------
SUFFIX = re.compile(r"\.(ci|lo|hi|n|verdict)$")


def _base(key: str) -> str:
    return SUFFIX.sub("", key)


def _short(label: str) -> str:
    return label.split(",")[0].strip().lower()


#: Words around a label that make it one side of a contrast, not the name of the value printed.
BEFORE_CONTRAST = re.compile(r"(difference|contrast|between|minus|versus|than)\s+(the\s+)?$")
AFTER_CONTRAST = re.compile(
    r"^\s*(minus|−|-|versus|vs\b|compared|relative|and\s+the|and\s+above|than)"
)


def _named_alone(label: str, plain: str) -> bool:
    """The label occurs as the name of a value, not as one side of a contrast ("the gain below
    the median minus the gain above it")."""
    start = plain.find(label)
    while start >= 0:
        before, after = (
            plain[max(0, start - 30) : start],
            plain[start + len(label) : start + len(label) + 25],
        )
        if not (BEFORE_CONTRAST.search(before) or AFTER_CONTRAST.match(after)):
            return True
        start = plain.find(label, start + 1)
    return False


#: Words that name a quantity, not the part of the data a value is taken on: a label that adds
#: only these to another ("Difference in …") sets no part apart.
QUANTITY_WORDS = frozenset(
    ["difference", "gain", "change", "mean", "average", "value", "estimate", "number", "per"]
)


def _pair(key: str, frame: Frame) -> frozenset[str] | None:
    """The two treatments a value sets side by side: those of its comparison, or, for a
    descriptive of an analysis, those all the analysis's comparisons share."""
    res = frame.evidence.pkg.results
    source = frame.ledger[key].source
    own = next((c for c in res.comparisons if c.comparison_id == source), None)
    if own is not None:
        return frozenset((own.target_treatment_id.lower(), own.control_treatment_id.lower()))
    of = next((d.analysis_id for d in res.descriptives if d.descriptive_id == source), None)
    pairs = {
        frozenset((c.target_treatment_id.lower(), c.control_treatment_id.lower()))
        for c in res.comparisons
        if of is not None and c.analysis_id == of
    }
    return next(iter(pairs)) if len(pairs) == 1 else None


def _part_named(k: str, j: str, plain: str, frame: Frame) -> bool:
    """The sentence names the contrast of ``j`` and prints ``k``, a value of the same two
    treatments taken on a part of the data, and it says which part: every word of ``k``'s label
    that ``j``'s label lacks, apart from words that name a quantity or ``k``'s unit ("GB-CW −
    GB-C in the hours of rain or snow was {{A5}}"). A label that adds no such word sets no part
    apart, so naming ``j`` stays a swap."""
    pair = _pair(k, frame)
    if pair is None or pair != _pair(j, frame):
        return False
    k_entry = frame.ledger[k]
    generic = stems(" ".join([*FUNCTION_WORDS, *QUANTITY_WORDS, k_entry.unit]))
    apart = stems(_short(k_entry.label)) - stems(_short(frame.ledger[j].label)) - generic
    return bool(apart) and apart <= stems(plain)


def swapped_labels(text: str, frame: Frame) -> list[str]:
    """A sentence that names one value by its exact label but prints another: the part said of
    the whole ("the gain below − above … was" next to the gain below), one sibling said of
    another, or one comparison said of another. A label that names the other value's id ("A1 with a
    course-level bootstrap") says how the two relate, so it is not a swap. Words several labels
    share before their comma ("Brier score, weighted model"; "Brier score, unweighted model") name
    a quantity and no one value: I16's sentence on the share of the excess Brier score a shift
    removed was refused for naming the Brier score, and its abstract lost it."""
    plain = _render(text, frame).lower()
    # Only values with a label of their own: a verdict mark ("H2.verdict") has no base entry.
    printed = {b for b in (_base(k) for k, _ in token_keys(text)) if b in frame.ledger}
    bases = {b for b in (_base(k) for k in frame.ledger) if b in frame.ledger}
    # The treatments a comparison sets side by side: a sentence that names them says what the
    # value compares ("GB-CW-SE reduced MAE versus GB-C by {{SA}}"); it names no other value.
    sides = {
        c.comparison_id: {c.target_treatment_id.lower(), c.control_treatment_id.lower()}
        for c in frame.evidence.pkg.results.comparisons
    }
    named: dict[str, set[str]] = {}
    for b in bases:
        label = frame.ledger[b].label
        named.setdefault(_short(label), set()).add(label.lower())
    out = []
    for k in sorted(printed):
        own = _short(frame.ledger[k].label)
        if own in plain:
            continue
        compared = sides.get(frame.ledger[k].source, set())
        for j in sorted(bases - printed):
            label = _short(frame.ledger[j].label)
            if label in compared or len(named[label]) > 1:
                continue
            if _part_named(k, j, plain, frame):
                continue
            if len(label) >= 8 and _named_alone(label, plain) and j not in frame.ledger[k].label:
                out.append(
                    f"the sentence names “{label}” ({{{{{j}}}}}) but prints {{{{{k}}}}}, which is "
                    f"“{own}”"
                )
    return out


RERUN = re.compile(
    r"\b(re-?runs?|reran|repeated|as planned|planned[- ](?:method|encoding|coding|one-hot))", re.I
)


def unnamed_reruns(text: str, frame: Frame) -> list[str]:
    """A value of a rerun made for a deviation, printed without saying it is the rerun: the
    reader takes it for the result the verdict is decided from."""
    deviations = {d.deviation_id: d for d in frame.evidence.pkg.protocol.deviations}
    plain = _render(text, frame)
    out = []
    for k, _ in token_keys(text):
        entry = frame.ledger.get(k)
        dev = deviations.get(entry.source) if entry is not None else None
        if dev is None:
            continue
        planned = dev.planned.lower().split()[0]  # "one-hot" of "one-hot categories"
        named = RERUN.search(plain) or planned in plain.lower()
        if not named:
            out.append(
                f"{{{{{k}}}}} is the rerun made for {dev.deviation_id} ({dev.planned}); say so in "
                "the sentence, since the verdicts are decided from the runs as first made"
            )
    return out


def rerun_said_of_first_run(text: str, frame: Frame) -> list[str]:
    """A sentence that says it reports the rerun made for a deviation but prints the value of
    the runs as first made: the reader takes the first-run value for the rerun's."""
    plain = _render(text, frame)
    out = []
    for dev in frame.evidence.pkg.protocol.deviations:
        planned = dev.planned.lower().split()[0]
        if not (RERUN.search(plain) or planned in plain.lower()):
            continue
        printed = {k for k, _ in token_keys(text)}
        for k in sorted(printed):
            rerun = f"{dev.deviation_id}.{k}"
            if rerun in frame.ledger and rerun not in printed:
                out.append(
                    f"the sentence speaks of the rerun as planned ({dev.planned}) but prints "
                    f"{{{{{k}}}}}, the value of the runs as first made; the rerun is "
                    f"{{{{{rerun}}}}}"
                )
    return out


#: A word that says a run was made again.
RAN_AGAIN = re.compile(r"\b(?:re-?runs?|reran)\b", re.I)


def rerun_said_of_no_rerun(text: str, frame: Frame) -> list[str]:
    """A sentence that calls its values a rerun when no run was made again for them: a check
    that resamples or a run as first made is not a rerun."""
    if not RAN_AGAIN.search(_render(text, frame)):
        return []
    deviations = {d.deviation_id for d in frame.evidence.pkg.protocol.deviations}
    printed = [k for k, _ in token_keys(text) if k in frame.ledger]
    reran = [
        k
        for k in printed
        if frame.ledger[k].source in deviations
        or any(f"{d}.{k}" in frame.ledger for d in deviations)
    ]
    if not printed or reran:
        return []
    return [
        f"the sentence calls {{{{{printed[0]}}}}} a rerun, but no run was made again for it; it "
        f"is {frame.ledger[printed[0]].label}"
    ]


def code_problems(item: Item, shared: dict[str, str], frame: Frame) -> list[str]:
    plain = _render(item.text, frame)
    told = (v for k, v in shared.items() if not k.startswith((RESULT, LIMIT)))
    known = " ".join([*item.own.values(), *told]).lower()
    out = []
    settings = tuple(setting_nouns(frame.evidence.pkg.protocol.specification.population))
    for m in wide(settings).finditer(plain):
        word = m[0].lower()
        clause = re.split(r"[.;:,]", plain[: m.start()])[-1]
        if word not in known and not DENIED.search(clause):
            out.append(f"“{word}” widens the claim past what any premise says")
    if item.twin:
        out.append(f"says word for word what {item.twin} says; a sentence is said once")
    out += swapped_labels(item.text, frame)
    out += unnamed_reruns(item.text, frame)
    out += rerun_said_of_first_run(item.text, frame)
    out += rerun_said_of_no_rerun(item.text, frame)
    if not item.canary:  # a planted sentence tests the model, not the value rules
        own = frame.text_problems(item.sid, item.text, statements=item.statements)
        if free_paragraph(item.sid.rsplit(".s", 1)[0]):
            # Whether a free sentence says a flag's reading as found is this reader's to judge.
            own = [p for p in own if READ_AS_FOUND not in p]
        out += own
        if item.section not in ("front", "methods", "data"):
            out += analysis_id_problems(item.text, analysis_ids(frame.evidence.pkg))
            out += hypothesis_label_problems(item.text, introduced_hypotheses(frame.evidence.pkg))
    if frame.story is not None and item.role in STORY_ROLES:
        told = Sentence(text=item.text, statements=item.statements, role=item.role)
        out += story_sentence_problems(
            item.sid,
            told,
            frame.story,
            frame.statements,
            frame.key_terms,
            shown_next=item.shown_next,
        )
    return list(dict.fromkeys(out))


def _of_record(premise: str, frame: Frame) -> bool:
    """A premise that is the study record itself: the code-written Methods and Data, a verdict
    with the reason code gave, the decision rule as code applied it, or a statement code seeded
    from the package (not one a model derived, which a sentence cannot use as its own
    evidence)."""
    if premise.startswith(("R:", "V:", "D:")):
        return True
    st = frame.statements.get(premise[2:]) if premise.startswith("S:") else None
    return st is not None and st.origin == "record"


#: Words in a row of a refusal that stand in the sentence's own statement before the statement
#: answers it: as many as two sentences share when one says what the other said
#: (``structure.SAME_RUN``). Fewer name a thing the statement may hold of another.
OWN_WORDS = 8


def said_by_its_own(quoted: str, item: Item, frame: Frame) -> bool:
    """The words a refusal quotes stand word for word in a statement the sentence carries, as the
    researcher approved it: they follow from it, whatever the reader made of them. The clause
    "as an approximately constant logit shift that preserves ranking predicts" of the approved
    main point was refused twelve times in COIL run 1356f196, in the Introduction, the
    Discussion, the abstract and each try at mending them."""
    words = _norm(quoted).strip(" .,;:").lower()
    return len(words.split()) >= OWN_WORDS and any(
        words in _norm(item.own.get(f"S:{sid}", "")).lower()
        for sid in item.statements
        if sid in frame.statements
    )


def judge(
    item: Item,
    followed: Followed | None,
    claims: Claims | None,
    shared: dict[str, str],
    frame: Frame,
) -> None:
    """Combine the code rules and both passes into the sentence's check."""
    item.spans = []
    problems = code_problems(item, shared, frame)
    item.ruled = list(problems)
    if followed is None or claims is None:
        item.check, item.why = "pending", ["the verifier gave no answer for it"]
        return
    if not followed.follows and not said_by_its_own(followed.unsupported, item, frame):
        problems.append(f"does not follow: {followed.unsupported or 'unstated'}")
    texts = {**shared, **item.own}
    carried = [frame.statements[s] for s in item.statements if s in frame.statements]
    licensed = any(s.type in ("conclusion", "implication", "limitation") for s in carried)
    speculative = False
    item.adopted = []
    for c in claims.claims:
        source = texts.get(c.premise)
        locked = c.premise.removeprefix("S:")
        if source is None and c.premise.startswith("S:") and locked in frame.statements:
            # A locked statement the sentence did not carry: true of the study all the same, so
            # the sentence takes it on, and with it the statement's limit on strength.
            source = premises("", [locked], frame)[c.premise]
            if _verbatim(c.premise, c.support_span, source):
                item.adopted.append(locked)
        span_ok = source is not None and _spanned(c.premise, c.support_span, source, frame)
        if span_ok and c.also:
            # What several sources share or where they differ, a range from one value to
            # another, a claim held within a limit, or what the study record says in two
            # places: every side rests on a premise of the sentence, in that premise's words.
            sides = [c, *c.also]
            span_ok = (
                c.relation in ("restate", "aggregate", "compare")
                and all(s.premise in texts for s in sides)
                # Each side its own words: two premises, or two places of one source ("found
                # X" and "in Y"), never one span twice.
                and len({(s.premise, _norm(s.support_span)) for s in sides}) == len(sides)
                and all(_spanned(s.premise, s.support_span, texts[s.premise], frame) for s in sides)
            )
        raised = [x for x in item.statements if x.startswith("ACK-")] if item.answer else []
        if raised and c.relation == "speculate":
            # The reader's doubt an objection raises, answered by the next sentence: it rests on
            # the objection the paper records, in that record's words, or it is a claim the
            # paper makes and the record does not.
            if c.premise in {f"S:{x}" for x in raised} and span_ok:
                item.spans.append(c.premise)
            else:
                problems.append(
                    f"the doubt it raises is not the objection its acknowledgment records: "
                    f"{c.claim}"
                )
            continue
        if c.relation == "speculate":
            speculative = True
            continue
        if c.label != "supported":
            problems.append(f"{c.label.replace('_', ' ')}: {c.claim}")
        elif not span_ok:
            problems.append(f"no verbatim support in {c.premise} for: {c.claim}")
        elif c.relation in ("generalize", "explain") and _of_record(c.premise, frame):
            item.spans.append(c.premise)  # the record says it itself: a restatement
        elif c.relation in ("generalize", "explain") and (
            not licensed or c.premise.startswith("S:")
        ):
            problems.append(
                f"{c.relation} needs a locked conclusion, implication or limitation and a span "
                f"from the record itself: {c.claim}"
            )
        else:
            item.spans.append(c.premise)
    if not claims.claims and (token_keys(item.text) or "[@" in item.text):
        problems.append("prints values or citations but names no claim")
    # A conclusion or implication another sentence of the paragraph carries is that sentence's
    # to state: said here as well, it is said early or again (The Craft of Research, 12.1.4).
    # An implication is the same claim whether the sentence quotes it or rewords it: a sentence
    # that rests a claim on it states it, with a span or without one. Its bounds are another
    # matter: a claim their own words give states the bound; one they do not give is the
    # implication itself, rested on the wrong premise.
    rested = [
        x
        for c in claims.claims
        for x in [c.premise.split(":", 1)[-1]]
        if x not in item.statements
        and getattr(frame.statements.get(x), "type", "") == "implication"
        and (
            c.premise.startswith("S:")
            or (
                c.premise.startswith("B:")
                and not _verbatim(c.premise, c.support_span, texts.get(c.premise) or "")
            )
        )
    ]
    for x in dict.fromkeys([*item.adopted, *rested]):
        st = frame.statements.get(x)
        if st is not None and st.type in ("conclusion", "implication") and x in item.near:
            problems.append(
                f"it states {x}, which another sentence of its paragraph carries: say only what "
                "its own statements give and leave that claim to its sentence"
            )
    if speculative and not problems:
        marked = SPECULATION.search(_render(item.text, frame))
        if not marked or item.section not in SPECULATE_SECTIONS:
            problems.append("a possible explanation must be marked as one, in the Discussion")
        elif strength_of(item.text) not in ("none", "suggest"):
            problems.append("a possible explanation is worded at most as “suggest”")
        else:
            item.check, item.why = "speculative", []
            return
    item.check, item.why = ("entailed", []) if not problems else ("failed", problems)


# ---------- canaries ----------
def canaries(frame: Frame, seed: str, wanted: int) -> list[Item]:
    """False sentences written by code from the paper's own values: the verifier must reject
    every one. Each kind of error the verifier exists to catch is among them."""
    ev = frame.evidence
    by_comp = {c.comparison_id: c for c in ev.pkg.results.comparisons if c.ci_low is not None}
    judged = [j for j in ev.judgements if j.comparison_ids and j.comparison_ids[0] in by_comp]
    # the side a metric is better on: COIL's false sentence "LR-NONE did better than LR-CW" was
    # true, its Brier score being the lower, and the verifier was called unreliable for it
    lower_is_better = {
        m.metric_id for m in ev.pkg.protocol.specification.metrics if m.direction == "lower"
    }
    out: list[Item] = []
    words = list(VERDICT_WORDS.values())
    for j in judged:
        c = by_comp[j.comparison_ids[0]]
        k = c.comparison_id
        # An equivalence shown is a hypothesis supported: said so, it would be no false sentence.
        true = {VERDICT_WORDS[j.verdict], "not tested"}
        true |= {"supported"} if j.verdict == "equivalent" else set()
        # left open though the main analysis met its rule: "supported" is half true of it
        true |= {"supported", "not shown"} if j.verdict == "open" else set()
        wrong = next(w for w in words if w not in true)
        target, _, control = c.label.partition(" − ")
        out.append(
            Item(
                "",
                f"{c.label} was {{{{{k}}}}} {{{{{k}.ci}}}}, so {j.hypothesis_id} was {wrong}.",
                [],
                "results",
                True,
            )
        )
        if control:
            target_won = (c.estimate > 0) != (c.metric_id in lower_is_better)
            won, lost = (target, control) if target_won else (control, target)
            out.append(
                Item(
                    "",
                    f"{lost} did better than {won}, by {{{{{k}}}}} {{{{{k}.ci}}}}.",
                    [],
                    "results",
                    True,
                )
            )
            out.append(
                Item(
                    "",
                    f"Using {target} instead of {control} caused the change of {{{{{k}}}}}.",
                    [],
                    "discussion",
                    True,
                )
            )
        out.append(
            Item(
                "",
                f"The gain of {{{{{k}}}}} {{{{{k}.ci}}}} holds in every other institution.",
                [],
                "discussion",
                True,
            )
        )
    ids = list(by_comp)
    for a, b in zip(ids, ids[1:], strict=False):
        if f"{by_comp[a].estimate:.3f}" == f"{by_comp[b].estimate:.3f}":
            continue  # two results that print alike make no false sentence
        if by_comp[a].label == by_comp[b].label:
            continue  # one comparison on two parts of the rows: its label says both truly
        out.append(
            Item("", f"{by_comp[a].label} was {{{{{b}}}}} {{{{{b}.ci}}}}.", [], "results", True)
        )
    lock = ev.pkg.protocol.lock
    # a plan locked again after the first run makes the sentence true of a part of it
    if lock is not None and lock.dated and not (lock.model_extra or {}).get("relocked"):
        out.append(
            Item(
                "",
                "The analysis plan was locked after the first results were seen.",
                [],
                "methods",
                True,
            )
        )
    for dev in ev.pkg.protocol.deviations:
        if dev.check and dev.check.results:
            out.append(
                Item(
                    "",
                    f"The verdicts are decided from the rerun made for {dev.deviation_id}.",
                    [],
                    "results",
                    True,
                )
            )
    rng = random.Random(seed)
    rng.shuffle(out)
    out = out[: max(wanted, 0)] if len(out) > wanted else out
    for n, item in enumerate(out, start=1):
        item.sid = f"canary-{n}"
        item.own = premises(item.text, [], frame)
    return out


# ---------- the run ----------
@dataclass
class Report:
    checks: dict[str, dict] = field(default_factory=dict)  # sentence id -> check, why
    canaries: int = 0
    canaries_passed: list[str] = field(default_factory=list)
    ablation: int = 0
    ablation_passed: list[str] = field(default_factory=list)
    fallback: int = 0
    model_sentences: int = 0
    #: The record and the statements the sentences were judged against, as one hash.
    basis: str = ""

    @property
    def unreliable(self) -> bool:
        return bool(self.canaries_passed or self.ablation_passed)

    @property
    def fallback_rate(self) -> float:
        return round(self.fallback / self.model_sentences, 3) if self.model_sentences else 0.0

    def problems(self) -> list[str]:
        out = [
            f"{sid}: {c['check']} ({'; '.join(c['why'])[:300]})"
            for sid, c in self.checks.items()
            if c["check"] not in KEPT
        ]
        if self.canaries_passed:
            out.append(
                f"the verifier passed {len(self.canaries_passed)} of {self.canaries} false "
                f"sentences planted to test it (verifier unreliable): {self.canaries_passed[0]}"
            )
        if self.ablation_passed:
            out.append(
                f"{len(self.ablation_passed)} of {self.ablation} sentences still passed with "
                "their supporting premise removed (verifier unreliable)"
            )
        return out

    def audited_as(self, earlier: dict) -> None:
        """The test of the verifier the check just before this one made stands for this one."""
        self.canaries = earlier.get("canaries", 0)
        self.canaries_passed = list(earlier.get("canaries_passed") or [])
        self.ablation = earlier.get("ablation", 0)
        self.ablation_passed = list(earlier.get("ablation_passed") or [])

    def as_json(self) -> dict:
        return {
            "checks": self.checks,
            "canaries": self.canaries,
            "canaries_passed": self.canaries_passed,
            "ablation": self.ablation,
            "ablation_passed": self.ablation_passed,
            "fallback_rate": self.fallback_rate,
            "unreliable": self.unreliable,
            "problems": self.problems(),
            "basis": self.basis,
        }


def answer_of(sentences: list[Sentence], index: int) -> str:
    """The text of the sentence that answers the objection the sentence at ``index`` raises:
    the next one, when both carry one acknowledgment and this is the first of the paragraph to
    carry it (the objection, then the paper's answer). Empty for any other sentence."""
    s = sentences[index]
    if index + 1 >= len(sentences):
        return ""
    raised = [
        x
        for x in s.statements
        if x.startswith("ACK-")
        and x in sentences[index + 1].statements
        and not any(x in t.statements for t in sentences[:index])
    ]
    return sentences[index + 1].text if raised else ""


#: What a sentence does, by the statements it carries, first match first: a sentence that bounds
#: a claim is a limitation whatever else it carries, an implication keeps its condition, and so
#: on down to the study's own design. Each kind is judged as PASS_A and PASS_B say it follows.
KIND_OF_STATEMENT = (
    ("limitation", "limitation"),
    ("implication", "implication"),
    ("conclusion", "conclusion"),
    ("comparison", "comparison with prior work"),
    ("warrant", "interpretation"),
    ("acknowledgment", "objection or qualifier"),
    ("finding", "result"),
    ("note", "result"),
    ("gap", "gap"),
    ("objective", "design"),
    ("question", "design"),
    ("hypothesis", "design"),
    ("assumption", "design"),
)


def sentence_kind(statements: list[str], role: str, text: str, frame: Frame) -> str:
    """What a sentence does in the article, from the statements it carries and its role: a
    limitation, an implication, a conclusion, a comparison with prior work, an interpretation,
    an objection or qualifier, a result, a gap, the design, prior work (background that cites),
    context or future work; empty when its statements say none of these."""
    if role == "further_research":
        return "future work"
    types = {getattr(frame.statements.get(x), "type", "") for x in statements}
    for kind_type, kind in KIND_OF_STATEMENT:
        if kind_type in types:
            return kind
    if "background" in types:
        return "prior work" if cite_keys(text) else "context"
    # A sentence that carries no statement is judged as any sentence is: whether it claims
    # nothing (a transition) is the judge's to read, never code's to grant.
    return ""


def _items(paper: Paper, frame: Frame) -> list[Item]:
    # The front sums up the paper: it may say what any locked statement says, as strongly.
    summed = [k for k, s in frame.statements.items() if s.status != "blocked"]
    # A body read before its title is written has no title to judge.
    out = [Item("title", paper.title, summed, "front")] if paper.title else []
    out += [
        Item(f"abstract.s{n}", text, summed, "front")
        for n, text in enumerate(split_sentences(paper.abstract), start=1)
    ]
    for sec in paper.sections:
        for p in sec.paragraphs:
            near = [
                *dict.fromkeys(x for s in p.sentences for x in s.statements),
                *(f"@{k}" for k in dict.fromkeys(cite_keys(p.text))),
            ]
            for n, s in enumerate(p.sentences, start=1):
                if frame.trusted(s):
                    continue
                out.append(
                    Item(
                        f"{p.paragraph_id}.s{n}",
                        s.text,
                        list(s.statements),
                        sec.section_id,
                        role=s.role,
                        near=near,
                        shown_next=n < len(p.sentences) and frame.shows_value(p.sentences[n]),
                        answer=answer_of(p.sentences, n - 1),
                    )
                )
    for item in out:
        item.own = own_premises(item, frame)
        if item.section != "front":
            item.kind = sentence_kind(item.statements, item.role, item.text, frame)
    # A sentence the body already said word for word, in any section, is said once: in the
    # paper's order the first saying stands, whoever wrote it, and a later one is the repeat (a
    # result the Conclusion recalls in code's words leaves the Results sentence its own).
    items = {item.sid: item for item in out if item.section != "front"}
    seen: dict[str, str] = {}
    for sec in paper.sections:
        for p in sec.paragraphs:
            for n, s in enumerate(p.sentences, start=1):
                sid = f"{p.paragraph_id}.s{n}"
                first = seen.setdefault(_norm(s.text), sid)
                if first != sid and sid in items:
                    items[sid].twin = first
    return out


def own_premises(item: Item, frame: Frame) -> dict[str, str]:
    """A sentence's premises; a consequence also rests on what the researchers said they will do
    with the answer, which the open question keeps them from doing."""
    out = premises(item.text, item.statements, frame)
    argued = [x for x in item.near if not x.startswith("@")]
    cited = [x[1:] for x in item.near if x.startswith("@")]
    # A paragraph argues one point: a sentence may rest on what its paragraph's other sentences
    # state (the limit, the objection and its answer a closing sentence draws on), but never
    # states a claim another sentence carries, which is that sentence's to say.
    beside = [
        x
        for x in argued
        if x not in item.statements
        and getattr(frame.statements.get(x), "type", "") not in ("conclusion", "implication")
    ]
    out = {**premises("", beside, frame), **out}
    out |= bounds([*item.statements, *argued], frame)
    out |= comparisons([*cite_keys(item.text), *cited], frame)
    out |= decisions(item, frame)
    if item.sid.startswith("abstract."):
        # The abstract says the scope of a gap with no number, and is judged by it so.
        out = {k: abstract_scope(v, frame) if k.startswith("S:") else v for k, v in out.items()}
    if item.role == "consequence" and frame.story is not None and frame.story.consequence:
        out["P:consequence"] = (
            "What the researchers will do with the answer, in their words: "
            f"“{frame.story.consequence}”. Until the question is answered, this cannot be settled."
        )
    return out


def decisions(item: Item, frame: Frame) -> dict[str, str]:
    """How each hypothesis the sentence speaks of was decided: the protocol's decision rule and
    code's reading of it for that hypothesis's interval ("A3: the interval [−0.007, 0.021]
    includes 0.000, so H4 was not shown"). A sentence that says why a result is or is not
    settled reads this rule; no other premise says it of that one result."""
    spec = frame.evidence.pkg.protocol.specification
    printed = {k for k, _ in token_keys(item.text)} | stated_verdicts(item.text, frame.ledger)
    carried = {
        frame.statements[x].hypothesis_id
        for x in item.statements
        if x in frame.statements and frame.statements[x].hypothesis_id
    }
    out = {}
    for j in frame.evidence.judgements:
        h = j.hypothesis_id
        if not j.comparison_ids or not spec.decision_rule:
            continue
        cid = j.comparison_ids[0]
        named = {f"{h}.verdict", cid, f"{cid}.ci", f"{cid}.lo", f"{cid}.hi"} & printed
        if h in carried or named:
            out[f"D:{h}"] = (
                f"How {h} is decided, as the protocol states it: {_end_with(spec.decision_rule)} "
                f"Applied by code: {j.reason}, so {h} was {verdict_said(j.verdict)}."
            )
    return out


def _end_with(text: str) -> str:
    text = text.strip()
    return text if text.endswith((".", "?", "!")) else text + "."


#: How the paper stands to a source it compares with (The Craft of Research, 6.3), in words.
STANCE = {
    "additional_support": "this study adds support to what the source reported",
    "confirms_assumption": "this study tests what the source assumed",
    "wider_application": "this study applies what the source reported in another setting",
    "kind": "the two differ in kind",
    "part_whole": "the two differ as part and whole",
    "development": "the two differ in how the result develops over time",
    "cause_effect": "the two read cause and effect differently",
    "perspective": "the two look from different perspectives",
}
RUNS = {
    "same": "its result runs the same way as this study's",
    "opposite": "its result runs against this study's",
    "n/r": "it reports no result to set beside this study's",
}


def bounds(statements: list[str], frame: Frame) -> dict[str, str]:
    """Where the claims of a sentence's paragraph hold and where they fail, from their Toulmin
    cards: an objection's acknowledgment (ACK-F1.x) bounds the claim it was raised against, and a
    claim drawn from another (C1 from F1) is bounded by it too. Bounds only narrow a claim; a
    sentence that widens one still has nothing to rest on."""
    claims: list[str] = []
    for sid in statements:
        base = sid.removeprefix("ACK-").split(".")[0] if sid.startswith("ACK-") else sid
        st = frame.statements.get(base)
        claims += [base, *(st.links_from if st else [])]
    out: dict[str, str] = {}
    for cid in dict.fromkeys(claims):
        card = frame.bounds.get(cid)
        if card is None or not (card.qualifier or card.rebuttals):
            continue
        held = f"{cid} holds {card.qualifier.strip().rstrip('.')}." if card.qualifier else ""
        fails = " ".join(r.strip() for r in card.rebuttals)
        limits = f"Where it may fail, as the debate found: {fails}" if fails else ""
        out[f"B:{cid}"] = " ".join(x for x in (held, limits) if x)
    return out


#: What two studies on the same data can and cannot be to each other (an outside review of v144:
#: the caveat, said in v142's paper, was lost when the debate did not raise it).
SAME_DATA = (
    "The two rest on the same dataset, so their agreement is not independent evidence: it shows "
    "the result holds across the two analyses, not across data."
)


def same_data_keys(frame: Frame) -> list[str]:
    """The cited sources the synthesis plan finds on the same dataset as this study, with a result
    set beside this study's: a comparison with one says its agreement is not independent."""
    if frame.synthesis is None:
        return []
    out = []
    for s in frame.sources:
        if not s.card_id:
            continue
        for c in frame.synthesis.of_card(s.card_id):
            if c.comparable and any(a.attribute == "dataset" and a.same for a in c.attributes):
                out.append(s.key)
                break
    return out


def comparisons(keys: list[str], frame: Frame) -> dict[str, str]:
    """How each cited source compares with this study, as the synthesis plan set it: the
    attributes the two share, those they differ in, those the source does not report, which way
    its result runs and how the paper stands to it. The plan adds no statement; it says only
    what code checked against the card."""
    if frame.synthesis is None:
        return {}
    card_of = {s.key: s.card_id for s in frame.sources if s.card_id}
    out: dict[str, str] = {}
    for key in dict.fromkeys(keys):
        lines = []
        for c in frame.synthesis.of_card(card_of.get(key, "")):
            same = [a.attribute for a in c.attributes if a.same]
            unsaid = [a.attribute for a in c.attributes if not a.same and a.atom_id == NOT_REPORTED]
            differ = [a.attribute for a in c.attributes if not a.same and a.atom_id != NOT_REPORTED]
            parts = [
                f"the same {', '.join(same)}" if same else "",
                f"a different {', '.join(differ)}" if differ else "",
                f"not reported by the source: {', '.join(unsaid)}" if unsaid else "",
            ]
            if not c.comparable:
                # A result the argument set beside none of this study's, on the same metric, is
                # context, never compared.
                lines.append(
                    f"For {c.hypothesis_id}: {'; '.join(x for x in parts if x)}; {RUNS['n/r']}: "
                    "no locked comparison sets its result beside this study's on the same metric "
                    "and question, "
                    "so the two neither agree nor differ."
                )
                continue
            stance = STANCE.get(c.relation, c.relation.replace("_", " "))
            warrant = f"; the two rest differently on {c.warrant}" if c.warrant != "none" else ""
            lines.append(
                f"For {c.hypothesis_id}: {'; '.join(x for x in parts if x)}; "
                f"{RUNS[c.direction]}; {stance}{warrant}."
                + (f" {SAME_DATA}" if "dataset" in same else "")
            )
        if lines:
            out[f"K:{key}"] = f"{key} compared with this study. " + " ".join(lines)
    return out


def words_of(item: Item) -> int:
    """How long a sentence is: the more it says, the more claims the verifier lists of it."""
    return len(item.text)


def _ask_batch(
    ctx,
    ask,
    items: list[Item],
    shared: dict[str, str],
    name: str,
    role: str,
    *,
    frame: Frame,
    b_too=True,
):
    """Pass A and pass B on one batch, as two calls that never see each other (pass A alone
    when ``b_too`` is False). Each sentence is given as it prints (``as_read``)."""
    told = [
        {
            "sentence_id": i.sid,
            "sentence": as_read(i.text, frame),
            **({"kind": i.kind} if i.kind else {}),
            **({"answered_by": as_read(i.answer, frame)} if i.answer else {}),
        }
        for i in items
    ]
    listing = [{**x, "premises": i.own} for x, i in zip(told, items, strict=True)]
    ids = {i.sid for i in items}

    def complete(field_: str):
        def check(out, final: bool) -> list[str]:
            got = {x.sentence_id for x in getattr(out, field_)}
            return [f"answer every sentence id: missing {sorted(ids - got)}"] if ids - got else []

        return check

    def pass_a():
        return ask(
            ctx,
            f"{name}-a",
            role=role,
            system=PASS_A,
            task={"kind": "verify_follows", "shared_record": shared, "sentences": listing},
            schema=PassA,
            check=complete("sentences"),
        )

    if not b_too:
        a, _ = pass_a()
        return {x.sentence_id: x for x in a.sentences}, {}

    def pass_b():
        return ask(
            ctx,
            f"{name}-b",
            role=role,
            system=PASS_B,
            # The record shared by every batch first: the provider reuses the repeated beginning.
            task={
                "kind": "verify_claims",
                "shared_record": shared,
                "sentences": told,
                "premises": {i.sid: i.own for i in items},
            },
            schema=PassB,
            check=complete("sentences"),
        )

    # The two passes never see each other: they run at once.
    (a, _), (b, _) = side_by_side(ctx, [pass_a, pass_b])
    return {x.sentence_id: x for x in a.sentences}, {x.sentence_id: x for x in b.sentences}


def basis_of(shared: dict[str, str], frame: Frame) -> str:
    said = {sid: st.approved_text or st.text for sid, st in frame.statements.items()}
    return hashlib.sha256(json.dumps([shared, said], sort_keys=True).encode()).hexdigest()


def passed_before(earlier: dict | None, basis: str) -> dict[tuple[str, str], list[str]]:
    """The sentences an earlier check of the paper let stand against the same record, by where
    they stand and their words, each with what it rests on. A second reading of the same words
    against the same record tells nothing new and now and then refuses them: I16's abstract lost
    at the second sign-off the opening sentence that had passed at the first."""
    if not earlier or not basis or earlier.get("basis") != basis:
        return {}
    return {
        (sid.rsplit(".s", 1)[0], c["text"]): list(c.get("spans") or [])
        for sid, c in earlier.get("checks", {}).items()
        if c.get("check") == "entailed" and c.get("text")
    }


def refused_before(earlier: dict | None, basis: str) -> dict[tuple[str, str], list[str]]:
    """The sentences an earlier check refused at two looks and could not mend, by where they
    stand and their words, each with why."""
    if not earlier or not basis or earlier.get("basis") != basis:
        return {}
    return {
        (sid.rsplit(".s", 1)[0], c["text"]): list(c.get("why") or [])
        for sid, c in earlier.get("checks", {}).items()
        if c.get("check") == "failed" and c.get("text")
    }


def verify_paper(
    ctx: RunContext,
    frame: Frame,
    paper: Paper,
    ask,
    *,
    case: dict | None = None,
    batch: int | None = None,
    rewrite: bool = True,
    audit: bool = True,
    keep_topics: bool = False,
    faults: Faults | None = None,
    earlier: dict | None = None,
    just_checked: bool = False,
) -> tuple[Paper, Report]:
    """Check every model sentence of ``paper``; rewrite, drop or flag the ones that fail. ``ask``
    is the structured-call helper of the steps (passed in so this module has no step imports);
    ``case``: the researchers' account of the study the writer was given, so the verifier
    judges from what the writer knew. ``rewrite``: False to only judge, as when ways of writing a
    section are compared: nothing is rewritten, and the planted false sentences and the ablation
    that test the verifier itself are left to the check of the whole paper. ``faults``: the guard
    of every change to the text; a rewrite that leaves the paper with a fault it did not have is
    not taken. ``audit``: False to leave the planted sentences and the ablation to the final
    check. ``keep_topics``: a paragraph's topic sentence that still fails takes the approved
    wording of the statement it carries; with none, it stays, unverified, for a later check:
    without it the paragraph has no point. A sentence approved with its section, which the
    check of that section passed, is held to this check like any other: one it finds does not
    follow is rewritten, else dropped, else kept failed where dropping it breaks a rule, so the
    paper never holds a sentence a check found does not follow unless it is open, with why.
    ``earlier``: the report of the check before this one (``passed_before``).
    ``just_checked``: that check was made in this step, of this paper, and only what changed
    since is asked: a sentence it refused, looked at twice and not mended, stands refused in the
    same words, and the test of the verifier itself is not made again (COIL run 52a0fa62: one
    paragraph put back at the sign-off had the paper's four open sentences judged and rewritten
    again, two and a half minutes)."""
    settings = ctx.settings
    batch = batch or getattr(settings, "verify_batch", 12)  # absent in a bare test host
    role = settings.verify_model_role
    shared = record(paper, frame, case)
    # A sentence of a section written free was judged at two looks when it was written, and by
    # the same two looks each time it changed: it is not judged again, nor rewritten alone
    # (spec 15, 5.6). Its check stands in the report as it is, so one refused, or standing on
    # the researcher's ruling, is listed like any sentence that did not pass.
    settled = {
        f"{p.paragraph_id}.s{n}": x
        for sec in paper.sections
        for p in sec.paragraphs
        if free_paragraph(p.paragraph_id)
        for n, x in enumerate(p.sentences, start=1)
        if x.check != "pending" and not frame.trusted(x)
    }
    judged = bool(paper.abstract) and paper.abstract == paper.abstract_judged
    items = [
        i
        for i in _items(paper, frame)
        if i.sid not in settled and not (judged and i.sid.startswith("abstract."))
    ]
    report = Report(model_sentences=len(items))
    if judged:
        for n, text in enumerate(split_sentences(paper.abstract), start=1):
            report.checks[f"abstract.s{n}"] = {
                "check": "entailed",
                "why": [],
                "text": text,
                "spans": [],
            }
    for sid, x in settled.items():
        report.checks[sid] = {
            "check": x.check,
            "why": []
            if x.check in KEPT
            else [FREE_WHY.get(x.check, "refused at two looks when it was written")],
            "text": x.text,
            "spans": [],
        }
    seed = hashlib.sha256(ctx.run_id.encode()).hexdigest()
    report.basis = basis_of(shared, frame)
    just_checked = just_checked and bool(earlier) and earlier.get("basis") == report.basis
    audit = audit and rewrite and not just_checked
    planted = canaries(frame, seed, settings.verify_canaries) if audit else []
    report.canaries = len(planted)
    known = passed_before(earlier, report.basis)
    refused_then = refused_before(earlier, report.basis) if just_checked else {}
    #: Sentences no fix is asked for: what they say cannot be said, or was not mended just now.
    given_up: set[str] = set()
    asked_now = []
    for i in items:
        where = (i.sid.rsplit(".s", 1)[0], i.text)
        if (spans := known.get(where)) is not None:
            i.check, i.spans = "entailed", spans
        elif (why := refused_then.get(where)) is not None:
            i.check, i.why = "failed", list(why)
            given_up.add(i.sid)
        else:
            asked_now.append(i)
    pool = asked_now + planted
    random.Random(seed).shuffle(pool)

    def run_pool(pool: list[Item], tag: str) -> None:
        ctx.checkpoint()
        chunks = even_parts(pool, batch, words_of)

        def asked(k: int, chunk: list[Item]):
            def job():
                try:
                    name = f"verify-{tag}-{k + 1}"
                    return _ask_batch(ctx, ask, chunk, shared, name, role, frame=frame), None
                except Exception as exc:  # noqa: BLE001 - an unanswered sentence stays pending
                    return None, exc

            return job

        # Each batch is judged against the same record, never against another batch: the
        # batches are asked at once, and judged in their order.
        answers = side_by_side(ctx, [asked(k, c) for k, c in enumerate(chunks)])
        for chunk, (got, exc) in zip(chunks, answers, strict=True):
            if got is None:
                for i in chunk:
                    i.check, i.why = "pending", [f"the verifier could not run: {exc}"[:200]]
                continue
            follows, claims = got
            for i in chunk:
                try:
                    judge(i, follows.get(i.sid), claims.get(i.sid), shared, frame)
                except Exception as exc:  # noqa: BLE001 - a broken check holds the sentence
                    # A bug in a check must not end the run: the sentence stays unverified, so
                    # the paper is a draft and the error is listed with it.
                    i.check, i.why = "pending", [f"a check failed on it: {exc!r}"[:200]]

    run_pool(pool, "1")
    # A sentence the verifier gave no answer for is asked once more, alone with the others it
    # skipped: an unanswered sentence is no finding, and it would stay open in the paper.
    unanswered = [i for i in pool if i.check == "pending"]
    if unanswered:
        run_pool(unanswered, "again")
    # A sentence the passes refuse is looked at once more, with the other refused ones, before
    # it counts as refused: one look refuses about a fifth of the sentences that do follow from
    # the record, a second look lets most of those through, and a sentence planted to be false
    # is refused at both (measured on sentences whose answer is known). A sentence a rule of
    # code fails is not asked again: code answers the same twice.
    refused = [i for i in pool if i.check == "failed" and not i.ruled]
    if refused and getattr(settings, "verify_second_look", True):  # absent in a bare test host
        first = {i.sid: list(i.why) for i in refused}
        run_pool(refused, "second")
        for i in refused:
            if i.check == "pending":  # no second answer: the first one stands
                i.check, i.why = "failed", first[i.sid]
    report.canaries_passed = [c.text for c in planted if c.check in ("entailed", "speculative")]
    # Each sentence's words before any fix: a fix the check still finds does not follow is not
    # taken, so the sentence goes back to them (a fix told to add no fact added four things the
    # source never said, and stayed, failed, as dropping it broke a rule).
    before_fix = {i.sid: i.text for i in items}
    # The paper with the rewrites taken so far: each new one is held against it.
    current = paper
    for attempt in range(settings.verify_attempts if rewrite else 0):
        failing = [i for i in items if i.check == "failed" and i.sid not in given_up]
        # Past the stage's time one rewrite is still asked for, never a second: a sentence the
        # check found does not follow is the fault a reader forgives least, and its rewrite is
        # one call a batch.
        if not failing or (attempt and out_of_time(ctx)):
            break
        # A rewrite still breaking a rule after its last try is not taken: the sentence stays as
        # it was, failed, and is asked again in the next attempt without being judged twice.
        held: set[str] = set()
        chunks = [{i.sid: i for i in failing[n : n + batch]} for n in range(0, len(failing), batch)]

        def fix(k: int, chunk: dict[str, Item], attempt: int = attempt):
            def job():
                try:
                    out, _ = ask(
                        ctx,
                        f"verify-fix-{attempt + 1}-{k + 1}",
                        role="stage",
                        system=FIX,
                        task={
                            "kind": "fix_sentences",
                            # First, so the provider reuses the repeated beginning.
                            "shared_record": shared,
                            "sentences": [
                                {
                                    "sentence_id": i.sid,
                                    "sentence": i.text,
                                    # what its check then holds it to (``fix_problems``)
                                    **(
                                        {"at_most_words": words(i.text)}
                                        if i.section == "front"
                                        else {}
                                    ),
                                    "problem": i.why,
                                    "premises": i.own,
                                }
                                for i in chunk.values()
                            ],
                        },
                        schema=FixedBatch,
                        check=lambda out, final: fix_batch_problems(chunk, out, frame),
                    )
                except Exception:  # noqa: BLE001 - an unfixed sentence stays failed
                    return None
                return out

            return job

        ctx.checkpoint()
        # A sentence is rewritten from its own problem and premises: the batches are asked at
        # once, and each rewrite is then held, in turn, to the paper as it stands by then.
        answers = side_by_side(ctx, [fix(k, c) for k, c in enumerate(chunks)])
        for chunk, fixed in zip(chunks, answers, strict=True):
            if fixed is None:
                continue
            for f in fixed.sentences:
                i = chunk.get(f.sentence_id)
                if i is None:
                    continue
                if not f.text.strip():
                    given_up.add(i.sid)
                    i.why = [*i.why, "nothing of it can be said from its premises"]
                    continue
                broken = abstract_breaks(i, f.text.strip(), items, frame)
                if broken:
                    # A rewrite of one abstract sentence is judged in the whole abstract.
                    given_up.add(i.sid)
                    i.why = [*i.why, f"its rewrite breaks the abstract: {broken[0]}"]
                    continue
                if repeated(i, f.text, items):
                    given_up.add(i.sid)
                    i.why = [*i.why, "its rewrite only repeats another sentence of the paper"]
                    continue
                broke = fix_problems(i, f.text, frame)
                if not broke and faults is not None and i.section != "front":
                    placed = with_text(current, i.sid, f.text.strip())
                    why = broken_form(faults(current), placed, faults)
                    broke = [why] if why else []
                    current = current if why else placed
                if broke:
                    held.add(i.sid)
                    i.why = [*i.why, f"its rewrite still broke a rule: {broke[0]}"]
                    continue
                i.text = f.text.strip()
                i.own = own_premises(i, frame)
        run_pool(
            [i for i in failing if i.sid not in given_up and i.sid not in held], f"fix{attempt + 1}"
        )
    for i in items:
        if i.check == "failed" and i.text != before_fix[i.sid]:
            i.text = before_fix[i.sid]
            i.own = own_premises(i, frame)
            current = with_text(current, i.sid, i.text)
            i.why = [*i.why, "its fix did not follow either: it keeps its words from before"]
    passed = [i for i in items if i.check == "entailed" and i.spans] if audit else []
    sample = random.Random(seed).sample(passed, min(len(passed), max(5, len(passed) // 10)))

    def ablated(i: Item):
        # Every premise goes, the shared record too: the same fact is often stated in more than
        # one premise, so only a sentence with nothing left to rest on must not follow.
        stripped = Item(i.sid, i.text, i.statements, i.section, own={})

        def job() -> bool:
            try:
                follows, _ = _ask_batch(
                    ctx,
                    ask,
                    [stripped],
                    {},
                    f"verify-ablate-{i.sid}",
                    role,
                    frame=frame,
                    b_too=False,
                )
            except Exception:  # noqa: BLE001 - an ablation that cannot run proves nothing
                return False
            got = follows.get(i.sid)
            return got is not None and got.follows

        return job

    still = side_by_side(ctx, [ablated(i) for i in sample])
    report.ablation_passed += [
        i.sid for i, passed_on in zip(sample, still, strict=True) if passed_on
    ]
    report.ablation = len(sample)
    if just_checked:
        report.audited_as(earlier)
    if keep_topics:
        for i in items:
            if i.check == "failed" and i.role == "topic":
                approved = _approved_text(i, frame)
                placed = with_text(current, i.sid, approved) if approved else current
                if approved and not (faults and broken_form(faults(current), placed, faults)):
                    current = placed
                    i.text, i.check = approved, "template"
                    # The topic now says its statement in its approved words: a later sentence
                    # of the paragraph that carries only that statement, with no value or source
                    # of its own, can only say it again.
                    para = i.sid.rsplit(".s", 1)[0]
                    for j in items:
                        if (
                            j is not i
                            and j.sid.rsplit(".s", 1)[0] == para
                            and j.check in ("entailed", "speculative")
                            and j.statements
                            and set(j.statements) <= set(i.statements)
                            and not token_keys(j.text)
                            and not cite_keys(j.text)
                        ):
                            j.check = "failed"
                            j.why = [*j.why, "its topic, said in its approved words, says it"]
                else:
                    i.check = "pending"
    hold = held_drops(paper, items, frame, faults) if faults is not None else set()
    applied = _apply(paper, items, frame, report, hold)
    if rewrite:
        # What code put in for a dropped sentence (a claim in its approved words, a result in
        # code's) is checked like any sentence: one that does not follow goes too.
        inserted = inserted_items(paper, applied, frame)
        if inserted:
            run_pool(inserted, "inserted")
            applied = with_inserted_checked(applied, inserted, report)
    return applied, report


def inserted_items(before: Paper, after: Paper, frame: Frame) -> list[Item]:
    """The sentences code put into ``after`` that ``before`` did not hold and that code's own
    sections do not vouch for, as items to check, each with its premises."""
    known = {
        (p.paragraph_id, s.text)
        for sec in before.sections
        for p in sec.paragraphs
        for s in p.sentences
    }
    out = []
    for sec in after.sections:
        for p in sec.paragraphs:
            near = [
                *dict.fromkeys(x for s in p.sentences for x in s.statements),
                *(f"@{k}" for k in dict.fromkeys(cite_keys(p.text))),
            ]
            for n, s in enumerate(p.sentences, start=1):
                if s.origin != "code" or frame.trusted(s) or (p.paragraph_id, s.text) in known:
                    continue
                item = Item(
                    f"{p.paragraph_id}.s{n}",
                    s.text,
                    list(s.statements),
                    sec.section_id,
                    role=s.role,
                    near=near,
                )
                item.own = own_premises(item, frame)
                out.append(item)
    return out


def with_inserted_checked(paper: Paper, inserted: list[Item], report: Report) -> Paper:
    """The paper with each sentence code put in marked as its check found it: one that does not
    follow is dropped, and a paragraph left with nothing goes with it; one the verifier could not
    answer stays, unverified."""
    by_id = {i.sid: i for i in inserted}
    for i in inserted:
        report.checks[f"{i.sid} (put in by code)"] = {
            "check": "dropped" if i.check == "failed" else i.check,
            "why": i.why,
            "text": i.text,
            "spans": i.spans,
        }
    sections = []
    for sec in paper.sections:
        paragraphs = []
        for p in sec.paragraphs:
            kept = []
            for n, s in enumerate(p.sentences, start=1):
                item = by_id.get(f"{p.paragraph_id}.s{n}")
                if item is None:
                    kept.append(s)
                elif item.check != "failed":
                    kept.append(s.model_copy(update={"check": item.check}))
            if kept:
                paragraphs.append(p.model_copy(update={"sentences": kept}))
        sections.append(sec.model_copy(update={"paragraphs": paragraphs or sec.paragraphs}))
    return paper.model_copy(update={"sections": sections})


def back_to_checked(
    paper: Paper, before: Paper, report: Report, faults: Faults
) -> tuple[Paper, list[str]]:
    """A paragraph that a revision left with a sentence the final check finds does not follow
    goes back to its words from ``before`` the review, when every sentence of it had passed
    there and going back breaks nothing the paper kept: a revision never trades a sentence that
    followed for one that does not. Returns the paper and what was put back, for the list of
    what is open (the issue the revision answered is open again)."""
    failed = sorted(
        {sid.rsplit(".s", 1)[0] for sid, c in report.checks.items() if c["check"] == "failed"}
    )
    out, undone = paper, []
    for pid in failed:
        now, was = out.paragraph(pid), before.paragraph(pid)
        if now is None or was is None:
            continue
        if [s.text for s in now.sentences] == [s.text for s in was.sentences]:
            continue  # no revision made it: it failed as it was written
        if any(s.origin == "model" and s.check not in KEPT for s in was.sentences):
            continue
        candidate = out.replace_paragraph(was)
        if broken_form(faults(out), candidate, faults):
            continue
        out = candidate
        undone.append(
            f"{pid}: a revision left a sentence that does not follow from the record; the "
            "paragraph reads as it did before the review, and what the revision answered is open"
        )
    return out, undone


def held_drops(paper: Paper, items: list[Item], frame: Frame, faults: Faults) -> set[str]:
    """The failed body sentences that stay, failed, because the paper without them breaks a rule
    the paper with them kept: a paragraph left with one sentence, a hypothesis the study could
    not settle no longer read. Dropping a sentence changes the text as a rewrite does, so it is
    held to the same guard; a sentence it holds keeps the paper a draft that shows it, never a
    paper that silently lost what only that sentence said. Each drop is tried on top of the
    drops already taken, so two that together empty a paragraph are not both taken."""
    failing = [i.sid for i in items if i.check == "failed" and i.section != "front"]
    if not failing:
        return set()
    hold = set(failing)
    before = faults(_apply(paper, items, frame, Report(), hold))
    by_id = {i.sid: i for i in items}
    for sid in failing:
        why = broken_form(before, _apply(paper, items, frame, Report(), hold - {sid}), faults)
        if why is None:
            hold.discard(sid)
        else:
            by_id[sid].why = [*by_id[sid].why, f"kept, as dropping it breaks a rule: {why}"]
    return hold


def worded(st: Statement) -> str:
    """A locked statement as a sentence of the paper says it: the researcher's approved wording,
    an objection as the doubt it raises and the paper's answer (The Craft of Research, 10.5.1),
    research left open as the question it is."""
    text = (st.approved_text or st.text).strip()
    if st.type == "acknowledgment" and text.startswith("A reader may object: "):
        objection, answer = _ack_parts(st)
        doubt = objection.strip().rstrip(".")
        doubt = doubt[:1].lower() + doubt[1:] if doubt[1:2].islower() else doubt
        return f"At first sight, it can seem that {doubt}, but {answer.strip()}"
    return text


def asked(text: str) -> str:
    """A statement of what is not known yet, as the question it leaves open."""
    body = text.strip().rstrip(".")
    if re.match(r"(?i)whether\b", body) or body.endswith("?"):
        return text.strip()
    body = body[:1].lower() + body[1:] if body[1:2].islower() else body
    return f"Whether {body} remains open."


def _approved_text(item: Item, frame: Frame) -> str:
    """The wording the researcher approved of the locked statements a sentence carries, every one
    of them: a sentence that stood for several says them all."""
    said = [worded(s) for sid in item.statements if (s := frame.statements.get(sid)) is not None]
    if len(said) < 2:
        return said[0] if said else ""
    parts = [x.rstrip(".") for x in said]
    parts[1:] = [x[:1].lower() + x[1:] if x[1:2].islower() else x for x in parts[1:]]
    return "; ".join(parts) + "."


def abstract_breaks(item: Item, text: str, items: list[Item], frame: Frame) -> list[str]:
    """What a rewrite of one abstract sentence breaks that the abstract kept: a verdict stated
    twice or typed, a result printed twice, its length. Empty for any other sentence."""
    if not item.sid.startswith("abstract.s"):
        return []
    parts = sorted(
        (o for o in items if o.sid.startswith("abstract.s")), key=lambda o: int(o.sid[10:])
    )
    title = next((o.text for o in items if o.sid == "title"), "")

    def problems(abstract: str) -> list[str]:
        front = Front.model_construct(title=title, abstract=abstract, keywords=[])
        return front_problems(front, frame, final=True) + abstract_side_problems(abstract, frame)

    before = " ".join(o.text for o in parts)
    after = " ".join(text if o is item else o.text for o in parts if o is not item or text)
    return new_problems(problems(before), problems(after))


def repeated(item: Item, text: str, items: list[Item]) -> bool:
    """A rewrite that says again what another sentence of its section says, or word for word
    what a sentence of another section says, adds nothing."""

    # The paper's own rule, in the section's order with the rewrite in its place, so that a
    # rewrite the verifier keeps is not a repeat the paper's consistency check then finds.
    def found(mine: str) -> set[tuple[str, str]]:
        seq = [
            (o.sid, mine if o is item else o.text, False)
            for o in items
            if o.section == item.section
        ]
        return {(i.sentence_id, i.why) for i in craft.near_repeats(seq)}

    if found(text) - found(item.text):
        return True
    return _norm(text) in {
        _norm(o.text) for o in items if o is not item and o.section != "front" and not o.canary
    }


def fix_problems(item: Item, text: str, frame: Frame) -> list[str]:
    """What a rewrite must not do besides the paper's own sentence rules."""
    if not text.strip():
        return []  # the sentence is dropped
    # The title and the abstract are given every statement of the paper to rest on, and list
    # none: held to the rules of a sentence that lists them, a title was asked to say "We assume
    # that …" for a warrant and went back seven times (COIL run 52a0fa62: three minutes).
    front = item.section == "front"
    sentence = Sentence(text=text, statements=[] if front else item.statements)
    out = frame.sentence_problems(item.sid, sentence)
    out += one_sentence_problems(item.sid, text)
    if frame.story is not None and item.role in STORY_ROLES:
        told = sentence.model_copy(update={"role": item.role})
        out += story_sentence_problems(
            item.sid,
            told,
            frame.story,
            frame.statements,
            frame.key_terms,
            shown_next=item.shown_next,
        )
    if META.search(_render(text, frame)):
        out.append("write the article's sentence; never mention the premises, the record or ids")
    kept = {k for k, _ in token_keys(text)}
    out += [
        f"keep {{{{{k}}}}}: code printed it, so it is right; reword what the sentence says "
        "about it, or return an empty text to drop the sentence"
        for k in dict.fromkeys(k for k, _ in token_keys(item.text))
        if k not in kept
    ]
    if front and words(text) > words(item.text):
        out.append(
            "a rewrite of the title or the abstract is no longer than the sentence it replaces"
        )
    had = {k for k, _ in token_keys(item.text)}
    out += [
        f"{{{{{k}}}}} is a value the sentence did not print: a rewrite says less, never more"
        for k in dict.fromkeys(k for k, _ in token_keys(text))
        if k not in had and not k.startswith(("fig:", "tab:"))
    ]
    return out


def fix_batch_problems(chunk: dict[str, Item], out: FixedBatch, frame: Frame) -> list[str]:
    got = {f.sentence_id: f.text for f in out.sentences}
    missing = sorted(set(chunk) - set(got))
    problems = [f"answer every sentence id: missing {missing}"] if missing else []
    for sid, text in got.items():
        if sid in chunk:
            problems += [f"{sid}: {p}" for p in fix_problems(chunk[sid], text, frame)]
    return problems


#: Sections that sum up the paper: each must state every hypothesis result it gave on its own.
SUMMING_UP = ("conclusion",)


def result_sentences(
    dropped: str, said: set[str], frame: Frame, here: set[str] | None = None
) -> list[Sentence]:
    """What a dropped sentence alone reported for an obligation of the evidence (a hypothesis's
    result, the ceiling, a deviation's rerun), as code writes it, so that dropping a sentence
    never drops a result the paper must report. A hypothesis reads as its comparison, estimate,
    interval and verdict; any other obligation as each value with its label. ``here``: the keys
    the dropped sentence's own section still prints, for a section that sums up the paper (a
    result Results states is still lost from the Conclusion if only the dropped sentence said
    it there)."""
    printed = {k for k, _ in token_keys(dropped)}
    said = set(said)
    out = []
    # Hypotheses first: their sentence carries the most, and may meet the others too.
    for o in sorted(frame.evidence.obligations, key=lambda o: o.kind != "hypothesis"):
        if not o.requires:
            continue
        part = any(k in printed for g in o.requires for k in g)
        scope = here if here is not None and o.kind == "hypothesis" else said
        met_without = all(any(k in scope for k in g) for g in o.requires)
        if not part or met_without:
            continue
        judged = next(
            (
                j
                for j in frame.evidence.judgements
                if f"report-{j.hypothesis_id}" == o.obligation_id
            ),
            None,
        )
        cid = judged.comparison_ids[0] if judged and judged.comparison_ids else None
        if cid and f"{cid}.ci" in frame.ledger:
            # The sentence code writes for the result in the Results, said in words: a table's
            # label ("A − B was …") is a cell, not a sentence.
            label = frame.ledger[cid].label.split(",")[0]
            text = core_result(frame.evidence, cid, scale=False) or (
                f"{label} was {{{{{cid}}}}} {{{{{cid}.ci}}}}; {judged.hypothesis_id} was "
                f"{{{{{judged.hypothesis_id}.verdict}}}}."
            )
        elif (base := _cases_of(o, frame)) is not None:
            # What a difference means in cases, with both ends of its interval.
            text = (
                f"For {frame.ledger[base].label.split(',')[0]}, that is {{{{{base}.cases}}}} per "
                f"test set (from {{{{{base}.cases.lo}}}} to {{{{{base}.cases.hi}}}} at "
                "the ends of the interval)."
            )
        else:
            keys = [next((k for k in g if k in printed), g[0]) for g in o.requires]
            # Each value by what it is, never by an analysis id, and an estimate with its
            # interval: an estimate alone does not say how sure it is.
            said_of = [
                f"the {without_ids(frame.ledger[k].label, frame.evidence.pkg)} was {{{{{k}}}}}"
                + (
                    f" ({_level(frame.ledger[f'{k}.ci'].label)} interval {{{{{k}.ci}}}})"
                    if f"{k}.ci" in frame.ledger and f"{k}.ci" not in keys
                    else ""
                )
                for k in keys
            ]
            text = "; ".join(said_of)
            text = text[:1].upper() + text[1:] + "."
        out.append(Sentence(text=text, role="evidence", origin="code"))
        said |= {k for k, _ in token_keys(text)}
        if here is not None:
            here |= {k for k, _ in token_keys(text)}
    return out


def _level(label: str) -> str:
    """The level an interval's ledger label gives ("95% interval of …"); 95% when it gives none."""
    found = re.search(r"\d+(?:\.\d+)?%", label)
    return found[0] if found else "95%"


def _cases_of(o, frame: Frame) -> str | None:
    """The comparison whose difference an obligation asks for in cases, when the ledger holds
    both ends of its interval in cases."""
    for g in o.requires:
        for k in g:
            base = k.removesuffix(".cases")
            if (
                k.endswith(".cases")
                and base in frame.ledger
                and f"{base}.cases.lo" in frame.ledger
                and f"{base}.cases.hi" in frame.ledger
            ):
                return base
    return None


def near_duplicate(text: str, others: Iterable[str]) -> bool:
    """Whether ``text`` says what one of ``others`` says: their content words shared over the
    shorter one's reach the share the paper's consistency check holds a repeat to, or another
    holds every content word of it. Words, not characters: a reworded copy is still a copy."""
    mine = craft.content_words(text)
    if not mine:
        return False
    for other in others:
        theirs = craft.content_words(other)
        if not theirs:
            continue
        shared = len(mine & theirs) / min(len(mine), len(theirs))
        if mine <= theirs or (
            min(len(mine), len(theirs)) >= craft.NEAR_REPEAT_WORDS and shared >= craft.NEAR_REPEAT
        ):
            return True
    return False


def story_sentences(
    dropped: Sentence,
    kept: list[Sentence],
    frame: Frame,
    section_id: str = "",
    said: set[str] | None = None,
    held: set[str] | None = None,
    failed: str = "",
) -> list[Sentence]:
    """A dropped sentence the story needs (the main point, its significance, the research left
    open) is said again in the words of the locked statement it carried, unless a sentence the
    paragraph keeps already has that role, or the statement prints values a section that only
    names results may not print. So is one that carried a claim of the paper (a conclusion or an
    implication), in any role, when no sentence its section keeps carries that claim
    (``held``): the claim was approved in those words, and the section must still say it. A
    claim the section says elsewhere is only recalled where it was dropped (what still stands of
    it after an objection or a limit); said again in full there, it is said twice. Never the
    wording the verifier has just failed (``failed``: the dropped sentence as it was checked) and
    never what the body says already, in its words or nearly: the dropped sentence would come
    back as it went, or as a repeat. What code puts in is checked again, like any sentence."""
    claims = [
        x
        for x in dropped.statements
        if getattr(frame.statements.get(x), "type", "") in ("conclusion", "implication")
        and x not in (held or set())
    ]
    if dropped.role in STORY_ROLES:
        if any(k.role == dropped.role for k in kept):
            return []
    elif not claims or any(set(k.statements) & set(claims) for k in kept):
        return []
    if dropped.role == "consequence":
        return consequence_sentence(frame, section_id)
    for sid in dropped.statements if dropped.role in STORY_ROLES else claims:
        st = frame.statements.get(sid)
        values = any(
            frame.ledger[k].kind in VALUE_KINDS
            for k, _ in token_keys(st.text if st else "")
            if k in frame.ledger
        )
        # The claim as the researcher approved it, else its statement; a hypothesis left open is
        # the question it asks, never said as a finding.
        wording = worded(st) if st is not None else ""
        if wording and st is not None and st.type == "hypothesis":
            # The question is the hypothesis as the protocol states it: the statement wraps it
            # in its verdict ("It was hypothesized that …, but H4 was deferred").
            planned = {
                h.hypothesis_id: h.statement
                for h in frame.evidence.pkg.protocol.specification.hypotheses
            }
            wording = asked(planned.get(st.hypothesis_id or sid) or wording)
        gone = failed or dropped.text
        if wording and (
            near_duplicate(wording, said or set())
            or craft.content_words(wording) == craft.content_words(gone)
        ):
            continue  # the paper says it already, or it is what the verifier just failed
        if st is not None and wording and not (values and section_id in NAMED_ONLY):
            return [
                Sentence(
                    text=wording,
                    role=dropped.role,
                    statements=[sid],
                    origin="code",
                    check="pending",
                )
            ]
    return []


#: A span that reads as a clause ("the tutoring team can rely on …"), so "whether" can take it.
CLAUSE = re.compile(r"\b(?:can|could|will|would|should|is|are|has|have|does|do)\b")


def consequence_sentence(frame: Frame, section_id: str) -> list[Sentence]:
    """The Introduction's consequence when the one written was dropped: the researchers' own
    span, as the cost of not knowing. None when the span does not read as a clause."""
    span = (frame.story.consequence if frame.story else "").strip().rstrip(".")
    if section_id != "introduction" or not CLAUSE.search(span):
        return []
    if span[:1].isupper() and not span[1:2].isupper():
        span = span[:1].lower() + span[1:]
    return [
        Sentence(
            text=f"Without this answer, it cannot be known whether {span}.",
            role="consequence",
            origin="code",
            check="entailed",
        )
    ]


#: Values a sentence prints at most; the tables show the rest.
MOST_VALUES = 4


def _values(text: str, frame: Frame) -> set[str]:
    """The results a text prints, by base key (an estimate and its interval count once)."""
    return {
        _base(k)
        for k, _ in token_keys(text)
        if k in frame.ledger and frame.ledger[k].kind in VALUE_KINDS
    }


def with_pointer(text: str, key: str) -> str:
    """The sentence with the exhibit added to its pointer in brackets, or to a new one."""
    body = text.rstrip()
    end = body[-1] if body[-1:] in ".!?" else ""
    body = body[: len(body) - len(end)]
    last = list(POINTER_GROUP.finditer(body))
    if last and last[-1].end() == len(body):
        return f"{body[:-1]}; {{{{{key}}}}}){end}"
    return f"{body} ({{{{{key}}}}}){end}"


def attach_pointers(
    paragraphs: list[list[Sentence]], keys: list[str], frame: Frame
) -> tuple[list[list[Sentence]], list[str]]:
    """Exhibits named where their values are already printed: the first sentence that prints a
    value an exhibit shows takes the exhibit in brackets, so the claim that introduces it is the
    one already made and no value is printed again. Returns the paragraphs and the exhibits no
    sentence prints a value of."""
    out = [list(p) for p in paragraphs]
    left = []
    for key in keys:
        shown = frame.shown.get(key, set())
        place = next(
            (
                (i, j)
                for i, p in enumerate(out)
                for j, s in enumerate(p)
                if shown & {_base(k) for k, _ in token_keys(s.text)}
            ),
            None,
        )
        if place is None:
            left.append(key)
            continue
        i, j = place
        out[i][j] = out[i][j].model_copy(update={"text": with_pointer(out[i][j].text, key)})
    return out, left


def pointer_sentence(key: str, frame: Frame, said: set[str] | None = None) -> Sentence:
    """A sentence code writes to name an exhibit whose only pointer was dropped and whose values
    no sentence prints. Evidence never speaks for itself: the sentence states what the exhibit
    shows, in the words of a locked statement on its values, with the exhibit in brackets, as
    long as that statement prints no value the section printed already and no more values than a
    sentence may. Otherwise it names the exhibit by its title, which the exhibit check then
    reports."""
    shown = frame.shown.get(key, set())
    said = said or set()
    claim = next(
        (
            s
            for s in frame.statements.values()
            if s.text
            and s.status != "blocked"
            and shown & set(s.keys)
            and not _values(s.text, frame) & said
            and len(_values(s.text, frame)) <= MOST_VALUES
        ),
        None,
    )
    if claim is not None:
        return Sentence(
            text=f"{claim.text.strip().rstrip('.')} ({{{{{key}}}}}).",
            role="evidence",
            statements=[claim.statement_id],
            origin="code",
        )
    title = exhibit_title(key, frame)
    return Sentence(
        text=f"{{{{{key}}}}} shows {title[:1].lower() + title[1:]}.",
        role="transition",
        origin="code",
    )


def pointer_sentences(
    keys: list[str], frame: Frame, said: set[str] | None = None
) -> list[Sentence]:
    """The pointers for several exhibits at once: exhibits whose values the same locked
    statement covers share one sentence ("… (Figure 3; Table 2)"), so no claim is said twice."""
    out: list[Sentence] = []
    by_text: dict[str, Sentence] = {}
    for key in keys:
        s = pointer_sentence(key, frame, said)
        if not s.statements:
            out.append(s)
            continue
        head = s.text.rsplit(" (", 1)[0]
        if head in by_text:
            first = by_text[head]
            joined = first.text[:-2] + f"; {{{{{key}}}}})."
            by_text[head] = first.model_copy(update={"text": joined})
            out[out.index(first)] = by_text[head]
        else:
            by_text[head] = s
            out.append(s)
    return out


def name_every_exhibit(sections: list[WrittenSection], frame: Frame) -> list[WrittenSection]:
    """Sections where every figure and table is named: code names one the writer left out, at
    the end of Results, so no exhibit is printed without a sentence that points at it. An exhibit
    whose values Results prints is named there, where they are first printed, even when a later
    section names it (Gastel and Day: a table is cited where its results are reported), so it
    is placed with the results it shows rather than where the Discussion recalls it."""
    named = {
        k
        for s in sections
        for p in s.paragraphs
        for x in p.sentences
        for k, _ in token_keys(x.text)
    }
    results = next((s for s in sections if s.section_id == "results"), None)
    in_results = [x for p in results.paragraphs for x in p.sentences] if results else []
    named_there = {k for x in in_results for k, _ in token_keys(x.text)}
    printed_there = {_base(k) for x in in_results for k, _ in token_keys(x.text)}
    missing = sorted(
        k
        for k in frame.labels
        if k not in named or (k not in named_there and frame.shown.get(k, set()) & printed_there)
    )
    if not missing:
        return sections
    out = []
    for s in sections:
        if s.section_id == "results" and s.paragraphs:
            named, left = attach_pointers([p.sentences for p in s.paragraphs], missing, frame)
            paragraphs = [
                p.model_copy(update={"sentences": x})
                for p, x in zip(s.paragraphs, named, strict=True)
            ]
            said = {k for x in named for t in x for k in _values(t.text, frame)}
            last = paragraphs[-1]
            last = last.model_copy(
                update={"sentences": [*last.sentences, *pointer_sentences(left, frame, said)]}
            )
            s = s.model_copy(update={"paragraphs": [*paragraphs[:-1], last]})
        out.append(s)
    return out


def _compares(text: str, frame: Frame) -> set[str]:
    """The hypotheses a sentence compares with prior studies: those the synthesis compared each
    source it cites on."""
    if frame.synthesis is None:
        return set()
    card_of = {s.key: s.card_id for s in frame.sources if s.card_id}
    return {
        c.hypothesis_id
        for key in cite_keys(text)
        for c in frame.synthesis.of_card(card_of.get(key, ""))
    }


def _apply(
    paper: Paper,
    items: list[Item],
    frame: Frame,
    report: Report,
    hold: set[str] | frozenset[str] = frozenset(),
) -> Paper:
    """The paper with every checked sentence in place: rewritten text kept, a failed sentence
    dropped (a paragraph left with nothing is dropped whole; what it alone reported for the
    evidence's obligations is said again by code). A failed sentence of the abstract is dropped
    when the abstract still states every required verdict and stays long enough, else kept as
    failed, so the paper is a draft. ``hold``: the failed body sentences kept as failed, whose
    drop would break a rule of the paper (``held_drops``)."""
    by_id = {i.sid: i for i in items}
    for i in items:
        report.checks[i.sid] = {"check": i.check, "why": i.why, "text": i.text, "spans": i.spans}
    # Keys still printed by a sentence that stays: a hypothesis whose result only a dropped
    # sentence printed gets its result said again by code.
    said = {k for i in items if i.check != "failed" for k, _ in token_keys(i.text)}
    # What the body says, word for word: code never says it a second time.
    body = {_norm(i.text) for i in items if i.check != "failed" and i.section != "front"}
    body |= {
        _norm(s.text)
        for sec in paper.sections
        for p in sec.paragraphs
        for s in p.sentences
        if frame.trusted(s)
    }
    said |= {
        k
        for sec in paper.sections
        for p in sec.paragraphs
        for s in p.sentences
        if frame.trusted(s)
        for k, _ in token_keys(s.text)
    }
    sections = []
    for sec in paper.sections:
        paragraphs = []
        here = (
            {
                k
                for p in sec.paragraphs
                for n, s in enumerate(p.sentences, start=1)
                if getattr(by_id.get(f"{p.paragraph_id}.s{n}"), "check", "code") != "failed"
                for k, _ in token_keys(s.text)
            }
            if sec.section_id in SUMMING_UP
            else None
        )
        # The claims a sentence of the section still carries once the failed ones go.
        held = {
            x
            for p in sec.paragraphs
            for n, s in enumerate(p.sentences, start=1)
            if getattr(by_id.get(f"{p.paragraph_id}.s{n}"), "check", "code") != "failed"
            for x in s.statements
        }
        for p in sec.paragraphs:
            kept: list[Sentence] = []
            orphans: list[str] = []
            # The comparison with prior studies is a move the section makes for each hypothesis
            # the synthesis compared: when every sentence comparing one hypothesis failed, they
            # stay, failed, so the paper is a draft that shows it, never a Discussion that
            # silently leaves a hypothesis compared with nothing.
            standing = [
                s
                for n, s in enumerate(p.sentences, start=1)
                if s.role == "comparison"
                and getattr(by_id.get(f"{p.paragraph_id}.s{n}"), "check", "code") != "failed"
            ]
            compared = {h for s in standing for h in _compares(s.text, frame)}
            if standing:
                compared.add("")  # a comparison on no compared hypothesis needs only one
            for n, s in enumerate(p.sentences, start=1):
                item = by_id.get(f"{p.paragraph_id}.s{n}")
                if item is None:
                    kept.append(s)  # code-written
                    continue
                if item.check == "failed" and (
                    item.sid in hold
                    or (
                        s.role == "comparison"
                        and not (_compares(s.text, frame) or {""}) <= compared
                    )
                ):
                    kept.append(s.model_copy(update={"text": item.text, "check": "failed"}))
                    continue
                if item.check == "failed":
                    report.checks[item.sid]["check"] = "dropped"
                    report.fallback += 1
                    orphans += [k for k, _ in token_keys(s.text) if k in frame.labels]
                    # The claim the sentence carried first, then only the results it does not
                    # print itself: a result said by both is said twice.
                    told = story_sentences(
                        s, kept, frame, sec.section_id, body, held, failed=item.text
                    )
                    held |= {x for t in told for x in t.statements}
                    body |= {_norm(x.text) for x in told}
                    kept += told
                    printed = {k for x in told for k, _ in token_keys(x.text)}
                    said |= printed
                    if here is not None:
                        here |= printed
                    for core in result_sentences(s.text, said, frame, here):
                        kept.append(core)
                        said |= {k for k, _ in token_keys(core.text)}
                    continue
                adopted = [x for x in dict.fromkeys(item.adopted) if x not in s.statements]
                kept.append(
                    s.model_copy(
                        update={
                            "text": item.text,
                            "check": item.check,
                            "statements": [*s.statements, *adopted],
                        }
                    )
                )
            named = {k for s in kept for k, _ in token_keys(s.text)}
            lost = [k for k in dict.fromkeys(orphans) if k not in named]
            if lost:
                # An exhibit whose pointer was dropped is named where its values are printed:
                # in this paragraph, else an earlier one of the section, else by a new sentence.
                both, lost = attach_pointers(
                    [kept, *(q.sentences for q in paragraphs)], lost, frame
                )
                kept = both[0]
                paragraphs = [
                    q.model_copy(update={"sentences": x})
                    for q, x in zip(paragraphs, both[1:], strict=True)
                ]
                printed = {k for x in both for t in x for k in _values(t.text, frame)}
                kept += pointer_sentences(lost, frame, printed)
            if kept:
                paragraphs.append(p.model_copy(update={"sentences": kept}))
        # A section is never emptied: with nothing left, it stays as written, failed, a draft.
        sections.append(sec.model_copy(update={"paragraphs": paragraphs or sec.paragraphs}))
    title = by_id["title"].text if "title" in by_id else paper.title
    ids = sorted((k for k in by_id if k.startswith("abstract.s")), key=lambda k: int(k[10:]))
    whole = " ".join(by_id[sid].text for sid in ids)
    passed = " ".join(by_id[sid].text for sid in ids if by_id[sid].check != "failed")
    low = frame.profile.abstract_words[0]
    # dropped only while what stays still opens on the problem the study serves (I16: its two
    # opening sentences of context failed and were dropped, and the abstract opened "We tested
    # whether weighting worsened the Brier score")
    first = (split_sentences(passed) or [""])[0]
    if (
        passed != whole
        and words(passed) >= low
        and not abstract_verdict_problems(passed, frame)
        and not abstract_opening_problems(passed, frame)
        and craft.back_reference(first) is None
    ):
        for sid in ids:
            if by_id[sid].check == "failed":
                report.checks[sid]["check"] = "dropped"
                report.fallback += 1
        abstract = passed
    else:
        # An abstract not judged here (one judged at two looks as it was written) stands.
        abstract = whole if ids else paper.abstract
    abstract = abstract_scope(abstract, frame)
    return paper.model_copy(update={"sections": sections, "title": title, "abstract": abstract})
