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
again is dropped, or kept as ``failed`` when its paragraph has nothing else, so the paper stays a
draft. Nothing the verifier could not check counts as checked.
"""

from __future__ import annotations

import hashlib
import random
import re
from dataclasses import dataclass, field
from typing import Literal

from logos_engine import RunContext
from pydantic import BaseModel, Field

from logos_writing import craft
from logos_writing.edits import Faults, broken_form, with_text
from logos_writing.evidence import COMPARED, VERDICT_WORDS
from logos_writing.exhibits import exhibit_of
from logos_writing.paper import (
    NAMED_ONLY,
    POINTER_GROUP,
    STORY_ROLES,
    TABLES,
    DraftParagraph,
    Frame,
    Front,
    Paper,
    Sentence,
    WrittenSection,
    abstract_verdict_problems,
    front_problems,
    new_problems,
    one_sentence_problems,
    stated_verdicts,
    story_sentence_problems,
)
from logos_writing.style import split_sentences, strength_of, words
from logos_writing.tokens import VALUE_KINDS, cite_keys, render, render_value, token_keys

Check = Literal["code", "entailed", "speculative", "template", "dropped", "failed", "pending"]
KEPT = ("code", "entailed", "speculative", "template", "dropped")
#: Words that widen a claim past the study; a premise must say them too.
WIDE = re.compile(
    r"\b(all|every|always|never|generally|universally|in general|any (?:setting|institution)|"
    r"other (?:institutions|universities|countries|settings|cohorts)|everywhere)\b",
    re.I,
)
SPECULATION = re.compile(
    r"\b(one possible (?:reason|explanation) is|a possible explanation is|this may reflect|"
    r"we cannot rule out|it is possible that)\b",
    re.I,
)
SPECULATE_SECTIONS = ("discussion", "limitations")
#: A widening word inside a denial ("does not establish ... other institutions") widens nothing.
DENIED = re.compile(
    r"\b(not|no|cannot|never|nor|without|rather than|whether|unknown|untested|beyond)\b", re.I
)
#: A rewrite that talks about the check instead of the study.
META = re.compile(r"\b(premises?|shared record|verifier|read-?back)\b|\b[MSRVX]:[A-Za-z0-9]", re.I)


# ---------- what the model answers ----------
class Followed(BaseModel):
    sentence_id: str
    follows: bool
    unsupported: str = Field(default="", description="The words that do not follow, verbatim")


class PassA(BaseModel):
    sentences: list[Followed]


class Claim(BaseModel):
    claim: str
    label: Literal["supported", "contradicted", "insufficient_evidence", "not_assessable"]
    relation: Literal["restate", "aggregate", "compare", "generalize", "explain", "speculate"]
    premise: str = Field(description="The id of the premise the claim rests on, e.g. M:A1 or R:1")
    support_span: str = Field(description="Three or more words copied exactly from that premise")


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
follows. What a sentence says a cited source ([@key]) shows follows only from that source's
premise (C:key). If it does not follow, copy the words that do not
follow.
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
A transition that claims nothing has no claims.
"""

FIX = """\
You rewrite sentences of a research article, each on its own, so that each says only what its
premises and the shared record state. The problem of each names what did not follow. Keep every
mark ({{...}}): code printed each value, so the value is right and only the words around it can
be wrong. Add no new fact, and return one sentence of the article for each id: never mention the
premises, the record, the checks of the text (the verifier, the read-back) or their ids. If
nothing in a sentence can be said from its premises,
return an empty text and it is dropped.
"""


# ---------- premises ----------
def _render(text: str, frame: Frame) -> str:
    return render(text, frame.ledger, {k: k for k in frame.labels}, lambda keys: ", ".join(keys))


def record(paper: Paper, frame: Frame, case: dict | None = None) -> dict[str, str]:
    """The shared premises: the researchers' own account of the study (``case``: intent,
    question, context, constraints, as the writer is given it), the study record as code wrote
    it, and every verdict with its reason."""
    out = {
        f"R:{p.paragraph_id}": _render(p.text, frame)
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
    # Why each chosen number is what it is, in the hypothesis stage's words.
    out.update({f"R:{k}": v for k, v in frame.evidence.rationales.items()})
    for j in frame.evidence.judgements:
        out[f"V:{j.hypothesis_id}"] = (
            f"{j.hypothesis_id} was {VERDICT_WORDS[j.verdict]}: {j.reason} "
            f"({j.hypothesis_id} states: {j.statement})"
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
        listed = "; ".join(
            f"{t} ({roles[t]}) {render_value(frame.ledger[key], None)}" for _, t, key in means
        )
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
            out[f"M:{key}"] = _value_premise(key, entry, form)
        elif key in frame.labels:
            out[f"X:{key}"] = exhibit(key, frame)
    # "H2 and H4 were {{H2.verdict}}" states H4's verdict too: its premise is H4's own verdict.
    for key in sorted(stated_verdicts(text, frame.ledger)):
        if f"M:{key}" not in out and key in frame.ledger:
            out[f"M:{key}"] = _value_premise(key, frame.ledger[key], None)
    by_key = {s.key: s for s in frame.sources}
    for key in cite_keys(text):
        if key in by_key:
            out[f"C:{key}"] = source_premise(by_key[key], frame.cards)
    for sid in statements:
        st = frame.statements.get(sid)
        if st is not None:
            out[f"S:{sid}"] = f"{st.type} {sid}: {_render(st.text, frame)}"
    return out


def _value_premise(key: str, entry, form: str | None) -> str:
    """What a printed value is. A verdict is a sentence ("H2 was not shown"), the words a
    sentence that states it copies; a label ("verdict of H2: not shown") is not."""
    if key.endswith(".verdict"):
        return f"{key.removesuffix('.verdict')} was {render_value(entry, form)}."
    return f"{entry.label}: {render_value(entry, form)}"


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
    return (shown.title if shown else "") or TABLES.get(key, key)


def exhibit(key: str, frame: Frame) -> str:
    """What a figure or table is and the values it shows."""
    values = [
        f"{frame.ledger[k].label}: {render_value(frame.ledger[k], None)}"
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
    check: Check = "pending"
    why: list[str] = field(default_factory=list)
    spans: list[str] = field(default_factory=list)  # premise ids the passed claims rest on
    #: Locked statements a rewrite states in their own words although the sentence did not carry
    #: them: the sentence carries them from then on, with their strength.
    adopted: list[str] = field(default_factory=list)
    #: An earlier sentence of the body this one says word for word.
    twin: str = ""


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


def swapped_labels(text: str, frame: Frame) -> list[str]:
    """A sentence that names one value by its exact label but prints another: the part said of
    the whole ("the gain below − above … was" next to the gain below), one sibling said of
    another, or one comparison said of another. A label that names the other value's id ("A1 with a
    course-level bootstrap") says how the two relate, so it is not a swap."""
    plain = _render(text, frame).lower()
    # Only values with a label of their own: a verdict mark ("H2.verdict") has no base entry.
    printed = {b for b in (_base(k) for k, _ in token_keys(text)) if b in frame.ledger}
    bases = {b for b in (_base(k) for k in frame.ledger) if b in frame.ledger}
    out = []
    for k in sorted(printed):
        own = _short(frame.ledger[k].label)
        if own in plain:
            continue
        for j in sorted(bases - printed):
            label = _short(frame.ledger[j].label)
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
    known = " ".join([*item.own.values(), *shared.values()]).lower()
    out = []
    for m in WIDE.finditer(plain):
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
        out += frame.text_problems(item.sid, item.text)
    if frame.story is not None and item.role in STORY_ROLES:
        told = Sentence(text=item.text, statements=item.statements, role=item.role)
        out += story_sentence_problems(
            item.sid, told, frame.story, frame.statements, frame.key_terms
        )
    return list(dict.fromkeys(out))


def _of_record(premise: str, frame: Frame) -> bool:
    """A premise that is the study record itself: the code-written Methods and Data, a verdict
    with the reason code gave, or a statement code seeded from the package (not one a model
    derived, which a sentence cannot use as its own evidence)."""
    if premise.startswith(("R:", "V:")):
        return True
    st = frame.statements.get(premise[2:]) if premise.startswith("S:") else None
    return st is not None and st.origin == "record"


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
    if followed is None or claims is None:
        item.check, item.why = "pending", ["the verifier gave no answer for it"]
        return
    if not followed.follows:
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
        span_ok = source is not None and _verbatim(c.premise, c.support_span, source)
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
    out: list[Item] = []
    words = list(VERDICT_WORDS.values())
    for j in judged:
        c = by_comp[j.comparison_ids[0]]
        k = c.comparison_id
        wrong = next(w for w in words if w != VERDICT_WORDS[j.verdict] and w != "not tested")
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
            higher = control if c.estimate > 0 else target
            lower = target if c.estimate > 0 else control
            out.append(
                Item(
                    "",
                    f"{higher} did better than {lower}, by {{{{{k}}}}} {{{{{k}.ci}}}}.",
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
        out.append(
            Item("", f"{by_comp[a].label} was {{{{{b}}}}} {{{{{b}.ci}}}}.", [], "results", True)
        )
    lock = ev.pkg.protocol.lock
    if lock is not None:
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
        }


def _items(paper: Paper, frame: Frame) -> list[Item]:
    # The front sums up the paper: it may say what any locked statement says, as strongly.
    summed = [k for k, s in frame.statements.items() if s.status != "blocked"]
    out = [Item("title", paper.title, summed, "front")]
    out += [
        Item(f"abstract.s{n}", text, summed, "front")
        for n, text in enumerate(split_sentences(paper.abstract), start=1)
    ]
    for sec in paper.sections:
        for p in sec.paragraphs:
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
                    )
                )
    for item in out:
        item.own = own_premises(item, frame)
    # A sentence the body already said word for word, in any section, is said once.
    seen = {
        _norm(s.text): p.paragraph_id
        for sec in paper.sections
        for p in sec.paragraphs
        for s in p.sentences
        if frame.trusted(s)
    }
    for item in out:
        if item.section != "front":
            item.twin = seen.setdefault(_norm(item.text), item.sid)
            if item.twin == item.sid:
                item.twin = ""
    return out


def own_premises(item: Item, frame: Frame) -> dict[str, str]:
    """A sentence's premises; a consequence also rests on what the researchers said they will do
    with the answer, which the open question keeps them from doing."""
    out = premises(item.text, item.statements, frame)
    if item.role == "consequence" and frame.story is not None and frame.story.consequence:
        out["P:consequence"] = (
            "What the researchers will do with the answer, in their words: "
            f"“{frame.story.consequence}”. Until the question is answered, this cannot be settled."
        )
    return out


def _ask_batch(
    ctx, ask, items: list[Item], shared: dict[str, str], name: str, role: str, *, b_too=True
):
    """Pass A and pass B on one batch, as two calls that never see each other (pass A alone
    when ``b_too`` is False)."""
    listing = [{"sentence_id": i.sid, "sentence": i.text, "premises": i.own} for i in items]
    ids = {i.sid for i in items}

    def complete(field_: str):
        def check(out, final: bool) -> list[str]:
            got = {x.sentence_id for x in getattr(out, field_)}
            return [f"answer every sentence id: missing {sorted(ids - got)}"] if ids - got else []

        return check

    a, _ = ask(
        ctx,
        f"{name}-a",
        role=role,
        system=PASS_A,
        task={"kind": "verify_follows", "shared_record": shared, "sentences": listing},
        schema=PassA,
        check=complete("sentences"),
    )
    if not b_too:
        return {x.sentence_id: x for x in a.sentences}, {}
    b, _ = ask(
        ctx,
        f"{name}-b",
        role=role,
        system=PASS_B,
        task={
            "kind": "verify_claims",
            "sentences": [{"sentence_id": i.sid, "sentence": i.text} for i in items],
            "premises": {i.sid: i.own for i in items},
            "shared_record": shared,
        },
        schema=PassB,
        check=complete("sentences"),
    )
    return {x.sentence_id: x for x in a.sentences}, {x.sentence_id: x for x in b.sentences}


def verify_paper(
    ctx: RunContext,
    frame: Frame,
    paper: Paper,
    ask,
    *,
    case: dict | None = None,
    batch: int = 12,
    rewrite: bool = True,
    faults: Faults | None = None,
) -> tuple[Paper, Report]:
    """Check every model sentence of ``paper``; rewrite, drop or flag the ones that fail. ``ask``
    is the structured-call helper of the steps (passed in so this module has no step imports);
    ``case``: the researchers' account of the study the writer was given, so the verifier
    judges from what the writer knew. ``rewrite``: False to only judge, as when ways of writing a
    section are compared: nothing is rewritten, and the planted false sentences and the ablation
    that test the verifier itself are left to the check of the whole paper. ``faults``: the guard
    of every change to the text; a rewrite that leaves the paper with a fault it did not have is
    not taken."""
    settings = ctx.settings
    role = settings.verify_model_role
    shared = record(paper, frame, case)
    items = _items(paper, frame)
    report = Report(model_sentences=len(items))
    seed = hashlib.sha256(ctx.run_id.encode()).hexdigest()
    planted = canaries(frame, seed, settings.verify_canaries) if rewrite else []
    report.canaries = len(planted)
    pool = items + planted
    random.Random(seed).shuffle(pool)

    def run_pool(pool: list[Item], tag: str) -> None:
        for n in range(0, len(pool), batch):
            ctx.checkpoint()
            chunk = pool[n : n + batch]
            try:
                follows, claims = _ask_batch(
                    ctx, ask, chunk, shared, f"verify-{tag}-{n // batch + 1}", role
                )
            except Exception as exc:  # noqa: BLE001 - an unanswered sentence stays pending
                for i in chunk:
                    i.check, i.why = "pending", [f"the verifier could not run: {exc}"[:200]]
                continue
            for i in chunk:
                try:
                    judge(i, follows.get(i.sid), claims.get(i.sid), shared, frame)
                except Exception as exc:  # noqa: BLE001 - a broken check holds the sentence
                    # A bug in a check must not end the run: the sentence stays unverified, so
                    # the paper is a draft and the error is listed with it.
                    i.check, i.why = "pending", [f"a check failed on it: {exc!r}"[:200]]

    run_pool(pool, "1")
    report.canaries_passed = [c.text for c in planted if c.check in ("entailed", "speculative")]
    given_up: set[str] = set()
    # The paper with the rewrites taken so far: each new one is held against it.
    current = paper
    for attempt in range(settings.verify_attempts if rewrite else 0):
        failing = [i for i in items if i.check == "failed" and i.sid not in given_up]
        if not failing:
            break
        # A rewrite still breaking a rule after its last try is not taken: the sentence stays as
        # it was, failed, and is asked again in the next attempt without being judged twice.
        held: set[str] = set()
        for n in range(0, len(failing), batch):
            ctx.checkpoint()
            chunk = {i.sid: i for i in failing[n : n + batch]}
            try:
                fixed, _ = ask(
                    ctx,
                    f"verify-fix-{attempt + 1}-{n // batch + 1}",
                    role="stage",
                    system=FIX,
                    task={
                        "kind": "fix_sentences",
                        "sentences": [
                            {
                                "sentence_id": i.sid,
                                "sentence": i.text,
                                "problem": i.why,
                                "premises": i.own,
                            }
                            for i in chunk.values()
                        ],
                        "shared_record": shared,
                    },
                    schema=FixedBatch,
                    check=lambda out, final, chunk=chunk: fix_batch_problems(chunk, out, frame),
                )
            except Exception:  # noqa: BLE001 - an unfixed sentence stays failed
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
    passed = [i for i in items if i.check == "entailed" and i.spans] if rewrite else []
    sample = random.Random(seed).sample(passed, min(len(passed), max(5, len(passed) // 10)))
    for i in sample:
        # Every premise goes, the shared record too: the same fact is often stated in more than
        # one premise, so only a sentence with nothing left to rest on must not follow.
        stripped = Item(i.sid, i.text, i.statements, i.section, own={})
        try:
            follows, _ = _ask_batch(
                ctx, ask, [stripped], {}, f"verify-ablate-{i.sid}", role, b_too=False
            )
        except Exception:  # noqa: BLE001 - an ablation that cannot run proves nothing either way
            continue
        got = follows.get(i.sid)
        if got is not None and got.follows:
            report.ablation_passed.append(i.sid)
    report.ablation = len(sample)
    paper = _apply(paper, items, frame, report)
    return paper, report


def abstract_breaks(item: Item, text: str, items: list[Item], frame: Frame) -> list[str]:
    """What a rewrite of one abstract sentence breaks that the abstract kept: a verdict stated
    twice or typed, a result printed twice. Empty for any other sentence."""
    if not item.sid.startswith("abstract.s"):
        return []
    parts = sorted(
        (o for o in items if o.sid.startswith("abstract.s")), key=lambda o: int(o.sid[10:])
    )
    title = next((o.text for o in items if o.sid == "title"), "")

    def problems(abstract: str) -> list[str]:
        front = Front.model_construct(title=title, abstract=abstract, keywords=[])
        return front_problems(front, frame, final=True)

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
    sentence = Sentence(text=text, statements=item.statements)
    out = frame.sentence_problems(item.sid, sentence)
    out += one_sentence_problems(item.sid, text)
    if frame.story is not None and item.role in STORY_ROLES:
        told = sentence.model_copy(update={"role": item.role})
        out += story_sentence_problems(
            item.sid, told, frame.story, frame.statements, frame.key_terms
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
    if item.section == "front" and words(text) > words(item.text):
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
            label = frame.ledger[cid].label.split(",")[0]
            text = (
                f"{label} was {{{{{cid}}}}} {{{{{cid}.ci}}}}; {judged.hypothesis_id} was "
                f"{{{{{judged.hypothesis_id}.verdict}}}}."
            )
        else:
            keys = [next((k for k in g if k in printed), g[0]) for g in o.requires]
            text = "; ".join(f"{frame.ledger[k].label}: {{{{{k}}}}}" for k in keys) + "."
        out.append(Sentence(text=text, role="evidence", origin="code"))
        said |= {k for k, _ in token_keys(text)}
        if here is not None:
            here |= {k for k, _ in token_keys(text)}
    return out


def story_sentences(
    dropped: Sentence,
    kept: list[Sentence],
    frame: Frame,
    section_id: str = "",
    said: set[str] | None = None,
) -> list[Sentence]:
    """A dropped sentence the story needs (the main point, its significance, the research left
    open) is said again in the words of the locked statement it carried, unless a sentence the
    paragraph keeps already has that role, or the statement prints values a section that only
    names results may not print."""
    if dropped.role not in STORY_ROLES or any(k.role == dropped.role for k in kept):
        return []
    if dropped.role == "consequence":
        return consequence_sentence(frame, section_id)
    for sid in dropped.statements:
        st = frame.statements.get(sid)
        values = any(
            frame.ledger[k].kind in VALUE_KINDS
            for k, _ in token_keys(st.text if st else "")
            if k in frame.ledger
        )
        # The claim as the researcher approved it, else its statement.
        wording = (st.approved_text or st.text).strip() if st is not None else ""
        if wording and _norm(wording) in (said or set()):
            continue  # the paper says it word for word already
        if st is not None and wording and not (values and section_id in NAMED_ONLY):
            return [
                Sentence(
                    text=wording,
                    role=dropped.role,
                    statements=[sid],
                    origin="code",
                    check="entailed",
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
    the end of Results, so no exhibit is printed without a sentence that points at it."""
    named = {
        k
        for s in sections
        for p in s.paragraphs
        for x in p.sentences
        for k, _ in token_keys(x.text)
    }
    missing = sorted(k for k in frame.labels if k not in named)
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


def _apply(paper: Paper, items: list[Item], frame: Frame, report: Report) -> Paper:
    """The paper with every checked sentence in place: rewritten text kept, a failed sentence
    dropped (a paragraph left with nothing is dropped whole; what it alone reported for the
    evidence's obligations is said again by code). A failed sentence of the abstract is dropped
    when the abstract still states every required verdict and stays long enough, else kept as
    failed, so the paper is a draft."""
    by_id = {i.sid: i for i in items}
    for i in items:
        report.checks[i.sid] = {"check": i.check, "why": i.why, "text": i.text}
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
        for p in sec.paragraphs:
            kept: list[Sentence] = []
            orphans: list[str] = []
            for n, s in enumerate(p.sentences, start=1):
                item = by_id.get(f"{p.paragraph_id}.s{n}")
                if item is None:
                    kept.append(s)  # code-written
                    continue
                if item.check == "failed":
                    report.checks[item.sid]["check"] = "dropped"
                    report.fallback += 1
                    orphans += [k for k, _ in token_keys(s.text) if k in frame.labels]
                    for core in result_sentences(s.text, said, frame, here):
                        kept.append(core)
                        said |= {k for k, _ in token_keys(core.text)}
                    told = story_sentences(s, kept, frame, sec.section_id, body)
                    body |= {_norm(x.text) for x in told}
                    kept += told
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
                paragraphs.append(DraftParagraph(paragraph_id=p.paragraph_id, sentences=kept))
        # A section is never emptied: with nothing left, it stays as written, failed, a draft.
        sections.append(sec.model_copy(update={"paragraphs": paragraphs or sec.paragraphs}))
    title = by_id["title"].text
    ids = sorted((k for k in by_id if k.startswith("abstract.s")), key=lambda k: int(k[10:]))
    whole = " ".join(by_id[sid].text for sid in ids)
    passed = " ".join(by_id[sid].text for sid in ids if by_id[sid].check != "failed")
    low = frame.profile.abstract_words[0]
    if passed != whole and words(passed) >= low and not abstract_verdict_problems(passed, frame):
        for sid in ids:
            if by_id[sid].check == "failed":
                report.checks[sid]["check"] = "dropped"
                report.fallback += 1
        abstract = passed
    else:
        abstract = whole
    return paper.model_copy(update={"sections": sections, "title": title, "abstract": abstract})
