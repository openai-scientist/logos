"""The story of the paper, planned before a paragraph is laid out (Booth et al., *The Craft of
Research*, ch. 2-4, 7-11, 12.1, 16).

The argument is settled before a word is written: the claims are locked, argued and labelled.
This module turns that argument into the plan a writer works from:

* the **reader**: who reads, what they expect (an answer to understand, or something to do);
* the **problem**: the condition (the locked gap), and its consequence, a cost the reader pays
  while the condition lasts, in the words of a premise (never invented for "society");
* the **three-step sentence**: topic, question, significance;
* the **key terms** a reader follows through the paper;
* the **reasons** under the main point, read off the argument graph, layer by layer;
* the **acknowledgments** a reader would raise, chosen from the debate, with how fully each must
  be granted;
* the **warrants** the paper states, and why;
* what the **conclusion** adds: a new significance and the research left open.

Code builds all of it from the locked argument except three things a writer must word: the
consequence (a span copied from a premise), the three-step sentence and the choice of key terms
among the candidates code offers. Code checks those.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from typing import Literal

from logos_contract import ResearchCase
from pydantic import BaseModel, Field

from logos_writing import craft, style
from logos_writing.argument import WARRANTED, Exchange, Graph, Statement, ToulminCard
from logos_writing.evidence import VERDICT_WORDS, Judgement
from logos_writing.journal import JournalProfile
from logos_writing.paper import Frame

# ---------- the plan ----------
AckKind = Literal["other_cause", "counterexample", "definition", "method", "evidence", "action"]


class ReaderProfile(BaseModel):
    who: Literal["professional", "informed_general", "general"] = "professional"
    #: What the reader expects: an answer to understand, or one to act on (2.2).
    expects: Literal["new_facts", "understand", "practical"] = "understand"
    knows_problem: Literal["recognized", "unrecognized", "not_theirs"] = "unrecognized"
    must_convince_it_matters: bool = True
    #: The reader's field, when it is not the field whose methods the study uses.
    field: str = ""
    contradicts_beliefs: str | None = None
    #: The exchanges a reader of the field would raise first.
    standard_objections: list[str] = Field(default_factory=list)


class Consequence(BaseModel):
    source: str  # a premise id: R:case.intent, R:case.context, R:case.problem, OBJECTIVE
    span: str  # copied word for word from the source
    kind: Literal["cost", "benefit"] = "cost"


class ProblemFrame(BaseModel):
    context: list[str] = Field(default_factory=list)  # background statements
    condition: str | None = None  # the locked gap
    consequence: Consequence | None = None  # None when no premise states one: never invented
    response: Literal["point", "launch"] = "point"


class Reason(BaseModel):
    statement_id: str
    supports: str  # the main point, or another reason
    evidence: list[str] = Field(default_factory=list)  # ledger keys
    paragraphs: list[str] = Field(default_factory=list)  # filled by the blueprint


class ThreeStep(BaseModel):
    topic: str  # "We studied ..."
    question: str  # "to find out whether ..."
    significance: str  # "so that ... can ..."
    kind: Literal["pure", "applied"] = "pure"
    #: For an applied problem, the test of 4.2.4 the researcher answers at the plan checkpoint.
    applied_link: str | None = None


class Ack(BaseModel):
    exchange_id: str
    target: str
    kind: AckKind
    outcome: str
    level: Literal[1, 2, 3, 4, 5]
    grounds: list[str] = Field(default_factory=list)
    place: Literal["discussion", "limitations"]
    #: What the paper grants or answers, in the debate's words.
    text: str = ""
    #: The objection as the critic raised it, or the critical question the record answers.
    objection: str = ""
    #: The answer: the reply that settled it, or the record's.
    answer: str = ""


class WarrantUse(BaseModel):
    claim_id: str
    text: str
    why: Literal["outside_field", "reconstructed", "resisted"]
    #: No source states it: the paper states it as its own assumption (ch. 11).
    reconstructed: bool = False
    paragraph: str = ""


class ClaimCandidate(BaseModel):
    """The Conclusion's point with its logic in view (8.2.1): "Although {grant}, {claim} because
    {reason}", from parts the plan already holds. A writer may use it or not."""

    although: str  # what the claim grants: a conceded objection (ACK-…) or a limitation
    claim: str  # the main point
    because: str  # a reason the main point rests on


class Omission(BaseModel):
    item: str
    #: known-to-reader: the reader already knows it, so the Introduction omits it (16.6).
    reason: Literal["no-source", "low-priority", "said-elsewhere", "known-to-reader"]


class Ocar(BaseModel):
    """The paper's story in its four places (Schimel, *Writing Science*, 4.3, fig. 4.2): the
    opening sets out the larger problem and its people, the challenge the question, the action
    what was done and found, the resolution what it means. Each place lists the statements that
    fill it."""

    opening: list[str] = Field(default_factory=list)
    challenge: list[str] = Field(default_factory=list)
    action: list[str] = Field(default_factory=list)
    resolution: list[str] = Field(default_factory=list)


class StoryPlan(BaseModel):
    message: str  # the main point: the locked statement the paper argues for
    message_statements: list[str]
    three_step: ThreeStep | None = None
    problem: ProblemFrame
    key_terms: list[str] = Field(default_factory=list)
    reasons: list[Reason] = Field(default_factory=list)
    claim_kind: dict[str, Literal["fact", "definition", "cause", "evaluation", "policy"]] = Field(
        default_factory=dict
    )
    acknowledgments: list[Ack] = Field(default_factory=list)
    warrants: list[WarrantUse] = Field(default_factory=list)
    claim_candidates: list[ClaimCandidate] = Field(default_factory=list)
    significance: str | None = None  # the implication the conclusion carries
    further_research: list[str] = Field(default_factory=list)
    reader: ReaderProfile = Field(default_factory=ReaderProfile)
    omissions: list[Omission] = Field(default_factory=list)
    #: What the checkpoint shows the researcher beside the plan; never blocks the run.
    warnings: list[str] = Field(default_factory=list)
    ocar: Ocar = Field(default_factory=Ocar)


# ---------- what a writer chooses ----------
class StoryChoice(BaseModel):
    consequence_source: str = Field(
        description="The premise id the consequence is copied from, or empty when no premise "
        "states what the reader cannot do while the question is open"
    )
    consequence_span: str = Field(
        description="Words copied exactly from that premise: who cannot do what"
    )
    key_terms: list[str] = Field(description="Four to six of the candidate terms, as given")
    topic: str = Field(description='Step one, beginning "We studied"')
    question: str = Field(description='Step two, beginning "to find out"')
    significance: str = Field(description='Step three, beginning "so that"')


# ---------- the reader ----------
#: Verbs of an intent that asks for something to be done, not only understood (2.2.3).
ACTION = re.compile(
    r"\b(decide|choose|rely|adopt|use|plan|prioriti[sz]e|deploy|select|allocate|act)\b", re.I
)
#: Fields whose methods a study of prediction or measurement uses: a reader from one of these
#: grants their warrants without being told.
METHOD_FIELDS = re.compile(r"machine learning|statistic|data science|computer science", re.I)


def reader_of(case: ResearchCase, journal: JournalProfile | None = None) -> ReaderProfile:
    """The reader the case implies, with what the journal says of its readers over it."""
    field = next((d for d in case.domains if not METHOD_FIELDS.search(d)), "")
    out = ReaderProfile(
        expects="practical" if ACTION.search(case.intent.text) else "understand",
        field=field,
    )
    if journal is not None and journal.reader:
        out = ReaderProfile.model_validate(out.model_dump() | journal.reader)
    return out


def resisted_by(reasons: list[Reason], statements: dict[str, Statement], judged: list[Judgement]):
    """What the main point goes against: the planned hypothesis that one of its reasons
    contradicts. A reader who held it does not want the claim to be true (11.5)."""
    verdicts = {j.hypothesis_id: j for j in judged}
    for r in reasons:
        s = statements.get(r.statement_id)
        j = verdicts.get(s.hypothesis_id) if s is not None and s.hypothesis_id else None
        if j is not None and j.verdict == "contradicted":
            return f"{j.hypothesis_id}: {j.statement}"
    return None


# ---------- premises a consequence may come from ----------
def consequence_premises(frame: Frame, case: ResearchCase) -> dict[str, str]:
    """What a consequence may be copied from: the researchers' own words and the protocol's
    objective. A consequence nobody stated is not written."""
    out = {
        "R:case.intent": case.intent.text,
        "R:case.problem": case.problem.text if case.problem else "",
        "R:case.context": case.context,
        "OBJECTIVE": frame.evidence.pkg.protocol.specification.objective,
    }
    return {k: v for k, v in out.items() if v.strip()}


#: Who a consequence may not be about unless its premise names them.
REMOTE = re.compile(r"\b(society|stakeholders?|policy ?makers?|the public|humanity)\b", re.I)


def consequence_problems(source: str, span: str, premises: dict[str, str]) -> list[str]:
    if not source and not span:
        return []
    text = premises.get(source)
    if text is None:
        return [f"consequence_source {source!r} is not one of {sorted(premises)}"]
    if _norm(span) not in _norm(text) or len(span.split()) < 3:
        return [f"consequence_span is not three or more words copied from {source}"]
    return []


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("’", "'")).strip().lower()


# ---------- key terms ----------
#: Words that only name the topic: a key term says what is particular to this question (12.1.2).
GENERIC_TERMS = {
    "student",
    "students",
    "prediction",
    "predict",
    "model",
    "models",
    "data",
    "study",
    "result",
    "results",
    "dropout",
    "performance",
    "analysis",
    "method",
    # What every table of a tabular study has: they name no concept of this question.
    "input",
    "inputs",
    "feature",
    "features",
    "column",
    "columns",
}


def term_candidates(frame: Frame, statements: dict[str, Statement], message: str) -> list[str]:
    """The concepts a reader may follow through the paper (The Craft of Research, 12.1.2), one
    name each: the primary metric and any other the problem or the main point names, then one
    phrase for each concept that the sentences stating the
    problem or the main point name and that two or more parts of the study use (the question, the
    main point, the objective, the treatments, the hypotheses, the findings), most used first.

    Phrases sharing half their content words name one concept ("first-semester record",
    "first-semester inputs", "first-semester results"); it is named as the record names it (a
    treatment or a data name) when the record does, else by the phrase the parts use most. A
    phrase is left out when it is another name of a metric ("recall among the 20%"), takes a
    piece of a key metric's name ("flagged gain over GB-E"), names a model by its id ("gain over
    GB-E"), joins two concepts, holds a verb or says a result ("not shown", "larger gain")."""
    spec = frame.evidence.pkg.protocol.specification

    def of(kind: str) -> str:
        return " . ".join(s.text for s in statements.values() if s.type == kind)

    problem = f"{of('question')} . {spec.question}"
    point = statements[message].text if message in statements else ""
    parts = [
        problem,
        point,
        spec.objective,
        " . ".join(t.name for t in spec.treatments),
        of("hypothesis"),
        of("finding"),
    ]
    record = [t.name for t in spec.treatments] + [
        d.name for d in frame.evidence.pkg.provenance.data
    ]
    concepts = [_concept(p) for p in parts]
    asked = _concept(f"{problem} . {point}")
    named = set().union(*(_concept(r) for r in record))
    # A metric is a key concept when the problem or the main point speaks of it, or it is the
    # one the study is judged by; the others are reported, not followed through the paper.
    names = [
        m.name for m in spec.metrics if m.primary or craft.has_term(f"{problem} . {point}", m.name)
    ]
    metrics = [_concept(m.name) for m in spec.metrics]
    followed = [_concept(n) for n in names]
    ids = [t.treatment_id.lower() for t in spec.treatments]
    phrases = []
    for p in set().union(*(_phrases(_norm(x)) for x in parts)):
        words = set(p.split())
        mine = _concept(p)
        if not mine or words <= GENERIC_TERMS or words & (STATS_WORDS | JOINING | RESULT_WORDS):
            continue
        if any(re.fullmatch(r"[a-z]{1,3}\d+", w) for w in words):
            continue  # names a statement or a hypothesis by its id
        if _cuts_a_name(p, [t.name for t in spec.treatments]) or _cut_short(p, parts):
            continue
        if any(re.search(rf"(?<![\w-]){re.escape(t)}(?![\w-])", p) for t in ids):
            continue  # names a model by its id ("gain over GB-E"); its concept has its own name
        if len(mine & asked) < len(mine) / 2 or not mine - asked <= named:
            # A concept of neither the problem nor the main point: its words are theirs, or
            # the record's own names for what they speak of ("results" of "first-semester
            # results" beside "the first-semester record").
            continue
        if any(len(mine & m) >= len(mine) / 2 for m in metrics):
            continue  # another name of a metric
        if any(mine & m and not m <= mine for m in followed):
            continue  # a piece of a key metric's name ("flagged gain over GB-E")
        phrases.append(p)

    topic = _concept(" ".join(GENERIC_TERMS))

    def distinct(words: set[str]) -> set[str]:
        """The words that set a concept apart: a word that only names the topic ("data" of
        "enrolment data") is no sign that a part speaks of it."""
        return (words - topic) or words

    def spread(p: str) -> int:
        """How many parts of the study use the concept: most of its distinct words."""
        mine = distinct(_concept(p))
        return sum(len(mine & c) >= max(2, len(mine) * 2 / 3) or mine <= c for c in concepts)

    exact = {p: sum(craft.has_term(x, p) for x in parts) for p in phrases}
    groups: list[tuple[set[str], list[str]]] = []
    for p in sorted(phrases, key=lambda p: (-spread(p), -exact[p], len(p.split()), p)):
        mine = _concept(p)
        home = next((g for g in groups if len(mine & g[0]) >= len(mine) / 2), None)
        if home is None:
            groups.append((mine, [p]))
        else:
            home[1].append(p)
    out = list(names)
    for _, members in groups:
        # The core is what most of the group's phrases share: the concept two or more parts of
        # the study must use, whatever they call it. Where the record names the concept, the name
        # is the record's that adds the fewest words to the core, at least the one that says what
        # it is ("first-semester results", not "first semester"); else the phrase the parts use
        # most.
        counts = Counter(w for p in members for w in _concept(p))
        core = {w for w, n in counts.items() if n * 2 > len(members)}
        if spread(members[0]) < 2 and not (
            core and sum(distinct(core) <= c for c in concepts) >= 2
        ):
            continue
        named = [p for p in members if any(craft.has_term(r, p) for r in record)]

        def fit(p: str, core: set[str] = core, named: bool = bool(named)) -> tuple:
            extra = len(_concept(p) - core)
            if named:
                return (core <= _concept(p), extra >= 1, -extra, exact[p], -len(p))
            return (exact[p], -len(_concept(p)), -len(p))

        out.append(max(named or members, key=fit))
    return out[:20]


def _cut_short(phrase: str, parts: list[str]) -> bool:
    """The phrase is always followed by the same word, so it is a longer name cut short
    ("enrolment-only gradient" of "enrolment-only gradient boosting")."""
    after = set()
    for part in parts:
        text = _norm(part)
        for m in re.finditer(rf"(?<![\w-]){re.escape(phrase)}(?![\w-])", text):
            nxt = re.match(r"\s+([a-z][a-z0-9-]*)", text[m.end() :])
            after.add(nxt[1] if nxt else "")
    # A phrase before a verb or a clause word is whole ("enrolment information indicated").
    return len(after) == 1 and next(iter(after)) not in (
        "",
        *style.FUNCTION_WORDS,
        *EDGE_WORDS,
        *JOINING,
    )


def _cuts_a_name(phrase: str, names: list[str]) -> bool:
    """The phrase is a piece of a treatment's name that runs across its parts ("boosting on
    enrolment data" of "Gradient boosting on enrolment data"): a term may be a whole name or one
    of its parts (the model, what it is given), never a piece across them."""
    for name in names:
        if not craft.has_term(name, phrase):
            continue
        pieces = [name, *re.split(r"\s+(?:on|with|and|using|plus)\s+", name)]
        if not any(craft.same_term(phrase, x) for x in pieces):
            return True
    return False


#: Words that join two concepts or make a phrase a clause: a term holds none of them.
JOINING = frozenset(
    {
        "and",
        "or",
        "but",
        "nor",
        "does",
        "do",
        "did",
        "add",
        "adds",
        "added",
        "indicate",
        "indicates",
        "indicated",
        "show",
        "shows",
        "was",
        "were",
        "is",
        "are",
        "be",
        "been",
        "when",
        "whether",
        "if",
        "how",
        "holds",
        "hold",
        "held",
        "known",
        "has",
        "have",
        "had",
        "than",
        "to",
    }
)


#: Words that relate a term's words, never part of its concept.
RELATING = frozenset(
    {"among", "within", "into", "during", "after", "before", "per", "via", "using", "its", "their"}
    | {"only"}  # "enrolment-only inputs" are the enrolment inputs
)


def _concept(text: str) -> set[str]:
    """The content of a term: the stems of its words, its numbers and its abbreviations, with
    the words that only relate them left out."""
    folded = craft.style_stems(text)
    stop = craft.style_stems(" ".join(style.FUNCTION_WORDS | EDGE_WORDS | RELATING))
    numbers = set(re.findall(r"\d+(?:\.\d+)?%?", text))
    # A name of letters too short to stem ("GB-E", "LR-E") counts as one word.
    named = {
        w.lower()
        for w in re.findall(r"\b[A-Za-z0-9]+(?:-[A-Za-z0-9]+)+\b", text)
        if any(len(re.sub(r"[^a-z]", "", part.lower())) < 3 for part in w.split("-"))
    }
    return (folded - stop) | numbers | named


#: How many of a deferred hypothesis's own words make a gap that hypothesis's: a gap may share a
#: two-word name with one ("the decision point") and still be the question's.
DEFERRED_WORDS = 3


def deferred_gap(gap: str, asked: str, deferred: dict[str, str]) -> dict[str, list[str]]:
    """The deferred hypotheses a gap is worded from, each with the words of its own (those the
    question, the objective and the tested hypotheses never use) that the gap holds. A gap is the
    condition the main point resolves (The Craft of Research, 16.4); what the study left untested
    resolves nothing and is a limitation."""
    stop = _concept(asked) | craft.style_stems(" ".join(JOINING))
    said = _concept(gap)
    found = {}
    for hypothesis_id, text in deferred.items():
        own = sorted(said & (_concept(text) - stop))
        if len(own) >= DEFERRED_WORDS:
            found[hypothesis_id] = own
    return found


#: Words of the statistics every paper reports: they name no part of this question.
STATS_WORDS = {"interval", "95%", "estimate", "estimated", "mean", "difference"}
#: Words that say a result about a concept, never name it: a verdict ("not shown") or a
#: comparison ("larger gain", "higher recall").
RESULT_WORDS = frozenset(
    {w for verdict in VERDICT_WORDS.values() for w in verdict.split()}
    | {"larger", "smaller", "higher", "lower", "greater", "better", "worse", "bigger"}
    | {"more", "less", "fewer"}
)


def _phrases(text: str) -> set[str]:
    """Phrases of two to four words of a text, within one clause, with no mark in them."""
    text = re.sub(r"'s\b", "", re.sub(r"\{\{[^}]*\}\}", " . ", text))
    out = set()
    for chunk in re.split(r"[.,;:?!()]", text):
        out |= _grams(re.findall(r"[a-z][a-z0-9-]*%?|\d+%", chunk))
    return out


def _grams(words: list[str]) -> set[str]:
    """The two- to four-word runs of one clause that neither start nor end on a function word."""
    out = set()
    for n in (2, 3, 4):
        for i in range(len(words) - n + 1):
            gram = words[i : i + n]
            if {gram[0], gram[-1]} & (style.FUNCTION_WORDS | EDGE_WORDS):
                continue
            out.add(" ".join(gram))
    return out


#: Prepositions a term never starts or ends on.
EDGE_WORDS = frozenset(
    {
        "over",
        "under",
        "above",
        "below",
        "across",
        "between",
        "than",
        "per",
        "versus",
        "vs",
        "among",
        "within",
        "into",
        "during",
        "after",
        "before",
    }
)


#: How many key terms the paper runs through it: a few concepts (The Craft of Research, 12.1.2,
#: circles four or five), six at most.
KEY_TERMS = (4, 6)


def key_term_problems(terms: list[str], candidates: list[str]) -> list[str]:
    """The key terms are candidates, copied as given; four to six of them, fewer only when fewer
    are offered; and each names a concept of its own: two that share half their content words
    are two names for one thing."""
    problems = []
    known = {c.lower() for c in candidates}
    unknown = [t for t in terms if t.lower() not in known]
    if unknown:
        problems.append(f"key_terms {unknown} are not among the candidates; copy them as given")
    low, high = KEY_TERMS
    if len(terms) > high:
        problems.append(f"give at most {high} key terms")
    if len(terms) < min(low, len(candidates)):
        problems.append(f"give at least {min(low, len(candidates))} key terms")
    for n, a in enumerate(terms):
        for b in terms[n + 1 :]:
            shared = _concept(a) & _concept(b)
            if shared and len(shared) >= min(len(_concept(a)), len(_concept(b))) / 2:
                problems.append(f"key terms “{a}” and “{b}” name one concept; keep one of them")
    return problems


# ---------- the three-step sentence ----------
#: Share of a source's own words a step of the three-step sentence must keep.
STEP_OVERLAP = 0.5


def _keeps(step: str, source: str) -> bool:
    words = style.stems(source) - style.stems(" ".join(style.FUNCTION_WORDS))
    return not words or len(words & style.stems(step)) >= STEP_OVERLAP * len(words)


def three_step_problems(choice: StoryChoice, question: str, consequence: str | None) -> list[str]:
    problems = []
    if not choice.topic.startswith("We studied"):
        problems.append('topic begins "We studied"')
    if not choice.question.startswith("to find out"):
        problems.append('question begins "to find out"')
    elif "?" in choice.question or not re.match(
        r"to find out (whether|how|what|which|why|when|if)\b", choice.question
    ):
        problems.append(
            'step two is an indirect question: "to find out whether ...", "to find out how ...", '
            "with no question mark"
        )
    if not choice.significance.startswith("so that"):
        problems.append('significance begins "so that"')
    if question and not _keeps(choice.question, question):
        problems.append("the question step keeps most of the words of the locked question")
    if consequence and not _keeps(choice.significance, consequence):
        problems.append("the significance step keeps most of the words of the consequence span")
    return problems


def choice_problems(
    choice: StoryChoice, premises: dict[str, str], candidates: list[str], question: str
) -> list[str]:
    span = choice.consequence_span if choice.consequence_source else None
    intent = premises.get("R:case.intent", "")
    acts = (
        []
        if span or not ACTION.search(intent)
        else [
            "R:case.intent says what the researchers will do with the answer; while the question "
            "is open they cannot do it: copy who must do what from it as the consequence"
        ]
    )
    return (
        acts
        + consequence_problems(choice.consequence_source, choice.consequence_span, premises)
        + key_term_problems(choice.key_terms, candidates)
        + three_step_problems(choice, question, span)
    )


# ---------- the argument, read off the graph ----------
def main_point(statements: dict[str, Statement], frame: Frame) -> str | None:
    """The conclusion the paper argues for: the one that follows from the primary hypothesis's
    finding, else the first conclusion."""
    primary = {
        h.hypothesis_id
        for h in frame.evidence.pkg.protocol.specification.hypotheses
        if h.priority == "primary"
    }
    findings = {
        sid for sid, s in statements.items() if s.type == "finding" and s.hypothesis_id in primary
    }
    conclusions = [s for s in statements.values() if s.type == "conclusion"]
    first = next((s for s in conclusions if set(s.links_from) & findings), None)
    chosen = first or (conclusions[0] if conclusions else None)
    return chosen.statement_id if chosen else None


def reasons_of(message: str, graph: Graph, statements: dict[str, Statement]) -> list[Reason]:
    """The reasons under the main point, layer by layer: the premises of each inference into a
    claim, down to the data. A claim the graph draws from the data directly still rests on the
    findings that report those data: each is a reason for it. A premise no inference draws that
    prints values of the record itself (a note of the means) has those values as its evidence."""

    def data_of(node: str) -> list[str]:
        own = [r for r in graph.into(node) if r.startswith("RA:")]
        return [d.removeprefix("D:") for r in own for d in graph.into(r) if d.startswith("D:")]

    out: list[Reason] = []
    todo = [message]
    seen = {message}
    while todo:
        claim = todo.pop(0)
        premises = [p for ra in graph.into(claim) if ra.startswith("RA:") for p in graph.into(ra)]
        drawn = set(data_of(claim))
        premises += [
            sid
            for sid, s in statements.items()
            if s.type == "finding" and drawn & set(data_of(sid))
        ]
        for premise in premises:
            # A hypothesis is what the findings test, never a reason for the main point.
            if (
                premise in seen
                or premise not in statements
                or statements[premise].type == "hypothesis"
            ):
                continue
            seen.add(premise)
            evidence = data_of(premise) or (
                [] if any(graph.into(premise)) else list(statements[premise].keys)
            )
            out.append(Reason(statement_id=premise, supports=claim, evidence=evidence))
            todo.append(premise)
    return out


#: Words that make a claim an evaluation, a cause or a call to act (8.1).
EVALUATIVE = re.compile(
    r"\b(better|worse|improv\w*|outperform\w*|higher|lower|more useful|gain|benefit)\b", re.I
)
POLICY = re.compile(
    r"\b(should|must|adopt\w*|deploy\w*|recommend\w*|worth considering|consider\w*)\b", re.I
)
DEFINES = re.compile(r"\b(is defined as|we define|refers to)\b", re.I)


def claim_kind(s: Statement) -> Literal["fact", "definition", "cause", "evaluation", "policy"]:
    """What a claim needs to be granted: a fact needs evidence; an evaluation its criterion; a
    cause the design's licence; a policy that the action is feasible, worth its cost, safe and
    better than the alternatives."""
    if s.type == "finding":
        return "fact"
    if DEFINES.search(s.text):
        return "definition"
    if style.CAUSAL.search(s.text):
        return "cause"
    if s.type == "implication" and POLICY.search(s.text):
        return "policy"
    if EVALUATIVE.search(s.text):
        return "evaluation"
    return "fact"


# ---------- acknowledgments ----------
KIND_OF: dict[str, AckKind] = {
    "alternative": "other_cause",
    "warrant_competing": "other_cause",
    "subgroups": "counterexample",
    "warrant_limited": "counterexample",
    "definition": "definition",
    "measure": "method",
    "independence": "method",
    "prespecified": "method",
    "power": "method",
    "framing": "method",
    "search": "evidence",
    "counter": "evidence",
    "representative": "evidence",
    "size": "evidence",
    "warrant_reasonable": "evidence",
    "warrant_field": "evidence",
    "warrant_covers": "evidence",
    "follows": "action",
    "risks": "action",
    "alternatives": "action",
}
#: The three disagreements a reader raises most (Quick Tip, ch. 10).
PREDICTABLE = ("other_cause", "counterexample", "definition")
#: Objections the Discussion acknowledges in paragraphs of their own (10.3: not too few, not too
#: many); the rest go to the Limitations.
DISCUSSION_ACKS = 3
#: Objections that must be in the paper whatever their rank: hiding them is concealment.
MUST_SHOW = ("conceded", "undecided")


def level_of(x: Exchange, sources: set[str]) -> Literal[1, 2, 3, 4, 5]:
    """The least a paper may grant (document 04, 6.14): a concession is granted in full."""
    if x.outcome in MUST_SHOW:
        return 5
    if x.outcome == "closed_from_record":
        return 3
    return 4 if set(x.reply_grounds) & sources else 2


def acknowledgments(
    exchanges: list[Exchange],
    statements: dict[str, Statement],
    message: str | None,
    reasons: list[Reason],
    sources: set[str],
    qualifiers: dict[str, str] | None = None,
    standard: Iterable[str] = (),
) -> tuple[list[Ack], list[Omission]]:
    """The objections the paper answers, best first (10.3.1): against the main point, then the
    predictable ones, then those a source raises. Every conceded or undecided objection is in
    the paper; the Discussion takes the first three, the Limitations the other conceded ones.
    ``standard``: the exchanges a reader of the field raises first, ranked with the predictable
    ones."""
    core = {message, *(r.statement_id for r in reasons)}
    standard = set(standard)
    live = [
        x
        for x in exchanges
        if x.claim_id in statements and x.outcome in (*MUST_SHOW, "answered", "closed_from_record")
    ]

    def rank(x: Exchange) -> tuple:
        kind = KIND_OF.get(x.cq_id, "evidence")
        return (
            x.claim_id != message,
            x.claim_id not in core,
            kind not in PREDICTABLE and x.exchange_id not in standard,
            not set(x.reply_grounds) & sources,
            x.outcome not in MUST_SHOW,
        )

    out: list[Ack] = []
    omitted: list[Omission] = []
    in_discussion = 0
    qualifiers = qualifiers or {}
    for x in sorted(live, key=rank):
        # A concession the claim's own qualifier states is granted wherever the claim is said.
        carried = bool(x.qualifier) and x.qualifier in qualifiers.get(x.claim_id, "")
        must = x.outcome == "undecided" or (x.outcome == "conceded" and not carried)
        if in_discussion < DISCUSSION_ACKS and (must or (x.claim_id in core and not carried)):
            place: Literal["discussion", "limitations"] = "discussion"
            in_discussion += 1
        elif must:
            place = "limitations"
        else:
            reason = "said-elsewhere" if carried else "low-priority"
            omitted.append(Omission(item=x.exchange_id, reason=reason))
            continue
        out.append(
            Ack(
                exchange_id=x.exchange_id,
                target=x.claim_id,
                kind=KIND_OF.get(x.cq_id, "evidence"),
                outcome=x.outcome,
                level=level_of(x, sources),
                grounds=x.reply_grounds if not must else [],
                place=place,
                text=x.qualifier or x.ruling or x.challenge,
                objection=x.challenge or x.question,
                answer=x.reply or x.ruling,
            )
        )
    return out, omitted


# ---------- warrants ----------
def warrants(
    cards: list[ToulminCard],
    statements: dict[str, Statement],
    core: set[str],
    reader: ReaderProfile,
) -> list[WarrantUse]:
    """The warrants the paper states (11.5): those of the main point and its reasons that a
    reader from another field would not grant unasked, that no source states, or that the
    reader must accept before a claim they do not want to be true."""
    out = []
    for card in cards:
        s = statements.get(card.claim_id)
        if s is None or card.claim_id not in core or s.type not in WARRANTED:
            continue
        if reader.field:
            why: Literal["outside_field", "reconstructed", "resisted"] = "outside_field"
        elif card.reconstructed:
            why = "reconstructed"
        elif reader.contradicts_beliefs:
            why = "resisted"
        else:
            continue
        out.append(
            WarrantUse(
                claim_id=card.claim_id,
                text=card.warrant,
                why=why,
                reconstructed=card.reconstructed,
            )
        )
    return out


def soft_reasons(reasons: list[Reason]) -> list[str]:
    """Reasons that rest on no data of the record and on no reason that does (9.2): an argument
    that never reaches evidence."""
    grounded: set[str] = {r.statement_id for r in reasons if r.evidence}
    changed = True
    while changed:
        changed = False
        for r in reasons:
            if r.statement_id not in grounded and any(
                c.supports == r.statement_id and c.statement_id in grounded for c in reasons
            ):
                grounded.add(r.statement_id)
                changed = True
    return [r.statement_id for r in reasons if r.statement_id not in grounded]


#: The most forms of the Conclusion's point the plan offers.
MAX_CANDIDATES = 3


def claim_candidates(
    message: str | None,
    reasons: list[Reason],
    acks: list[Ack],
    statements: dict[str, Statement],
) -> list[ClaimCandidate]:
    """The main point stated with what it grants and why it holds (8.2.1): each pairs a
    conceded objection or a limitation with a reason the main point rests on directly."""
    if not message:
        return []
    grants = [ACK.format(a.exchange_id) for a in acks if a.outcome == "conceded"] + [
        sid for sid, s in statements.items() if s.type == "limitation" and s.status != "blocked"
    ]
    direct = [r.statement_id for r in reasons if r.supports == message]
    return [ClaimCandidate(although=g, claim=message, because=r) for g in grants for r in direct][
        :MAX_CANDIDATES
    ]


# ---------- the plan ----------
def build_story(
    frame: Frame,
    case: ResearchCase,
    graph: Graph,
    cards: list[ToulminCard],
    exchanges: list[Exchange],
    choice: StoryChoice | None,
) -> StoryPlan:
    """The plan from the locked argument; ``choice``: what the writer chose and code checked
    (None when the call failed: the plan then holds no consequence and no three-step sentence,
    and says so)."""
    statements = frame.statements
    message = main_point(statements, frame)
    reader = reader_of(case, frame.profile)
    reasons = reasons_of(message, graph, statements) if message else []
    reader.contradicts_beliefs = reader.contradicts_beliefs or resisted_by(
        reasons, statements, frame.evidence.judgements
    )
    core = {message, *(r.statement_id for r in reasons)} - {None}
    acks, omitted = acknowledgments(
        exchanges,
        statements,
        message,
        reasons,
        {s.key for s in frame.sources},
        {c.claim_id: c.qualifier for c in cards},
        reader.standard_objections,
    )
    gaps = [s.statement_id for s in statements.values() if s.type == "gap"]
    background = [s.statement_id for s in statements.values() if s.type == "background"]
    implications = [s.statement_id for s in statements.values() if s.type == "implication"]
    deferred = [
        s.statement_id
        for s in statements.values()
        if s.type == "hypothesis" and s.status == "deferred"
    ]
    undecided = [x.exchange_id for x in exchanges if x.outcome == "undecided"]
    warnings: list[str] = []
    consequence = None
    three = None
    terms: list[str] = []
    if choice is not None:
        terms = list(dict.fromkeys(choice.key_terms))
        if choice.consequence_source and choice.consequence_span:
            consequence = Consequence(
                source=choice.consequence_source, span=choice.consequence_span.strip()
            )
        three = ThreeStep(
            topic=choice.topic,
            question=choice.question,
            significance=choice.significance if consequence else "",
            kind="applied" if reader.expects == "practical" else "pure",
        )
        if three.kind == "applied" and consequence:
            three.applied_link = (
                f"If a reader wants {consequence.span.rstrip('.')}, would they think they could "
                f"if they found out {choice.question.removeprefix('to find out').strip()}?"
            )
    # A reader who knows the problem needs neither its common ground nor its cost (16.6).
    known = reader.knows_problem == "recognized"
    if known:
        consequence = None
        if three is not None:
            three.significance, three.applied_link = "", None
        omitted += [Omission(item=x, reason="known-to-reader") for x in ("context", "consequence")]
    elif consequence is None:
        omitted.append(Omission(item="consequence", reason="no-source"))
        warnings.append("the paper does not yet say why a reader should care")
    if len(terms) < 3:
        warnings.append("fewer than three key terms: the claim may be too general")
    if message is None:
        warnings.append("no locked conclusion: the paper has no main point to argue")
    asked = [s.statement_id for s in statements.values() if s.type in ("question", "objective")]
    ocar = Ocar(
        opening=background,
        challenge=[*asked, *gaps[:1]],
        action=[r.statement_id for r in reasons]
        or [s.statement_id for s in statements.values() if s.type == "finding"],
        resolution=[x for x in (message, implications[0] if implications else None) if x],
    )
    # A place with nothing to fill it is left out and said to be, never made up.
    omitted += [
        Omission(item=f"ocar.{place}", reason="no-source")
        for place in ("opening", "challenge", "action", "resolution")
        if not getattr(ocar, place)
    ]
    reader.standard_objections = list(
        dict.fromkeys(
            [*reader.standard_objections, *(a.exchange_id for a in acks if a.kind in PREDICTABLE)]
        )
    )
    return StoryPlan(
        message=message or "",
        message_statements=[message, *(r.statement_id for r in reasons if r.supports == message)]
        if message
        else [],
        three_step=three,
        problem=ProblemFrame(
            context=[] if known else background,
            condition=gaps[0] if gaps else None,
            consequence=consequence,
            response=frame.profile.point_position,
        ),
        key_terms=terms,
        reasons=reasons,
        claim_kind={
            sid: claim_kind(s)
            for sid, s in statements.items()
            if s.type in ("finding", "conclusion", "implication")
        },
        acknowledgments=acks,
        warrants=warrants(cards, statements, core, reader),
        claim_candidates=claim_candidates(message, reasons, acks, statements),
        significance=implications[0] if implications else None,
        further_research=deferred + undecided,
        reader=reader,
        omissions=omitted,
        warnings=warnings,
        ocar=ocar,
    )


#: The id of the statement that carries an acknowledgment, or a warrant.
ACK = "ACK-{}"
WARRANT = "W-{}"


def argued(story: StoryPlan, ledger: Iterable[str]) -> dict[str, Statement]:
    """The objections the paper answers and the warrants it states, as statements a sentence
    carries: their words are the premises the sentences that argue with them are judged
    against. ``ledger``: the keys the paper may print; an answer rests only on those."""
    known = set(ledger)
    out: dict[str, Statement] = {}
    for a in story.acknowledgments:
        sid = ACK.format(a.exchange_id)
        answer = a.answer or a.text
        grants = f" What the claim grants: {a.text}" if a.outcome == "conceded" else ""
        out[sid] = Statement(
            statement_id=sid,
            type="acknowledgment",
            status="approved",
            text=f"A reader may object: {a.objection or a.text} The paper's answer: {answer}"
            + grants,
            keys=[k for k in a.grounds if k in known],
            links_from=[a.target],
            origin="model",
        )
    for w in story.warrants:
        sid = WARRANT.format(w.claim_id)
        out[sid] = Statement(
            statement_id=sid,
            type="warrant",
            status="approved",
            text=w.text,
            links_from=[w.claim_id],
            origin="model",
        )
    return out


def story_brief(story: StoryPlan, statements: dict[str, Statement]) -> dict:
    """The plan as a writer reads it: ids with their words."""

    def said(sid: str | None) -> dict | None:
        s = statements.get(sid or "")
        return {"statement_id": s.statement_id, "text": s.text} if s else None

    return {
        "main_point": said(story.message),
        "three_step": story.three_step.model_dump(mode="json") if story.three_step else None,
        "problem": {
            "context": [said(x) for x in story.problem.context],
            "condition": said(story.problem.condition),
            "consequence": story.problem.consequence.model_dump(mode="json")
            if story.problem.consequence
            else None,
            "response": story.problem.response,
        },
        "key_terms": story.key_terms,
        "reasons": [r.model_dump(mode="json") for r in story.reasons],
        "acknowledgments": [a.model_dump(mode="json") for a in story.acknowledgments],
        "warrants": [w.model_dump(mode="json") for w in story.warrants],
        "claim_candidates": [c.model_dump(mode="json") for c in story.claim_candidates],
        "significance": said(story.significance),
        "further_research": [said(x) for x in story.further_research if x in statements],
        "reader": story.reader.model_dump(mode="json"),
    }
