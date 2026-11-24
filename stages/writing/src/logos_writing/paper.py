"""The paper as data, and the checks every version passes.

The outline places the frozen statements in sections; a paragraph contract says what each
paragraph does, sentence by sentence; a draft paragraph is sentences, each naming the statements
it carries. Paragraph text is Markdown with the marks of :mod:`logos_writing.tokens`. The checks
here are the hard rules of the stage; each is stated in the prompt of the step it checks.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field
from pydantic.json_schema import SkipJsonSchema

from logos_writing import craft, style
from logos_writing.argument import WARRANTED, Statement
from logos_writing.evidence import Entry, Evidence, Obligation, required_verdicts
from logos_writing.journal import JournalProfile, home, homes_of
from logos_writing.sources import Source
from logos_writing.synthesis import SynthesisPlan, comparison_problems
from logos_writing.tokens import (
    NUMBER_WORDS,
    NUMERAL,
    TOKEN,
    UNRESOLVED_OPEN,
    VALUE_KINDS,
    TypedNumbers,
    cite_keys,
    denominator_problems,
    noun_repeat_problems,
    pointer_problems,
    scale_problems,
    stated_counts,
    token_keys,
    token_problems,
    typed_number_problems,
    value_list_problems,
)

TABLES = {
    "tab:main": "The planned comparisons, their robustness checks and the sensitivity analysis",
    "tab:models": "Each model's mean over the runs, by metric",
    "tab:flow": "The rows that remain after each filtering step of the analysis",
}
Role = Literal[
    "topic",
    "evidence",
    "comparison",
    "qualification",
    "transition",
    "definition",
    "method",
    "summary",
    "consequence",
    "point",
    "significance",
    "further_research",
    "placeholder",
    "launch",
]
#: The roles the story gives a sentence (The Craft of Research, 16.3, 16.8): the cost of the
#: problem, the main point, its new significance, and the research it leaves open.
STORY_ROLES = ("consequence", "point", "significance", "further_research")


# ---------- outline ----------
class OutlineSection(BaseModel):
    section_id: str
    purpose: str = Field(description="The section's job in one sentence")
    moves: list[str] = Field(description="The moves it makes, from the contract, in order")
    statements: list[str] = Field(description="Ids of the statements it carries")
    exhibits: list[str] = Field(default_factory=list, description="fig:<id> and tab:<id> it shows")


class Outline(BaseModel):
    working_title: str = Field(min_length=10)
    storyline: list[str] = Field(
        min_length=2, description="Statement ids in the order of the story"
    )
    contributions: list[str] = Field(min_length=1, max_length=5)
    sections: list[OutlineSection] = Field(min_length=1)

    def section(self, section_id: str) -> OutlineSection | None:
        return next((s for s in self.sections if s.section_id == section_id), None)


# ---------- paragraph contracts ----------
class SentencePlan(BaseModel):
    role: Role
    statements: list[str] = Field(default_factory=list)
    keys: list[str] = Field(default_factory=list, description="Ledger keys, fig:/tab: labels")
    cites: list[str] = Field(default_factory=list, description="Citation keys of verified sources")


class ParagraphContract(BaseModel):
    paragraph_id: str = Field(description="<section_id>-<n>")
    job: str = Field(description="What the paragraph does, in one sentence")
    moves: list[str]
    sentences: list[SentencePlan] = Field(min_length=1)
    obligations: list[str] = Field(default_factory=list)
    needs: list[str] = Field(
        default_factory=list,
        description="Facts the record lacks, as short noun phrases; the paragraph is written "
        "without them and they go on the authors' list to complete",
    )

    @property
    def statements(self) -> list[str]:
        return list(dict.fromkeys(s for p in self.sentences for s in p.statements))

    @property
    def keys(self) -> list[str]:
        return list(dict.fromkeys(k for p in self.sentences for k in p.keys))

    @property
    def cites(self) -> list[str]:
        return list(dict.fromkeys(c for p in self.sentences for c in p.cites))


class SectionContracts(BaseModel):
    paragraphs: list[ParagraphContract] = Field(min_length=1)


# ---------- the draft ----------
class Sentence(BaseModel):
    text: str = Field(min_length=1)
    role: Role = "evidence"
    #: "code": written by code from the package (Data, Methods); no step may change it. Hidden
    #: from the schema a model answers in, and reset to "model" on every model answer.
    origin: SkipJsonSchema[Literal["model", "code"]] = "model"
    #: What the verifier found: entailed, speculative, failed, pending (not checked yet), code.
    check: SkipJsonSchema[str] = "pending"
    statements: list[str] = Field(
        default_factory=list,
        description="Ids of the statements the sentence carries (e.g. F1, C1), from its contract; "
        "empty when it carries none. Never the statement's text.",
    )


class DraftParagraph(BaseModel):
    paragraph_id: str
    sentences: list[Sentence] = Field(min_length=1)

    @property
    def text(self) -> str:
        return " ".join(s.text.strip() for s in self.sentences)


class SectionDraft(BaseModel):
    paragraphs: list[DraftParagraph] = Field(min_length=1)


class Front(BaseModel):
    title: str = Field(min_length=10)
    abstract: str = Field(min_length=1)
    keywords: list[str] = Field(min_length=3, max_length=6)


class WrittenSection(BaseModel):
    section_id: str
    heading: str
    paragraphs: list[DraftParagraph]


class Paper(BaseModel):
    title: str
    abstract: str
    keywords: list[str]
    sections: list[WrittenSection]
    #: Statements after the body (data and code availability, AI use, declarations).
    back_matter: list[WrittenSection] = Field(default_factory=list)

    def texts(self) -> list[tuple[str, str]]:
        """(locator, text) of every part a reader sees, in reading order."""
        out = [("title", self.title), ("abstract", self.abstract)]
        for s in self.sections:
            out += [(p.paragraph_id, p.text) for p in s.paragraphs]
        return out

    def sentences(self) -> list[tuple[str, Sentence]]:
        """(sentence id, sentence) of the body: <paragraph id>.s<n>."""
        return [
            (f"{p.paragraph_id}.s{i}", s)
            for sec in self.sections
            for p in sec.paragraphs
            for i, s in enumerate(p.sentences, start=1)
        ]

    def section(self, section_id: str) -> WrittenSection | None:
        return next((s for s in self.sections if s.section_id == section_id), None)

    def paragraph(self, paragraph_id: str) -> DraftParagraph | None:
        return next(
            (p for s in self.sections for p in s.paragraphs if p.paragraph_id == paragraph_id),
            None,
        )

    def replace_paragraph(self, new: DraftParagraph) -> Paper:
        sections = [
            s.model_copy(
                update={
                    "paragraphs": [
                        new if p.paragraph_id == new.paragraph_id else p for p in s.paragraphs
                    ]
                }
            )
            for s in self.sections
        ]
        return self.model_copy(update={"sections": sections})

    def locators(self) -> set[str]:
        return (
            {loc for loc, _ in self.texts()}
            | {s.section_id for s in self.sections}
            | {sid for sid, _ in self.sentences()}
        )


# ---------- what a check needs besides the text ----------
@dataclass
class StoryNeeds:
    """What the story plan asks of the Introduction and the Conclusion."""

    message: str | None = None  # the main point
    condition: str | None = None  # the gap statement: what is not known
    consequence: str = ""  # the span the consequence sentence rests on; empty when none
    significance: str | None = None  # the implication the conclusion carries
    further: list[str] = field(default_factory=list)  # what the conclusion may leave open
    #: What the Conclusion's point may grant and give as its reason, in the form "Although …,
    #: claim because …" (8.2.1).
    although: list[str] = field(default_factory=list)
    #: The reader already knows the problem: the Introduction omits its context and cost (16.6).
    known: bool = False
    #: The Introduction ends on the main point, or on a launching point that promises it (16.4).
    response: Literal["point", "launch"] = "point"


@dataclass
class Frame:
    evidence: Evidence
    profile: JournalProfile
    sources: list[Source]  # verified only
    labels: set[str]  # fig:<id> and tab:<id> this paper may use
    allowed: TypedNumbers  # the names and list sizes a writer may type as numbers
    statements: dict[str, Statement] = field(default_factory=dict)
    strength: dict[str, str] = field(default_factory=dict)  # statement id -> allowed strength
    causes: bool = False
    significant: bool = False
    abbreviations: dict[str, str] = field(default_factory=dict)  # ABBR -> long form
    #: Each table and figure, with the ledger keys whose values it shows.
    shown: dict[str, set[str]] = field(default_factory=dict)
    #: The sentences code writes from the package, as code writes them now.
    core: set[str] = field(default_factory=set)
    #: What the story plan asks of the sections; None before the plan exists.
    story: StoryNeeds | None = None
    #: The spelling the printed paper uses.
    spelling: str = "en-US"
    #: The language of the manuscript, so its figures and captions match its text ("en"; the
    #: Platform translates a download for the reader).
    language: str = "en"
    #: How the printed paper writes counts: "cse" as numerals, "default" as written.
    numbers: str = "cse"
    #: How the printed paper names an interval: "interval" or "CI".
    interval_label: str = "interval"
    #: The glossary's terms as they read inside a sentence.
    terms: list[str] = field(default_factory=list)
    #: The key terms the story plan locks.
    key_terms: list[str] = field(default_factory=list)
    #: Whether literature cards reached the run. Without them the paper cites only the sources
    #: of its data, and the authors write what prior studies report.
    cards: bool = False
    #: The atoms of the literature cards whose sources the paper cites, each with the source's
    #: own sentence that says it (empty when no card reached the run).
    atoms: list = field(default_factory=list)
    #: How the Discussion compares the findings with the cards' studies, when it was planned.
    synthesis: SynthesisPlan | None = None
    #: Verified sources the run has no card for: listed for the authors, never cited.
    candidates: list[Source] = field(default_factory=list)
    #: The researcher's own words for the study (the case's intent, problem and context): what
    #: the system was asked, never what the reader is told.
    brief: str = ""
    #: The least an acknowledgment must grant, by the id of the statement that carries it
    #: (The Craft of Research, 10.5.1): 5 for a conceded or undecided objection.
    ack_levels: dict[str, int] = field(default_factory=dict)
    #: The warrants no source states, by the id of the statement that carries them: the paper
    #: states them as its own assumptions (ch. 11).
    assumed: set[str] = field(default_factory=set)
    #: The word the record uses for the sex or gender variable, when it uses exactly one.
    sex_term: str | None = None
    #: The classes of the outcome as the data label them ("Dropout", "Graduate").
    class_labels: set[str] = field(default_factory=set)
    #: The numbers the prose is held to where the books give none, from the settings.
    limits: craft.Limits = field(default_factory=craft.Limits)

    @property
    def card_keys(self) -> dict[str, str]:
        """card id -> the citation key of the card's paper, for the cards the paper cites."""
        return {s.card_id: s.key for s in self.sources if s.card_id}

    def placeholder(self, section_id: str) -> str | None:
        """What the authors write in place of the literature the run has not read: what prior
        studies report (Introduction) and how the findings compare with them (Discussion)."""
        if self.cards:
            return None
        spec = self.evidence.pkg.protocol.specification
        if section_id == "introduction":
            topic = (spec.title or spec.objective).rstrip(".")
            return TO_COMPLETE.format(
                f"what prior studies report on {topic[:1].lower() + topic[1:]}, with citations"
            )
        if section_id == "discussion":
            hs = required_verdicts(self.evidence.judgements)
            named = ", ".join(hs[:-1]) + f" and {hs[-1]}" if len(hs) > 1 else "".join(hs)
            return TO_COMPLETE.format(f"comparison with prior studies on {named or 'the findings'}")
        return None

    def polish(self, text: str) -> str:
        """Text as the paper prints it: one spelling, and each term in the one case it has inside
        a sentence. The stored text, which the checks read, is left as it is."""
        text = craft.polish(text, self.spelling, self.terms, self.numbers)
        if self.interval_label == "CI":
            text = INTERVAL_WORD.sub(r"\1 CI\2", text)
        return text

    @property
    def ledger(self) -> dict[str, Entry]:
        return self.evidence.ledger

    @property
    def keys(self) -> list[str]:
        return [s.key for s in self.sources]

    @property
    def obligations(self) -> dict[str, Obligation]:
        return {o.obligation_id: o for o in self.evidence.obligations}

    def text_problems(self, where: str, text: str, *, reader: bool = True) -> list[str]:
        """``reader``: the text is for the paper's reader, who never sees the writer's inputs; a
        report on those inputs (the data report) may name them."""
        problems = [
            f"{where}: {p}"
            for p in token_problems(text, self.ledger, {k: k for k in self.labels}, self.keys)
        ]
        if UNRESOLVED_OPEN in text:
            problems.append(f"{where}: a value could not be traced; print it with a valid key")
        typed = typed_number_problems(text, self.ledger, self.allowed)
        if typed:
            problems.append(
                f"{where}: typed numbers {', '.join(typed)}; print results only with {{{{key}}}} "
                "marks (a typed number may only be a year, the number of a figure or table, part "
                "of a name the package gives, a constant the protocol fixed before the results, "
                "or the size of a list such as five splits)"
            )
        if any(VERDICT_LABEL.search(x) for x in style.split_sentences(text)):
            problems.append(
                f"{where}: a verdict is said in a sentence (“H3 was {{{{H3.verdict}}}}”), never "
                "as a label after a colon or in brackets"
            )
        said = PLACEHOLDER_TEXT.sub("", text)
        vague = VAGUE_GAP.search(said)
        if vague:
            problems.append(
                f"{where}: “{vague[0]}” does not say what is not known; say concretely what is "
                "not known"
            )
        talk = None if self.cards or not reader else LITERATURE.search(said)
        if talk:
            problems.append(
                f"{where}: “{talk[0]}” speaks of what the literature holds, but no literature "
                "cards reached the run: what prior studies report is left to the authors"
            )
        inputs = SYSTEM_INPUT.search(text) if reader else None
        if inputs:
            problems.append(
                f"{where}: “{inputs[0]}” is what the writer was given, which a reader never sees; "
                "say what is known or not known (“it is not known whether …”)"
            )
        problems += [f"{where}: {p}" for p in resample_unit_problems(text, self)]
        problems += [f"{where}: {p}" for p in pointer_problems(text, self.shown)]
        problems += [f"{where}: {p}" for p in denominator_problems(text, self.ledger)]
        problems += [f"{where}: {p}" for p in noun_repeat_problems(text, self.ledger)]
        in_tables = {k for t, keys in self.shown.items() if t.startswith("tab:") for k in keys}
        problems += [
            f"{where}: {{{{{k}|pct}}}}: a table prints this value as a fraction; print it as the "
            f"table does, {{{{{k}}}}}"
            for k, form in token_keys(text)
            if form == "pct" and k in in_tables
        ]
        return problems

    def trusted(self, s: Sentence) -> bool:
        """Written by code from the package, as code writes it now: a claimed origin alone is
        not trusted."""
        # The authors' placeholder claims nothing, whoever last copied it.
        if s.role == "placeholder" and s.text in {
            self.placeholder("introduction"),
            self.placeholder("discussion"),
        }:
            return True
        if s.origin != "code":
            return False
        # A pointer code adds to its own sentence names where the values are shown and claims
        # nothing: the sentence stays code's.
        return s.text in self.core or bare_of_pointers(s.text) in {
            bare_of_pointers(c) for c in self.core
        }

    @property
    def code_printed(self) -> set[str]:
        """The results code prints itself, in the sections and the tables it writes: the
        estimate's key, for an estimate and its interval are one result."""
        keys = {k for text in self.core for k, _ in token_keys(text)}
        keys |= {k for t, shown in self.shown.items() if t.startswith("tab:") for k in shown}
        return {_result(k) for k in keys}

    def sentence_problems(self, where: str, s: Sentence) -> list[str]:
        if self.trusted(s):
            return []  # written by code from the package; a claimed origin alone is not trusted
        problems = self.text_problems(where, s.text)
        unknown = [x for x in s.statements if x not in self.statements]
        if unknown:
            problems.append(
                f"{where}: statements holds statement ids such as {sorted(self.statements)[:6]}, "
                f"never text; {unknown[:2]} is not one; leave it empty when the sentence carries "
                "no statement"
            )
        carried = [self.statements[x] for x in s.statements if x in self.statements]
        claims = [x for x in carried if x.type in ("finding", "conclusion", "implication")]
        allowed = (
            min(
                (self.strength.get(c.statement_id, "none") for c in claims),
                key=style.ORDER.__getitem__,
            )
            if claims
            else "none"
        )
        problems += [
            f"{where}: {p}"
            for p in style.hard_problems(
                s.text,
                allowed=allowed,
                causes=self.causes,
                significant=self.significant,
                inconclusive=any(c.status == "inconclusive" for c in claims),
                claim=bool(claims),
            )
        ]
        problems += [f"{where}: {p}" for p in style.sentence_style_problems(s.text)]
        problems += [f"{where}: {p}" for p in argued_problems(s, self)]
        problems += [f"{where}: {p}" for p in citing_problems(s.text, self)]
        problems += [f"{where}: {p}" for p in typed_verdict_problems(s.text, self.ledger)]
        if claims:
            problems += [f"{where}: {p}" for p in scope_problems(s.text, claims)]
        problems += [
            f"{where}: {p}"
            for p in craft.hard_problems(
                s.text,
                significant=self.significant,
                supported=self.all_supported(carried),
                exploratory=any(c.status == "exploratory" for c in carried),
                claim=bool(claims) or bool(token_keys(s.text)),
                question=where.startswith("introduction"),
                conclusion=where.startswith("conclusion"),
            )
        ]
        return problems

    def all_supported(self, carried: list[Statement]) -> bool:
        """Every hypothesis a sentence's statements rest on was supported: the findings it
        carries, and those its conclusions and implications are drawn from."""
        findings = [c for c in carried if c.type == "finding"]
        for c in carried:
            if c.type in ("conclusion", "implication"):
                findings += [
                    self.statements[x]
                    for x in c.links_from
                    if x in self.statements and self.statements[x].type == "finding"
                ]
        return bool(findings) and all(f.status == "supported" for f in findings)


#: The forms that wave an objection away (The Craft of Research, 10.5.1): right for one the
#: paper answers, never for one it concedes.
DISMISSIVE = re.compile(
    r"^(?:despite|regardless of|notwithstanding|although|while|even though)\b", re.I
)
#: How a paper states a warrant as its own assumption (ch. 11).
ASSUMES = re.compile(r"\b(?:assum\w*|we judge|rests? on|presuppos\w*)\b", re.I)
#: The two words for the variable; a paper keeps the one its record uses.
SEX_GENDER = {"sex": re.compile(r"\bsex(es)?\b", re.I), "gender": re.compile(r"\bgenders?\b", re.I)}


#: The kinds of value the study itself computed: a sentence that prints one cites no source,
#: since another paper cannot vouch for a number this study made.
OWN_VALUES = frozenset({"count", "share", "estimate", "interval", "bound"})


def citing_problems(text: str, frame: Frame) -> list[str]:
    """A sentence that cites a source: prints none of the study's own computed values; quotes
    the source only word for word; and attributes no finding to a source whose content the run
    could not read, which it may only list among the studies of its topic."""
    keys = cite_keys(text)
    if not keys:
        return []
    out = []
    own = [
        k for k, _ in token_keys(text) if k in frame.ledger and frame.ledger[k].kind in OWN_VALUES
    ]
    if own:
        out.append(
            f"a sentence that cites a source prints none of this study's values ({own[0]}): "
            "say the study's value in a sentence of its own"
        )
    by_key = {s.key: s for s in frame.sources}
    quotes = [q for k in keys if k in by_key for q in by_key[k].quotes]
    out += style.quotation_problems(text, quotes, frame.profile.quote_words)
    unread = [k for k in keys if k in by_key and by_key[k].unreadable]
    if unread and style.FINDING_VERB.search(style.plain(text)):
        out.append(
            f"the content of {unread[0]} could not be read: name it only in a list of the studies "
            "of its topic (“Studies of … include [@a; @b]”), with no finding"
        )
    return out


def argued_problems(s: Sentence, frame: Frame) -> list[str]:
    """A conceded objection is granted at its full weight; a warrant no source states is said as
    the study's assumption; the paper names sex or gender as its record does."""
    out = []
    text = style.plain(s.text)
    if any(frame.ack_levels.get(x, 0) >= 5 for x in s.statements) and DISMISSIVE.match(text):
        out.append(
            "a conceded objection is granted plainly (“It must be acknowledged that …”, “We "
            "cannot rule out that …”), never waved away with “despite” or “although”"
        )
    if any(x in frame.assumed for x in s.statements) and not ASSUMES.search(text):
        out.append(
            "a warrant no source states is the study's own assumption: say so (“We assume that "
            "…”, “This comparison rests on the assumption that …”), never as settled fact"
        )
    record = frame.sex_term
    for word, pattern in SEX_GENDER.items():
        if record and word != record and pattern.search(text):
            out.append(f"the record's variable is “{record}”; call it that, not “{word}”")
    return out


#: Words that draw a conclusion from what came before.
INFERENCE = re.compile(
    r"\b(?:therefore|thus|hence|consequently|as a result)\b|(?:^|[,;] )so\b(?! that| far)", re.I
)


def inference_problems(s: Sentence, before: set[str], frame: Frame) -> list[str]:
    """ "Therefore" draws a conclusion, so it stands only in a sentence that carries a conclusion
    or an implication whose premise an earlier sentence of the paragraph has said; anywhere else
    it asserts a step the argument does not make."""
    found = INFERENCE.search(style.plain(s.text))
    if not found:
        return []
    drawn = [
        st
        for x in s.statements
        if (st := frame.statements.get(x)) is not None and st.type in WARRANTED
    ]
    if any(set(st.links_from) & before for st in drawn):
        return []
    return [
        f"“{found[0].strip(',; ')}” draws a conclusion the paragraph has not argued for: carry the "
        "conclusion after the statement it is drawn from, or use a connective that claims no "
        "inference (“also”, “then”, “in addition”)"
    ]


#: A verdict said in words: "H2 was supported", "H4 was not shown".
TYPED_VERDICT = re.compile(
    r"\b(?:was|were|is|are)\s+(?:not\s+)?(?:supported|shown|contradicted|deferred|tested)\b",
    re.I,
)


#: Where one clause of a sentence ends and another begins.
VERDICT_CLAUSE = re.compile(r"[;:]|\b(?:while|whereas|but)\b", re.I)


def typed_verdict_problems(text: str, ledger: dict[str, Entry]) -> list[str]:
    """A hypothesis's verdict is printed by its mark, never typed: a typed verdict can say what
    the decision rule did not decide. The fix names the hypotheses whose verdict the typed word
    is: in "H1 needs a gain of 0.05; the secondary hypotheses were deferred", the word is the
    verdict of the deferred ones, not of H1."""
    verdicts = {
        k.removesuffix(".verdict"): str(e.value).lower()
        for k, e in ledger.items()
        if e.kind == "word" and k.endswith(".verdict")
    }
    out = []
    for sentence in SENTENCE_END.split(text):
        if any(k.endswith(".verdict") for k, _ in token_keys(sentence)):
            continue
        bare = TOKEN.sub(" ", sentence)
        typed = TYPED_VERDICT.search(bare)
        if re.search(r"\bwhether\b", bare, re.I) or not typed:
            continue
        named = [h for h in verdicts if re.search(rf"\b{re.escape(h)}\b", bare)]
        if not named:
            continue
        # The hypothesis the verdict is said of is one named in its own clause.
        clause = next(c for c in VERDICT_CLAUSE.split(bare) if TYPED_VERDICT.search(c))
        subject = [h for h in named if re.search(rf"\b{re.escape(h)}\b", clause)]
        word = re.sub(r"^\w+\s+", "", typed[0].lower())
        holders = [h for h, v in verdicts.items() if v == word]
        if subject or not holders:
            h = (subject or named)[0]
            out.append(
                f"the verdict of {h} is printed by its mark {{{{{h}.verdict}}}}, never typed"
            )
            continue
        who = holders[0] if len(holders) == 1 else f"{', '.join(holders[:-1])} and {holders[-1]}"
        out.append(
            f"“{typed[0]}” types the verdict of {who}: it is printed by its mark, never typed "
            f"(“{who} {'was' if len(holders) == 1 else 'were'} {{{{{holders[0]}.verdict}}}}”)"
        )
    return out


#: Words that carry a result past the sample the record holds.
WIDER = re.compile(
    r"\b(?:generally|in general|universally|in (?:other|all|any) (?:institutions?|universities|"
    r"settings?|countries|populations?|contexts?)|across (?:institutions|universities|settings|"
    r"countries))\b",
    re.I,
)
#: Words that hold such a phrase back: a limit, a doubt or a question.
HELD_BACK = re.compile(r"\b(?:not|may|might|whether|cannot|unknown|untested|remains?)\b", re.I)


def scope_problems(text: str, claims: list[Statement]) -> list[str]:
    """A claim stays within the sample of the record unless its statement says otherwise: "in
    other institutions" or "generally" is said only as a limit or a question."""
    found = WIDER.search(style.plain(text))
    if not found or HELD_BACK.search(text):
        return []
    if any(found[0].lower() in (c.approved_text or c.text).lower() for c in claims):
        return []
    return [
        f"“{found[0]}” carries the result past the sample the record holds; say it only as a "
        "limit or a question"
    ]


def subreason_issues(paper: Paper, frame: Frame) -> list[craft.Issue]:
    """A claim comes after the reasons it is drawn from, an order the stage sets itself: a
    sentence that carries a conclusion or an implication is preceded, in its paragraph or a
    paragraph before it, by every statement the claim is drawn from. A paragraph's opening
    sentence may state its point first, and the story's sentences say the point where the story
    puts it."""
    said: set[str] = set()
    out = []
    for section in paper.sections:
        for p in section.paragraphs:
            for n, s in enumerate(p.sentences, start=1):
                if n > 1 and s.role not in STORY_ROLES and not frame.trusted(s):
                    for x in s.statements:
                        st = frame.statements.get(x)
                        if st is None or st.type not in WARRANTED:
                            continue
                        skipped = [
                            y
                            for y in st.links_from
                            if y in frame.statements and y not in said | set(s.statements)
                        ]
                        if skipped:
                            out.append(
                                craft.Issue(
                                    f"{p.paragraph_id}.s{n}",
                                    craft.REVERSE_OUTLINE,
                                    f"{x} is drawn from {', '.join(skipped)}, which the paper "
                                    "has not said yet: give the reason before the claim it "
                                    "supports",
                                )
                            )
                said |= set(s.statements)
    return out


def restates(sentence: Sentence, frame: Frame) -> bool:
    """Whether a sentence says the paper's point or what it means where the story says it again:
    the Introduction ends on the point, the Discussion opens on it and the Conclusion restates
    it, so these sentences repeat one another by design."""
    return sentence.role in STORY_ROLES or any(
        (s := frame.statements.get(x)) is not None and s.type in WARRANTED
        for x in sentence.statements
    )


#: The sentence a near repeat says again: "says again what <id> said".
SAID_AGAIN = re.compile(r"^says again what (\S+) said")


def restated_elsewhere(issue: craft.Issue, sentence: Sentence, frame: Frame) -> bool:
    """A repeat the story makes on purpose: a sentence that says the point or what it means
    again in another section. Said twice within a section, it is a repeat like any other."""
    m = SAID_AGAIN.match(issue.why)
    return (
        m is not None
        and m[1].split("-", 1)[0] != issue.sentence_id.split("-", 1)[0]
        and restates(sentence, frame)
    )


def _plural(word: str) -> str:
    word = word.lower()
    return word[:-1] + "ies" if word.endswith("y") else word + "s"


#: The scope a gap carries: what prior studies leave open is open among those the paper read.
REVIEWED = re.compile(r"\bstudies reviewed\b", re.I)
SMALL = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
#: The same scope in the writer's words ("within the cited sources").
SOURCES_SCOPE = (
    r"(?:within|in|among|across)\s+the\s+(?:cited|reviewed)\s+"
    r"(?:sources|studies|papers|literature(?:\s+cards)?)(?:\s+reviewed)?"
)
#: That scope as a phrase of its own between commas ("Within the cited sources, it is not known
#: …"): code says it once, with the number of studies.
OWN_SCOPE = re.compile(rf"(?:^|,)\s*{SOURCES_SCOPE}\s*(?:,\s*|(?=\.?$))", re.I)
#: Words that open a scope of their own after "and" ("… and for the specified model").
SCOPE_OPENER = r"(?:for|in|within|on|under|at|across|among|using|with)\b"


def gap_qualifier(qualifier: str) -> str:
    """What a gap's qualifier leaves its claim to carry once code gives the gap its scope among
    the studies reviewed: the rest of it ("within the cited sources and the exact comparison"
    leaves "within the exact comparison"; "within the cited sources" leaves nothing)."""
    q = re.sub(rf"{SOURCES_SCOPE}\s+and\s+(?={SCOPE_OPENER})", "", qualifier, flags=re.I)
    q = re.sub(rf"{SOURCES_SCOPE}\s+and\s+", "within ", q, flags=re.I)
    q = re.sub(rf"{SOURCES_SCOPE}\s*[,;]?\s*", "", q, flags=re.I)
    return q.strip(" ,;")


def scoped_gap(text: str, studies: int) -> str:
    """A gap worded with its scope, the number of prior studies the paper read: what is not
    known is not known among those, never in general. A scope the writer worded on its own
    ("within the cited sources") gives way to it, so the gap says its scope once."""
    if REVIEWED.search(text) or studies < 1:
        return text
    text = re.sub(r"\s+", " ", OWN_SCOPE.sub(" ", text)).strip()
    body = re.sub(r"[\s,]*\.?$", "", text[:1].upper() + text[1:])
    n = SMALL[studies] if studies < len(SMALL) else str(studies)
    return f"{body}, among the {n} {'study' if studies == 1 else 'studies'} reviewed."


def typed_numbers(evidence: Evidence) -> TypedNumbers:
    """What a writer may type as a number in this paper: the names the package gives (a course,
    a metric, a treatment, a comparison, a figure title, an interval level), the numerals of the
    text the package wrote before the results (the population, a grid, a split, a threshold, the
    data's version and licence), and the size of every list code knows or that text states, by
    the noun that counts it. A result is never among them: it prints from a mark."""
    pkg = evidence.pkg
    spec = pkg.protocol.specification
    res = pkg.results
    names = [d.label for d in res.descriptives] + [c.label for c in res.comparisons]
    names += [m.name for m in spec.metrics] + [t.name for t in spec.treatments]
    names += [t.treatment_id for t in spec.treatments] + [d.name for d in pkg.provenance.data]
    names += [f.title for f in pkg.figures]
    # How the record says the models were tuned and fitted, and what they ran on ("five-fold
    # cross-validation", "Python 3.13"): the package's own words.
    fitting: list[str] = []
    tuning = getattr(spec, "tuning", None)
    if isinstance(tuning, dict):
        fitting += [str(v) for v in tuning.values() if v]
    for step in getattr(spec, "preprocessing", None) or []:
        if isinstance(step, dict):
            fitting += [str(v) for v in step.values() if v]
    names += fitting
    for env in pkg.provenance.environments:
        names += [str(v) for v in (env.runtime, getattr(env, "hardware", None)) if v]
    for level in {c.ci_level for c in res.comparisons if c.ci_level}:
        pct = f"{level:.0%}"
        names += [f"{pct} {w}" for w in ("confidence interval", "interval", "CI")]
    names += [a.interval for a in spec.analyses if a.interval]
    # Constants the protocol fixed before the results: what a metric measures, the thresholds of
    # a hypothesis and of its decision rule, the population, the models' grids, the splits and
    # seeds, and the data as downloaded ("17 undergraduate degrees", "C in 0.1, 1, 10",
    # "80/20", "seeds 1 to 5", "UCI record 697").
    protocol = [spec.title, spec.question, spec.objective, spec.population, spec.decision_rule]
    protocol += [spec.exclusion_rule, *spec.prior_knowledge]
    protocol += [x for m in spec.metrics for x in (m.name, m.definition, m.aggregation) if x]
    protocol += [h.statement for h in spec.hypotheses]
    protocol += [x for u in spec.units for x in (u.name, u.definition)]
    protocol += [x for g in spec.inputs for x in (g.name, g.note, g.known_at) if x]
    protocol += [x for t in spec.treatments for x in (t.name, t.model)]
    protocol += [f"{v:g}" for t in spec.treatments for grid in t.grid.values() for v in grid]
    for a in spec.analyses:
        protocol += [a.estimand, a.comparison, a.method, a.multiplicity or "", a.failure_policy]
        protocol += [a.interval or ""]  # the interval's level ("95% percentile interval")
        if a.decision is not None:
            protocol += [str(a.decision.null_value), str(a.decision.min_effect or "")]
    randomization = pkg.design.randomization
    protocol += [randomization.method, *{s.method for s in randomization.splits}]
    protocol += [str(seed) for seed in randomization.seeds]
    protocol += [level for f in spec.factors for level in f.levels]
    protocol += [x for d in pkg.provenance.data for x in (d.version, d.license, d.citation)]
    protocol += fitting
    parameters = {m[0] for text in protocol for m in NUMERAL.finditer(text)}
    # A name the protocol gives with a number ("end of semester 2") is the same name spelled
    # out ("semester two", "semester-two"), not a typed result.
    spelled = {n: w for w, n in NUMBER_WORDS.items()}
    for text in protocol:
        for noun, n in re.findall(r"\b([A-Za-z]{3,})\s+(\d{1,2})\b(?![.,]\d)", text):
            if int(n) in spelled:
                names += [f"{noun} {spelled[int(n)]}", f"{noun}-{spelled[int(n)]}"]
    lists: dict[str, set[int]] = {}

    def add(nouns: Iterable[str], n: int) -> None:
        for noun in nouns:
            lists.setdefault(noun, set()).add(n)

    hypotheses = spec.hypotheses
    add(["hypotheses"], len(hypotheses))
    for status in {h.status for h in hypotheses}:
        add(["hypotheses"], sum(h.status == status for h in hypotheses))
    add(["treatments", "models", "arms"], len(spec.treatments))
    add(["metrics"], len(spec.metrics))
    add(["analyses"], len(spec.analyses))
    add(["comparisons"], len(res.comparisons))
    add(["splits", "folds"], len(pkg.design.randomization.splits))
    add(["seeds"], len(pkg.design.randomization.seeds))
    add(["runs"], len(pkg.execution.runs))
    for n in Counter(j.treatment_id for j in pkg.design.jobs).values():
        add(["runs"], n)
    for kind in {a.analysis_class for a in spec.analyses}:
        add(["analyses"], sum(a.analysis_class == kind for a in spec.analyses))
    for g in spec.inputs:
        add(["columns"], g.columns)
    add(["figures"], len(pkg.figures))
    for env in pkg.provenance.environments:
        add(["packages"], env.packages)
    for noun, n in (c for text in protocol for c in stated_counts(text)):
        add([noun], n)
    for d in pkg.provenance.data:
        add(["classes"], len(d.classes))
        for k, v in d.facts.items():
            if isinstance(v, int) and k.endswith("s"):
                add([k.split("_")[-1]], v)
    groups: dict[str, int] = {}
    for d in res.descriptives:
        head = re.fullmatch(r"([A-Za-z]+) \S+", d.label)
        if head:
            groups[_plural(head[1])] = groups.get(_plural(head[1]), 0) + 1
    for noun, n in groups.items():
        add([noun], n)
    return TypedNumbers(names=names, lists=lists, parameters=parameters)


#: The writer's own inputs named as if a reader could see them.
#: What the authors must write themselves, as the paper prints it.
TO_COMPLETE = "[[To be completed by the authors: {}]]"
#: An interval named by its level ("95% interval"), as a journal may ask for "95% CI".
INTERVAL_WORD = re.compile(r"\b(\d+(?:\.\d+)?%) interval(s?)\b")
PLACEHOLDER_TEXT = re.compile(r"\[\[To be completed by the authors: [^\]]*\]\]")
#: Talk about what the literature holds. Without literature cards no sentence may make it: the
#: run has not read the sources, so it cannot say what they report.
LITERATURE = re.compile(
    r"\b(?:prior|previous|earlier|past|recent|other) "
    r"(?:work|works|studies|study|research|findings)\b"
    r"|\b(?:the|this|existing) literature\b|\bto (?:our|the best of our) knowledge\b"
    r"|\b(?:studies|researchers|authors) have (?:shown|found|reported|examined|used|studied)\b",
    re.I,
)
#: A knowledge gap said without saying what is not known (Schimel, Writing Science, 6.2.1:
#: "'Little is known' is fuzzy—how little is little?").
VAGUE_GAP = re.compile(
    r"\blittle is known\b|\bpoorly understood\b|\breceived (?:little|limited) attention\b", re.I
)
SYSTEM_INPUT = re.compile(
    r"\b(?:the|this|our)\s+(?:supplied|available|present|shared|given|study's|study)\s+record\b"
    r"|\bthe record (?:does|do|did|cannot|can not|shows?|states?|gives?)\b"
    r"|\b(?:the|this) (?:result )?package\b|\bthe ledger\b",
    re.I,
)
#: An exhibit pointer in brackets, "({{fig:fig2}})" or "({{fig:fig2}}; {{tab:main}})".
POINTER_GROUP = re.compile(r"\s*\((?:\{\{(?:fig|tab):[^}]+\}\}(?:;\s*)?)+\)")


def bare_of_pointers(text: str) -> str:
    return POINTER_GROUP.sub("", text)


#: Where one sentence ends and the next begins, in running text with marks.
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def stated_verdicts(text: str, ledger: dict[str, Entry]) -> set[str]:
    """The verdict keys a text states: by the mark itself, or by naming the hypothesis in a
    sentence whose verdict mark prints the same verdict ("H2 and H4 were {{H2.verdict}}")."""
    verdicts = {
        k.removesuffix(".verdict"): str(e.value)
        for k, e in ledger.items()
        if e.kind == "word" and k.endswith(".verdict")
    }
    out: set[str] = set()
    for sentence in SENTENCE_END.split(text):
        marks = [k for k, _ in token_keys(sentence) if k.removesuffix(".verdict") in verdicts]
        out |= {k for k in marks if k.endswith(".verdict")}
        said = {verdicts[k.removesuffix(".verdict")] for k in marks if k.endswith(".verdict")}
        if not said:
            continue  # no verdict mark: the sentence names no hypothesis by its verdict
        bare = TOKEN.sub(" ", sentence)
        out |= {
            f"{h}.verdict"
            for h, v in verdicts.items()
            if v in said and re.search(rf"\b{re.escape(h)}\b", bare)
        }
    return out


def met(
    obligation: Obligation,
    text: str,
    ledger: dict[str, Entry] | None = None,
    printed: Iterable[str] = (),
) -> bool:
    """``printed``: the results code prints itself (Methods, the tables), which meet a group
    wherever the text names them."""
    return _meets(obligation, _used(text, ledger or {}), set(printed))


def _used(text: str, ledger: dict[str, Entry]) -> set[str]:
    """The keys a text prints by a mark, and the verdicts it states."""
    return {k for k, _ in token_keys(text)} | stated_verdicts(text, ledger)


def _meets(obligation: Obligation, used: set[str], done: set[str]) -> bool:
    return all(any(k in used or _result(k) in done for k in group) for group in obligation.requires)


def unmet_obligations(paper: Paper, frame: Frame) -> list[Obligation]:
    """The obligations with requirements the paper does not meet, each checked in the text
    ``obligation_text`` gives it. Obligations checked in the same text read its keys once."""
    body = "\n".join(text for _, text in paper.texts())
    done = frame.code_printed
    used: dict[str, set[str]] = {}
    out = []
    for o in frame.evidence.obligations:
        if not o.requires:
            continue
        text = obligation_text(paper, o, body)
        if text not in used:
            used[text] = _used(text, frame.ledger)
        if not _meets(o, used[text], done):
            out.append(o)
    return out


def obligation_text(paper: Paper, obligation: Obligation, body: str) -> str:
    """The text an obligation is met in: the verdicts in their own section, since stating them
    once in Results does not put them in the conclusion; anything else anywhere in the body."""
    if obligation.kind != "verdicts":
        return body
    sec = paper.section(home(obligation.section, [s.section_id for s in paper.sections]))
    return "\n".join(p.text for p in sec.paragraphs) if sec else ""


def internal_ids(frame: Frame) -> set[str]:
    """The study's own ids for its hypotheses, analyses, comparisons and deviations: names the
    body defines, which a reader of the abstract alone never sees defined."""
    pkg = frame.evidence.pkg
    spec = pkg.protocol.specification
    ids = {h.hypothesis_id for h in spec.hypotheses} | {a.analysis_id for a in spec.analyses}
    ids |= {c.comparison_id for c in pkg.results.comparisons}
    ids |= {a.analysis_id for a in pkg.results.added_analyses}
    ids |= {d.deviation_id for d in pkg.protocol.deviations}
    return ids


def abstract_id_problems(abstract: str, frame: Frame) -> list[str]:
    """The abstract stands alone (Gastel and Day, ch. 9 and ch. 32): an abbreviation, and a
    study's own id such as a model's or a hypothesis's, is used in it only when it is used at
    least three times there, and is then defined there at its first use as "long form (ABBR)";
    otherwise it is written out."""
    bare = TOKEN.sub(" ", abstract)
    names = internal_ids(frame) | set(frame.abbreviations)
    names |= {a for a in style.ABBREV.findall(style.plain(abstract)) if a not in style.COMMON}
    out = []
    for name in sorted(names):
        uses = list(re.finditer(rf"(?<![\w-]){re.escape(name)}(?![\w-])", bare))
        if not uses:
            continue
        defined = bare[: uses[0].start()].rstrip().endswith("(")
        if len(uses) < 3:
            out.append(
                f"abstract: “{name}” is used {len(uses)} time(s); an abbreviation or a study id "
                "is used in an abstract only three times or more: write out what it is (“the "
                "hypothesis that first-semester results add to enrolment data”), and state a "
                "verdict by its mark (“… was {{H1.verdict}}”)"
            )
        elif not defined:
            out.append(f"abstract: define “{name}” at its first use, as “long form ({name})”")
    out += same_verdict_problems(abstract, frame)
    return out


#: Verdicts said in a pair "… {{H2.verdict}} and {{H4.verdict}}, respectively".
RESPECTIVELY = re.compile(
    r"\{\{\s*([\w.-]+\.verdict)\s*\}\}\s*(?:,\s*)?and\s*\{\{\s*([\w.-]+\.verdict)\s*\}\}[^.]*?"
    r"\brespectively\b"
)


def same_verdict_problems(text: str, frame: Frame) -> list[str]:
    """Two verdicts said "respectively" that are the same verdict read "were not shown and not
    shown, respectively": each goes in its own sentence, with what its hypothesis was."""
    out = []
    for m in RESPECTIVELY.finditer(text):
        a, b = frame.ledger.get(m[1]), frame.ledger.get(m[2])
        if a is not None and b is not None and a.value == b.value:
            out.append(
                f"abstract: {m[1]} and {m[2]} are the same verdict, which reads “… and …, "
                "respectively” twice over; give each its own sentence with what its hypothesis "
                f"was (“The hypothesis that … was {{{{{m[1]}}}}}. The hypothesis that … was "
                f"{{{{{m[2]}}}}}.”)"
            )
    return out


def abstract_verdict_problems(abstract: str, frame: Frame) -> list[str]:
    """The abstract states the verdict of every hypothesis the conclusion must state."""
    stated = stated_verdicts(abstract, frame.ledger)
    missing = [
        h for h in required_verdicts(frame.evidence.judgements) if f"{h}.verdict" not in stated
    ]
    if not missing:
        return []
    return [
        f"abstract: states no verdict for {', '.join(missing)}; state each with its mark "
        f"({{{{{missing[0]}.verdict}}}}), whatever the verdict"
    ]


# ---------- checks ----------
def outline_problems(o: Outline, frame: Frame, frozen: list[str]) -> list[str]:
    """``frozen``: the statements the paper must carry (the locked claims and their context)."""
    problems: list[str] = []
    order = [s.section_id for s in frame.profile.sections]
    ids = [s.section_id for s in o.sections]
    unknown = [s for s in ids if s not in order]
    if unknown:
        problems.append(f"unknown section ids {unknown}; use only {order}")
    missing = [
        s.section_id for s in frame.profile.sections if s.required and s.section_id not in ids
    ]
    if missing:
        problems.append(f"required sections missing: {missing}")
    known = [s for s in ids if s in order]
    if known != sorted(known, key=order.index) or len(set(ids)) != len(ids):
        problems.append(f"sections must appear once each, in this order: {order}")
    for sec in o.sections:
        spec = frame.profile.section(sec.section_id)
        if spec is None:
            continue
        bad = [m for m in sec.moves if m not in spec.moves]
        if bad:
            problems.append(f"{sec.section_id}: moves {bad} are not in its contract {spec.moves}")
        unknown_st = [x for x in sec.statements if x not in frame.statements]
        if unknown_st:
            problems.append(f"{sec.section_id}: unknown statements {unknown_st}")
        bad_ex = [x for x in sec.exhibits if x not in frame.labels]
        if bad_ex:
            problems.append(f"{sec.section_id}: unknown exhibits {bad_ex}")
    implied = any(s.type == "implication" for s in frame.statements.values())
    for sid in frozen:
        st = frame.statements.get(sid)
        if st is None:
            continue
        homes = [h for h in homes_of(sid, st.type, implied) if o.section(h)]
        if homes and sid not in o.section(homes[0]).statements:  # type: ignore[union-attr]
            problems.append(f"{sid} ({st.type}) belongs in {homes[0]}")
    shown = {x for s in o.sections for x in s.exhibits}
    figures = sorted(k for k in frame.labels if k.startswith("fig:"))
    if [f for f in figures if f not in shown]:
        problems.append(f"place every figure in a section: {figures}")
    results = o.section("results")
    if "tab:main" in frame.labels and (results is None or "tab:main" not in results.exhibits):
        problems.append("place tab:main in results")
    bad_story = [x for x in o.storyline if x not in frame.statements]
    if bad_story:
        problems.append(f"storyline names unknown statements {bad_story}")
    return problems


def contract_problems(
    c: SectionContracts,
    sec: OutlineSection,
    frame: Frame,
    obligations: list[str],
    recalls: Iterable[str] = (),
    slots: dict[str, str] | None = None,
) -> list[str]:
    """``obligations``: the obligations this section must meet. ``recalls``: claims carried in
    other sections that a summary may restate. ``slots``: the skeleton slot each paragraph
    fills."""
    problems: list[str] = []
    seen: set[str] = set()
    carried: set[str] = set()
    met_here: set[str] = set()
    spec = frame.profile.section(sec.section_id)
    allowed = printable(sec.section_id, sec.statements, obligations, frame)
    for p in c.paragraphs:
        where = f"paragraph {p.paragraph_id}"
        if not re.fullmatch(rf"{sec.section_id}-\d+", p.paragraph_id):
            problems.append(f"{where} must be named {sec.section_id}-<n>")
        if p.paragraph_id in seen:
            problems.append(f"{where} is planned twice")
        seen.add(p.paragraph_id)
        if spec:
            bad = [m for m in p.moves if m not in spec.moves]
            if bad:
                problems.append(f"{where}: moves {bad} are not in the section's {spec.moves}")
        outside = [x for x in p.statements if x not in sec.statements and x not in recalls]
        unknown = [x for x in outside if x not in frame.statements]
        if unknown:
            problems.append(
                f"{where}: {unknown} are not statement ids: a sentence lists only the ids of the "
                "statements given (or recalled); a sentence of your own, such as a qualification, "
                "carries no statement"
            )
        if [x for x in outside if x not in unknown]:
            problems.append(
                f"{where}: statements {[x for x in outside if x not in unknown]} are not "
                "allocated to this section"
            )
        bad_keys = [k for k in p.keys if k not in frame.ledger and k not in frame.labels]
        if bad_keys:
            problems.append(f"{where}: {bad_keys} are not ledger keys, figures or tables")
        bad_cites = [k for k in p.cites if k not in frame.keys]
        shown = [k for k in bad_cites if k in frame.labels]
        if shown:
            problems.append(
                f"{where}: {shown} are figures or tables, not sources: list them in the keys of "
                "the sentence that names them, never in its cites"
            )
        if [k for k in bad_cites if k not in shown]:
            problems.append(
                f"{where}: {[k for k in bad_cites if k not in shown]} are not verified sources"
            )
        for n, plan in enumerate(p.sentences, start=1):
            marks = " ".join(f"{{{{{k}}}}}" for k in plan.keys)
            problems += [f"{where}.s{n}: {x}" for x in pointer_problems(marks, frame.shown)]
            problems += recap_problems(f"{where}.s{n}", sec.section_id, plan.keys, allowed, frame)
            if plan.role == "evidence" and not plan.keys and not plan.cites:
                problems.append(
                    f"{where}.s{n}: an evidence sentence shows its evidence (The Craft of "
                    "Research, 9.2): a value of the record, the table or figure it is in, or a "
                    "source; one with none is a reason: give it the role topic, summary or "
                    "qualification"
                )
        carried |= set(p.statements)
        for o in p.obligations:
            ob = frame.obligations.get(o)
            if ob is None:
                problems.append(f"{where}: {o} is not an obligation id")
                continue
            met_here.add(o)
            for group in ob.requires:
                # A value code prints already (Methods, a table) is reported: the paragraph
                # meets the obligation in words.
                if {_result(k) for k in group} & frame.code_printed:
                    continue
                if not set(group) & set(p.keys):
                    problems.append(f"{where} meets {o}, so its sentences must use one of {group}")
    uncovered = [x for x in sec.statements if x not in carried]
    if uncovered:
        problems.append(f"statements allocated here but carried by no paragraph: {uncovered}")
    # A paragraph that needs a fact is still written, but a move must not lean on one: the
    # record, the ledger and the statements make every move the outline plans.
    # The paragraph that holds the authors' placeholder is written too: what prior studies report
    # is theirs to add, not a fact the move leans on.
    made = {
        m
        for p in c.paragraphs
        if not p.needs or "placeholder" in [x.role for x in p.sentences]
        for m in p.moves
    }
    unmade = [m for m in sec.moves if m not in made]
    if unmade:
        problems.append(
            f"moves {unmade} are made by no paragraph that can be written without facts the "
            "record lacks; what the study record states (data, design, models, analyses, "
            "software) and the statements given are evidence"
        )
    unmet = [o for o in obligations if o not in met_here]
    if unmet:
        problems.append(f"obligations of this section no paragraph meets: {unmet}")
    problems += contract_said_once_problems(sec.section_id, c.paragraphs, frame)
    problems += role_count_problems(
        sec.section_id, [plan.role for p in c.paragraphs for plan in p.sentences], frame
    )
    if frame.story is not None:
        problems += story_contract_problems(sec.section_id, c.paragraphs, frame.story)
    problems += shape_problems(sec.section_id, c.paragraphs, frame)
    problems += arc_problems(sec.section_id, c.paragraphs, frame, slots)
    named = {k for p in c.paragraphs for k in p.keys}
    for ex in sec.exhibits:
        if ex not in named:
            problems.append(
                f"no paragraph names {ex}: put {ex} in the keys of the sentence that points to it"
            )
    return problems


def shape_problems(section_id: str, paragraphs: list[ParagraphContract], frame: Frame) -> list[str]:
    """Where a paragraph puts its claim. A paragraph of the Results opens with the finding it
    reports, before the numbers (evidence never speaks for itself: The Craft of Research 14.3);
    a paragraph of the Limitations ends on the claim the limit bears on (10.3.2), and takes one
    threat: its qualifications bring in no limitation its topic sentence does not state."""
    out = []
    for p in paragraphs:
        where = f"paragraph {p.paragraph_id}"
        findings = [
            x
            for x in p.statements
            if x in frame.statements and frame.statements[x].type == "finding"
        ]
        opens = set(p.sentences[0].statements)
        if section_id == "results" and findings and not set(findings) & opens:
            out.append(
                f"{where}: open with the finding it reports ({findings[0]}), then the numbers"
            )
        if section_id == "limitations":
            last = p.sentences[-1]
            claims = [
                x
                for x in last.statements
                if x in frame.statements
                and frame.statements[x].type in ("finding", "conclusion", "implication")
            ]
            if last.role != "qualification" and not claims:
                out.append(
                    f"{where}: end with the sentence that says which claim the limit bears on "
                    "and how (role qualification)"
                )
            # A qualification says what of the claim stands under the threat the paragraph
            # opens with; another limitation is a threat of its own.
            threat = set(p.sentences[0].statements)
            for n, x in enumerate(p.sentences[1:], start=2):
                other = [
                    s
                    for s in x.statements
                    if s not in threat
                    and s in frame.statements
                    and frame.statements[s].type == "limitation"
                ]
                if x.role == "qualification" and other:
                    out.append(
                        f"{where}.s{n}: a qualification says what of the claim still stands "
                        f"under the threat the paragraph opens with, but it carries "
                        f"{', '.join(other)}, a limitation of its own: carry it in the topic "
                        "sentence when it is the same threat, or give it a paragraph of its own"
                    )
    return out


def point_last_allowed(section_id: str, index: int, count: int, turning: bool = False) -> bool:
    """Where a paragraph may build to its point (Schimel, 11.2): the Introduction's opening, the
    Discussion's last paragraph and the Conclusion, where the story itself resolves, and a
    paragraph that turns from one group of hypotheses to the next (``turning``)."""
    return (
        (section_id == "introduction" and index == 0)
        or (section_id == "discussion" and index == count - 1)
        or section_id == "conclusion"
        or turning
    )


def turning(paragraph_ids: list[str], slots: dict[str, str]) -> set[str]:
    """The paragraphs that fill no slot of the skeleton and follow a hypothesis's paragraph."""
    return {
        pid
        for before, pid in zip(paragraph_ids, paragraph_ids[1:], strict=False)
        if pid not in slots and slots.get(before, "").startswith("hypothesis ")
    }


def arc_problems(
    section_id: str,
    paragraphs: list[ParagraphContract],
    frame: Frame,
    slots: dict[str, str] | None = None,
) -> list[str]:
    """Where the plan puts a paragraph's point and how the story's ends are built. A point
    stands first, or last where the story builds to it (11.1-11.2), never in the middle. The
    Introduction asks its question before it states its objective (7.2). The Discussion ends on
    what was learned, never on a limit or a question left open (ch. 18, "but, yes")."""
    out = []
    turns = turning([p.paragraph_id for p in paragraphs], slots or {})
    for i, p in enumerate(paragraphs):
        where = f"paragraph {p.paragraph_id}"
        carrying = [n for n, x in enumerate(p.sentences) if x.statements]
        if not carrying or "placeholder" in [x.role for x in p.sentences]:
            continue
        first = carrying[0] == 0
        last = carrying[-1] == len(p.sentences) - 1
        if not first and not last:
            out.append(
                f"{where}: its point sits in the middle; open with the sentence that makes it, "
                "or, where the story resolves, end with it"
            )
        elif not first and not point_last_allowed(
            section_id, i, len(paragraphs), p.paragraph_id in turns
        ):
            point = p.sentences[carrying[0]].statements[0]
            out.append(
                f"{where}: open with the sentence that makes its point (give the first sentence "
                f"{point}, its values after it); only the Introduction's opening, the "
                "Discussion's last paragraph and the Conclusion build to it"
            )
    if section_id == "introduction":
        plans = [x for p in paragraphs for x in p.sentences]
        kinds = [
            {frame.statements[s].type for s in x.statements if s in frame.statements} for x in plans
        ]
        asked = next((n for n, k in enumerate(kinds) if "question" in k), None)
        aimed = next((n for n, k in enumerate(kinds) if "objective" in k), None)
        if asked is not None and aimed is not None and aimed < asked:
            out.append(
                "the Introduction asks its question before it states its objective: what the "
                "study wants to learn, then what it set out to do"
            )
    if section_id == "discussion" and paragraphs:
        end = paragraphs[-1]
        last = end.sentences[-1]
        limits = [
            s
            for s in last.statements
            if s in frame.statements and frame.statements[s].type == "limitation"
        ]
        if limits or last.role in ("qualification", "further_research"):
            out.append(
                f"paragraph {end.paragraph_id}: the Discussion ends on what was learned, never on "
                "a limit or a question left open; say the limit earlier"
            )
    return out


def role_count_problems(section_id: str, roles: list[str | None], frame: Frame) -> list[str]:
    """The sentences of a role beyond what the profile lets the section hold."""
    spec = frame.profile.section(section_id)
    if spec is None:
        return []
    out = []
    for role, cap in spec.most.items():
        n = roles.count(role)
        if n > cap:
            out.append(
                f"the {spec.heading} holds at most {cap} sentence(s) with the role {role}, not "
                f"{n}; leave the rest to the section that reports it"
            )
    return out


def draft_problems(d: SectionDraft, contracts: list[ParagraphContract], frame: Frame) -> list[str]:
    problems: list[str] = []
    planned = [p.paragraph_id for p in contracts]
    written = [p.paragraph_id for p in d.paragraphs]
    if written != planned:
        problems.append(f"write exactly these paragraphs, in order: {planned}")
    by_id = {p.paragraph_id: p for p in contracts}
    for para in d.paragraphs:
        problems += paragraph_problems(para, by_id.get(para.paragraph_id), frame)
    sentences = [
        (f"{p.paragraph_id}.s{i}", s) for p in d.paragraphs for i, s in enumerate(p.sentences, 1)
    ]
    problems += style.repeats([(where, s.text) for where, s in sentences])
    if contracts:
        problems += role_count_problems(
            contracts[0].paragraph_id.rsplit("-", 1)[0], [s.role for _, s in sentences], frame
        )
        problems += said_once_problems(
            contracts[0].paragraph_id.rsplit("-", 1)[0], sentences, frame
        )
        if contracts[0].paragraph_id.startswith("discussion-"):
            problems += comparison_problems(
                [(where, s.role, s.text) for where, s in sentences],
                frame.synthesis,
                frame.atoms,
                frame.card_keys,
            )
    return problems


def with_placeholder(para: DraftParagraph, frame: Frame) -> DraftParagraph:
    """The paragraph with the authors' placeholder as code prints it: the sentence a writer
    gives the role ``placeholder`` holds it, whatever the writer put there."""
    text = frame.placeholder(para.paragraph_id.rsplit("-", 1)[0])
    if text is None or not any(s.role == "placeholder" for s in para.sentences):
        return para
    return para.model_copy(
        update={
            "sentences": [
                s.model_copy(
                    update={"text": text, "origin": "code", "statements": [], "check": "code"}
                )
                if s.role == "placeholder"
                else s
                for s in para.sentences
            ]
        }
    )


def paragraph_problems(
    para: DraftParagraph, contract: ParagraphContract | None, frame: Frame
) -> list[str]:
    problems: list[str] = []
    para = with_placeholder(para, frame)
    planned = contract is not None and any(p.role == "placeholder" for p in contract.sentences)
    held = sum(
        s.role == "placeholder" or PLACEHOLDER_TEXT.search(s.text) is not None
        for s in para.sentences
    )
    if planned and held != 1:
        problems.append(
            f"paragraph {para.paragraph_id}: write exactly one sentence with the role "
            "placeholder; code prints the authors' placeholder there"
        )
    problems += exploratory_label_problems(para, frame)
    for i, s in enumerate(para.sentences, start=1):
        where = f"{para.paragraph_id}.s{i}"
        problems += frame.sentence_problems(where, s)
        if not frame.trusted(s):
            problems += [f"{where}: {p}" for p in value_list_problems(s.text, frame.ledger)]
            before = {x for t in para.sentences[: i - 1] for x in t.statements}
            problems += [f"{where}: {p}" for p in inference_problems(s, before, frame)]
            problems += one_sentence_problems(where, s.text)
            home = STORY_HOME.get(s.role or "")
            if home and not para.paragraph_id.startswith(f"{home}-"):
                problems.append(
                    f"{where}: {_away(s.role or '', home)}; give it the role of what it does here"
                )
        if contract is None:
            continue
        outside = [x for x in s.statements if x not in contract.statements]
        if outside:
            problems.append(f"{where}: carries {outside}, which its contract does not")
        drift = [k for k in cite_keys(s.text) if k not in contract.cites]
        if drift:
            problems.append(f"{where}: cites {drift} outside its contract's {contract.cites}")
    if frame.story is not None:
        for i, s in enumerate(para.sentences, start=1):
            problems += story_sentence_problems(
                f"{para.paragraph_id}.s{i}", s, frame.story, frame.statements, frame.key_terms
            )
    if contract is None:
        return problems
    written = {s.role for s in para.sentences}
    for role in dict.fromkeys(p.role for p in contract.sentences if p.role in STORY_ROLES):
        if role not in written:
            problems.append(
                f"paragraph {para.paragraph_id}: its contract plans a {role} sentence; write it "
                f"with the role {role}"
            )
    # A paragraph its contract ends on a story sentence (the Introduction's point, the research
    # the Conclusion leaves open) ends on that sentence: nothing is added after it.
    last = contract.sentences[-1].role
    if last in STORY_ROLES and para.sentences and para.sentences[-1].role != last:
        problems.append(
            f"paragraph {para.paragraph_id}: its contract ends on its {last} sentence; end the "
            f"paragraph on it and put any other sentence before it"
        )
    missing = [x for x in contract.statements if not any(x in s.statements for s in para.sentences)]
    if missing:
        problems.append(f"paragraph {para.paragraph_id} must carry {missing}")
    for o in contract.obligations:
        ob = frame.obligations.get(o)
        if ob is not None and not met(ob, para.text, frame.ledger, frame.code_printed):
            problems.append(
                f"paragraph {para.paragraph_id} must meet {o}: use one key of each group "
                f"{ob.requires}"
            )
    return problems


def section_length_problems(
    section_id: str, paragraphs: list[DraftParagraph], frame: Frame
) -> list[str]:
    spec = frame.profile.section(section_id)
    if spec is None:
        return []
    n = sum(style.words(p.text) for p in paragraphs)
    low, high = spec.words
    if n < low * 0.8 or n > high * 1.2:
        return [f"the section has {n} words; write {low}-{high}"]
    return []


#: Words by which a title says a prediction model is studied.
MODEL_TITLE = re.compile(r"\b(predict|early warning|model|risk)\w*\b", re.I)


def model_title_problems(title: str, frame: Frame) -> list[str]:
    """A predictive study's title says that a prediction model is studied: the first item of the
    reporting checklist for prediction models."""
    if frame.evidence.pkg.protocol.specification.claim_kind != "predictive":
        return []
    if MODEL_TITLE.search(title):
        return []
    return ["title: say that a prediction model is studied (a prediction, a risk or a model)"]


def front_problems(front: Front, frame: Frame, *, final: bool = False) -> list[str]:
    problems = frame.text_problems("abstract", front.abstract)
    problems += frame.text_problems("title", front.title)
    problems += [f"title: {p}" for p in style.title_problems(front.title, set(frame.abbreviations))]
    problems += model_title_problems(front.title, frame)
    problems += [f"abstract: {p}" for p in style.abstract_problems(front.abstract)]
    problems += abstract_verdict_problems(front.abstract, frame)
    problems += abstract_balance_problems(front.abstract, frame)
    problems += abstract_id_problems(front.abstract, frame)
    problems += key_term_front_problems(front, frame)
    problems += said_once_problems(
        "abstract",
        [
            (f"abstract.s{n}", Sentence(text=x))
            for n, x in enumerate(style.split_sentences(front.abstract), start=1)
        ],
        frame,
    )
    if not final:
        low, high = frame.profile.abstract_words
        n = style.words(front.abstract)
        if n < low or n > high:
            problems.append(f"abstract: {n} words; write {low}-{high}")
    return problems


def key_term_front_problems(front: Front, frame: Frame) -> list[str]:
    """A reader finds a paper by its key terms: the title and the abstract's first sentence each
    carry at least one (The Craft of Research, Quick Tips "Titles" and "Abstracts")."""
    out = []
    terms = [t for t in frame.key_terms if t]
    if terms and not any(craft.has_term(front.title, t) for t in terms):
        out.append(f"title: carry at least one key term ({', '.join(terms)})")
    first = (style.split_sentences(front.abstract) or [""])[0]
    if terms and not any(craft.has_term(first, t) for t in terms):
        out.append(f"abstract: the first sentence carries at least one key term ({terms[0]})")
    return out


#: The opening sentences of an abstract in which it states what is not known: the stage's own
#: reach, since the book's abstracts open on the context and come to the problem after it.
GAP_SENTENCES = 3


def abstract_gap_problems(front: Front, frame: Frame) -> list[str]:
    """The abstract states the problem, what is not known, early: in one of its first
    ``GAP_SENTENCES`` sentences, after the context it may open on; with no gap to state, the
    question the study asks."""
    out = []
    opening = " ".join(style.split_sentences(front.abstract)[:GAP_SENTENCES])
    gap = (
        frame.statements.get(frame.story.condition)
        if frame.story and frame.story.condition
        else None
    )
    # Without a gap (no literature cards), the problem is the question the study asks.
    gap = gap or next((s for s in frame.statements.values() if s.type == "question"), None)
    if gap is not None:
        words = own_words(gap.text)
        if words and len(words & style.stems(opening)) < 0.3 * len(words):
            out.append(
                f"abstract: one of the first {GAP_SENTENCES} sentences states the problem, what "
                f"is not known: “{gap.text}”, in short"
            )
    return out


#: A sentence or paragraph locator inside a problem: it moves when a sentence is added or cut.
LOCATOR = re.compile(r"\b(?:[a-z_]+-\d+(?:\.s\d+)?|abstract\.s\d+)\b")


def new_problems(before: list[str], after: list[str]) -> list[str]:
    """The problems of ``after`` that ``before`` did not have, wherever in the paragraph they
    are."""
    left = Counter(LOCATOR.sub("#", p) for p in before)
    out = []
    for p in after:
        key = LOCATOR.sub("#", p)
        if left[key]:
            left[key] -= 1
        else:
            out.append(p)
    return out


def paper_problems(paper: Paper, frame: Frame) -> list[str]:
    """The hard checks of a whole paper: every value and citation traces, no sentence claims
    beyond its statements, every obligation is met, the required sections are there."""
    problems: list[str] = []
    problems += frame.text_problems("title", paper.title)
    problems += frame.text_problems("abstract", paper.abstract)
    for sid, s in paper.sentences():
        problems += frame.sentence_problems(sid, s)
    for o in unmet_obligations(paper, frame):
        problems.append(
            f"{o.section}: obligation {o.obligation_id} is not met ({o.what}); use one key of "
            f"each group {o.requires}"
        )
    missing = [
        s.section_id
        for s in frame.profile.sections
        if s.required and paper.section(s.section_id) is None
    ]
    if missing:
        problems.append(f"required sections missing: {missing}")
    problems += abstract_verdict_problems(paper.abstract, frame)
    problems += paper_said_once_problems(paper, frame)
    problems += scale_problems(paper.texts())
    problems += exhibit_claim_problems(paper)
    problems += balance_problems(paper, frame)
    return problems


def _exploratory_keys(frame: Frame) -> set[str]:
    """The ledger keys of the analyses added after the protocol was locked."""
    ids = {a.analysis_id for a in frame.evidence.pkg.results.added_analyses}
    return {k for k in frame.ledger if any(k == i or k.startswith((f"{i}.", f"{i}-")) for i in ids)}


def exploratory_keys(evidence: Evidence) -> set[str]:
    """The ledger keys of every exploratory analysis: those added after the lock and the
    sensitivity analyses the protocol marks exploratory."""
    pkg = evidence.pkg
    ids = {a.analysis_id for a in pkg.analyses() if a.analysis_class == "exploratory"}
    ids |= {a.analysis_id for a in pkg.results.added_analyses}
    starts = tuple(f"{i}{sep}" for i in ids for sep in ".-")
    return {k for k in evidence.ledger if k in ids or k.startswith(starts)}


def exploratory_label_problems(
    para: DraftParagraph, frame: Frame, keys: set[str] | None = None
) -> list[str]:
    """An exploratory result is marked as exploratory where the paragraph first prints it.
    ``keys``: ``exploratory_keys`` of the frame's evidence, given by a caller that checks many
    paragraphs."""
    keys = exploratory_keys(frame.evidence) if keys is None else keys
    marked = False
    for n, s in enumerate(para.sentences, start=1):
        marked = marked or bool(re.search(r"\bexploratory\b", s.text, re.I))
        if frame.trusted(s) or marked:
            continue
        printed = sorted({k for k, _ in token_keys(s.text)} & keys)
        if printed:
            return [
                f"{para.paragraph_id}.s{n}: {{{{{printed[0]}}}}} comes from an exploratory "
                "analysis: say “exploratory” where the paragraph first prints it"
            ]
    return []


def abstract_balance_problems(abstract: str, frame: Frame) -> list[str]:
    """An exploratory result in the abstract comes after every planned result, labelled."""
    out = []
    added = _exploratory_keys(frame)
    required = required_verdicts(frame.evidence.judgements)
    sentences = style.split_sentences(abstract)
    planned = [
        n
        for n, x in enumerate(sentences)
        if any(k.removesuffix(".verdict") in required for k, _ in token_keys(x))
    ]
    for n, x in enumerate(sentences):
        if not {k for k, _ in token_keys(x)} & added:
            continue
        if planned and n < max(planned):
            out.append("abstract: an exploratory result comes after every planned result")
        if "exploratory" not in x.lower():
            out.append(f"abstract.s{n + 1}: label the exploratory result as exploratory")
    return out


def balance_problems(paper: Paper, frame: Frame) -> list[str]:
    """Results presented in balance, so that no sentence-by-sentence check can be passed by a
    paper that still spins: an exploratory analysis comes after every confirmatory result in the
    abstract, labelled, and never opens the Results or the Discussion; the Discussion interprets
    every planned hypothesis that was not supported; every limitation and every finding that did
    not hold is in the Discussion or the Limitations (Boutron et al., JAMA 2010)."""
    out = abstract_balance_problems(paper.abstract, frame)
    added = _exploratory_keys(frame)
    required = required_verdicts(frame.evidence.judgements)
    for section_id in ("results", "discussion"):
        section = paper.section(section_id)
        first = section.paragraphs[0].sentences[:1] if section and section.paragraphs else []
        if first and {k for k, _ in token_keys(first[0].text)} & added:
            out.append(f"{section_id}: an exploratory result never opens the section")
    carried = {
        section_id: {
            x
            for p in (
                paper.section(section_id) or WrittenSection(section_id=section_id, heading="")
            ).paragraphs
            for s in p.sentences
            for x in s.statements
        }
        for section_id in ("discussion", "limitations")
    }
    findings = {
        s.hypothesis_id: s.statement_id
        for s in frame.statements.values()
        if s.type == "finding" and s.hypothesis_id
    }
    verdicts = {j.hypothesis_id: j.verdict for j in frame.evidence.judgements}
    for h in required:
        f = findings.get(h)
        if f and verdicts.get(h) != "supported" and f not in carried["discussion"]:
            out.append(
                f"discussion: interpret {h}, which was {verdicts.get(h)}, in a sentence carrying "
                f"{f}; a verdict alone is not a discussion of it"
            )
    both = carried["discussion"] | carried["limitations"]
    against = [
        s.statement_id
        for s in frame.statements.values()
        if s.status != "blocked"
        and (
            s.type == "limitation"
            or (s.type == "finding" and s.status not in ("supported", "exploratory"))
        )
        and s.statement_id not in both
    ]
    if against:
        out.append(
            f"discussion: {', '.join(against)} weigh against or bound the main point and appear "
            "in neither the Discussion nor the Limitations"
        )
    return out


#: Sections that name results without printing them: the point is promised, not proved, there.
NAMED_ONLY = ("introduction",)


def _result(key: str) -> str:
    return re.sub(r"\.(ci|lo|hi)$", "", key)


#: Sections that discuss the results rather than report them (Gastel and Day, ch. 13: "you
#: discuss—you do not recapitulate—the results"). The Discussion restates the main finding.
DISCUSSING = ("discussion", "limitations")


def printable(
    section_id: str, statements: Iterable[str], obligations: Iterable[str], frame: Frame
) -> set[str] | None:
    """The values a section that discusses the results may print: the main point's (in the
    Discussion), and those of its statements and obligations that code does not print itself.
    None: the section may print any value."""
    if section_id not in DISCUSSING:
        return None
    out: set[str] = set()
    message = frame.story.message if frame.story else None
    if section_id == "discussion" and message in frame.statements:
        st = frame.statements[message]
        out |= {_result(k) for k in st.keys} | {_result(k) for k, _ in token_keys(st.text)}
    ids = set(obligations)
    own: set[str] = set()
    for sid in statements:
        st = frame.statements.get(sid)
        if st is not None:
            own |= {_result(k) for k in st.keys}
            ids |= set(st.obligations)
    for o in ids:
        ob = frame.obligations.get(o)
        own |= {_result(k) for group in (ob.requires if ob else []) for k in group}
    return out | (own - frame.code_printed)


def recap_problems(
    where: str, section_id: str, keys: Iterable[str], allowed: set[str] | None, frame: Frame
) -> list[str]:
    """A section that discusses the results prints no value another section reports."""
    if allowed is None:
        return []
    out = []
    for key in dict.fromkeys(keys):
        entry = frame.ledger.get(key)
        if entry is None or entry.kind not in VALUE_KINDS or _result(key) in allowed:
            continue
        # The exhibit that shows the value is the evidence a sentence here may plan instead.
        homes = [t for t, shown in frame.shown.items() if _result(key) in map(_result, shown)]
        out.append(
            f"{where}: {{{{{key}}}}} is reported in another section; the {section_id} discusses "
            "what it means without printing it again: name the result (“the course-level "
            "check”)"
            + (
                f", and a sentence that shows it as evidence plans the "
                f"{'table' if homes[0].startswith('tab:') else 'figure'} that holds it "
                f"({{{{{homes[0]}}}}} in its keys) instead of the value"
                if homes
                else ", and give the sentence the role topic, summary or qualification"
            )
        )
    return out


def said_once_problems(
    section_id: str, sentences: list[tuple[str, Sentence]], frame: Frame
) -> list[str]:
    """Each result is said in full once, then named: a section prints it at most once (the
    Results where it is reported, a summing-up section where it is recalled), and the
    Introduction names it without its value. An estimate and its interval are one result."""
    first: dict[str, str] = {}
    out = []
    allowed = printable(section_id, [x for _, s in sentences for x in s.statements], (), frame)
    for where, s in sentences:
        if frame.trusted(s):
            continue
        out += recap_problems(where, section_id, [k for k, _ in token_keys(s.text)], allowed, frame)
        for key, _ in token_keys(s.text):
            entry = frame.ledger.get(key)
            if entry is None or entry.kind not in VALUE_KINDS:
                continue
            base = re.sub(r"\.(ci|lo|hi)$", "", key)
            if section_id in NAMED_ONLY:
                out.append(
                    f"{where}: {{{{{key}}}}} is a result; the {section_id} names what was found "
                    "and leaves its value to the Results"
                )
            elif first.setdefault(base, where) != where:
                out.append(
                    f"{where}: {{{{{base}}}}} was printed already at {first[base]}; print a result "
                    "once in a section, then name it"
                )
        # A verdict too is stated once a section, by its mark or by naming the hypothesis
        # beside a mark that prints the same verdict.
        for key in sorted(stated_verdicts(s.text, frame.ledger)):
            if first.setdefault(key, where) != where:
                out.append(
                    f"{where}: the verdict of {key.removesuffix('.verdict')} was stated already at "
                    f"{first[key]}; state a verdict once in a section"
                )
    return list(dict.fromkeys(out))


def contract_said_once_problems(
    section_id: str, paragraphs: list[ParagraphContract], frame: Frame
) -> list[str]:
    """The plan of a section prints each result once: in one paragraph, and not at all in a
    section that only names results."""
    owner: dict[str, str] = {}
    out = []
    for p in paragraphs:
        for key in dict.fromkeys(k for plan in p.sentences for k in plan.keys):
            entry = frame.ledger.get(key)
            if entry is None or entry.kind not in VALUE_KINDS:
                continue
            base = re.sub(r"\.(ci|lo|hi)$", "", key)
            if section_id in NAMED_ONLY:
                out.append(
                    f"paragraph {p.paragraph_id}: {key} is a result; the {section_id} names what "
                    "was found and leaves its value to the Results"
                )
            elif owner.setdefault(base, p.paragraph_id) != p.paragraph_id:
                out.append(
                    f"paragraph {p.paragraph_id}: {base} is printed already by paragraph "
                    f"{owner[base]}; plan each result in one paragraph of a section, then name it"
                )
    # A verdict is planned in one sentence of a section.
    planned: dict[str, str] = {}
    for p in paragraphs:
        for n, plan in enumerate(p.sentences, start=1):
            for key in dict.fromkeys(k for k in plan.keys if k.endswith(".verdict")):
                where = f"{p.paragraph_id}.s{n}"
                if planned.setdefault(key, where) != where:
                    out.append(
                        f"paragraph {p.paragraph_id}: {key} is planned already at {planned[key]}; "
                        "plan each verdict in one sentence of a section"
                    )
    return list(dict.fromkeys(out))


def story_contract_problems(
    section_id: str, paragraphs: list[ParagraphContract], story: StoryNeeds
) -> list[str]:
    """The Introduction poses the problem and ends on the main point (context, condition,
    consequence, response); the Conclusion states the point, then its new significance, then the
    research it leaves open, last (16.3, 16.4, 16.8)."""
    plans = [(p.paragraph_id, plan) for p in paragraphs for plan in p.sentences]
    out = []

    def first(role: str) -> int | None:
        return next((n for n, (_, plan) in enumerate(plans) if plan.role == role), None)

    out += [
        f"paragraph {pid}: {_away(plan.role, STORY_HOME[plan.role])}; plan this sentence with "
        "the role of what it does here"
        for pid, plan in plans
        if plan.role in STORY_HOME and STORY_HOME[plan.role] != section_id
    ]
    if section_id in ("introduction", "conclusion") and story.message:
        # The role point is the paper's main point, said once at each end (16.4, 16.8): the
        # Introduction's response asks the question and states the objective in its topic
        # sentence and the hypotheses in its method sentence, the approach in brief.
        out += [
            f"paragraph {pid}: the role point carries the main point {story.message} alone; "
            f"{', '.join(x for x in plan.statements if x != story.message)} is said with "
            "another role (the question and the objective in the topic sentence, the hypotheses "
            "in the method sentence)"
            for pid, plan in plans
            if plan.role == "point" and set(plan.statements) - {story.message}
        ]
    if section_id == "introduction":
        if story.consequence and first("consequence") is None:
            out.append(
                "plan a sentence with the role consequence: what the reader cannot do while the "
                "question stays open, in the words of the consequence span"
            )
        # Context, then the problem (its condition, then its consequence), then the response
        # (16.4).
        gap = next(
            (n for n, (_, plan) in enumerate(plans) if story.condition in plan.statements), None
        )
        consequence = first("consequence")
        if story.condition and gap is None:
            out.append(f"plan a sentence carrying the gap {story.condition}: what is not known")
        elif gap is not None and consequence is not None and consequence < gap:
            out.append("state what is not known before what it costs the reader (the consequence)")
        last = plans[-1][1] if plans else None
        if story.response == "launch":
            # A point-last paper promises its point and states it in the Conclusion (16.4.2).
            if last is None or last.role != "launch":
                out.append(
                    "the last sentence of the Introduction is a launching point: role launch, "
                    "naming the key terms and the plan of the argument, not the main point"
                )
            if story.message and any(story.message in plan.statements for _, plan in plans):
                out.append(
                    f"the Introduction promises the main point and leaves {story.message} to the "
                    "Conclusion"
                )
        elif story.message and (
            last is None or last.role != "point" or story.message not in last.statements
        ):
            out.append(
                f"the last sentence of the Introduction is the main point: role point, carrying "
                f"{story.message}, worded without values"
            )
    if section_id == "conclusion":
        # The point, its new significance, then the research it leaves open (The Craft of
        # Research, 16.8.1-16.8.3). That research is a specific question the results raise,
        # carried by its statement, never a bare call for more work (Schimel, 9.1.1, 9.2.3).
        wanted = [("point", story.message)]
        if story.significance:
            wanted.append(("significance", story.significance))
        if story.further:
            wanted.append(("further_research", None))
        at = []
        for role, statement in wanted:
            n = first(role)
            if n is None:
                carry = (
                    f", carrying {statement}" if statement else f", carrying one of {story.further}"
                )
                out.append(f"plan a sentence with the role {role}{carry}")
                continue
            plan = plans[n][1]
            need = [statement] if statement else story.further
            if not set(need) & set(plan.statements):
                out.append(f"the {role} sentence carries {need[0] if statement else need}")
            at.append(n)
        if at != sorted(at):
            out.append(
                "the Conclusion states the point, then its new significance, then the research "
                "it leaves open"
            )
        last = plans[-1][1] if plans else None
        closing = "further_research" if story.further else "significance"
        if last is not None and (
            last.role == "qualification"
            or (closing == "further_research" and last.role != closing)
            or (closing == "significance" and story.significance and last.role != closing)
        ):
            out.append(
                "the Conclusion's last sentence is "
                + (
                    "the specific research it leaves open (role further_research)"
                    if closing == "further_research"
                    else "its new significance (role significance)"
                )
                + ", never a limit"
            )
    return out


#: The one section a story sentence belongs to: the Introduction states the problem's
#: consequence (16.3); the Conclusion adds the new significance and calls for more research
#: (16.8.2, 16.8.3).
STORY_HOME = {
    "consequence": "introduction",
    "significance": "conclusion",
    "further_research": "conclusion",
}


def _away(role: str, home: str) -> str:
    what = {
        "consequence": "states the problem's consequence",
        "significance": "adds the point's new significance",
        "further_research": "calls for the research left open",
    }[role]
    return f"only the {home.capitalize()} {what}"


#: Words that say something is not known: a gap.
GAP_WORDS = re.compile(
    r"\b(is not known|are not known|has not been (tested|examined|studied|compared)|"
    r"have not been (tested|examined|studied|compared)|remains? (unknown|untested|unclear)|"
    r"little is known|no (prior )?stud(y|ies) (has|have))\b",
    re.I,
)


def story_sentence_problems(
    where: str,
    s: Sentence,
    story: StoryNeeds,
    statements: dict[str, Statement] | None = None,
    key_terms: list[str] = (),
) -> list[str]:
    """A consequence names who cannot do what in the words of its premise, and no one the
    premise does not name. The Introduction's main point holds two of the paper's key terms; the
    Conclusion's is more specific, with a result's mark (16.6, 16.8.1). The Introduction states
    one problem: a sentence that says something else is not known is a second gap (16.3). A
    point, a significance or a further_research sentence says the story statement it carries, in
    most of that statement's own words: a sentence that keeps the role and the id but says
    something else (a limitation where the main point was, "H3 was deferred" for three open
    questions) is not that sentence."""
    out = []
    if s.role == "consequence" and story.consequence:
        words = own_words(story.consequence)
        if words and len(words & style.stems(s.text)) < CONSEQUENCE_OVERLAP * len(words):
            out.append(
                f"{where}: a consequence keeps the words of its span (“{story.consequence}”): "
                "who cannot do what"
            )
        if not COST.search(s.text):
            out.append(
                f"{where}: a consequence states a cost: what <who> cannot do while the question "
                "is open (“Without …, <who> cannot …”)"
            )
        if SELF.search(s.text):
            out.append(
                f"{where}: a consequence states what the reader cannot do while the question is "
                "open (“Without …, <who> cannot …”), never what this study does or does not do"
            )
        remote = [m for m in REMOTE.findall(s.text) if m.lower() not in story.consequence.lower()]
        if remote:
            out.append(
                f"{where}: “{remote[0]}” is not in the consequence span; name only who it names"
            )
    terms = [t for t in key_terms if t]
    if s.role == "point" and where.startswith("introduction") and terms:
        held = [t for t in terms if craft.has_term(s.text, t)]
        if len(held) < min(2, len(terms)):
            out.append(
                f"{where}: the main point names at least two of the key terms ({', '.join(terms)})"
            )
    if s.role == "launch" and terms:
        held = [t for t in terms if craft.has_term(s.text, t)]
        if len(held) < min(2, len(terms)):
            out.append(
                f"{where}: a launching point names at least two of the key terms "
                f"({', '.join(terms)})"
            )
    if s.role == "launch" and not PLAN_OF_ARGUMENT.search(s.text):
        out.append(
            f"{where}: a launching point gives the plan of the argument (what is compared or "
            "tested, and to decide what), not only a topic: “This study investigates X” is the "
            "weakest promise"
        )
    if s.role == "point" and where.startswith("conclusion") and not TOKEN.search(s.text):
        out.append(
            f"{where}: the Conclusion's main point is more specific than the Introduction's: give "
            "the main result with its mark"
        )
    if (
        where.startswith("introduction")
        and story.condition
        and GAP_WORDS.search(s.text)
        and story.condition not in s.statements
    ):
        out.append(
            f"{where}: the Introduction states one problem, {story.condition}; carry it here or "
            "say no other thing is not known"
        )
    if s.role == "point" and ANNOUNCED.search(s.text):
        out.append(
            f"{where}: state the point itself (“first-semester results improved …”), never that "
            "it is the point"
        )
    told = {
        "point": [story.message] if story.message else [],
        "significance": [story.significance] if story.significance else [],
        "further_research": story.further,
    }.get(s.role or "", [])
    if told and not set(told) & set(s.statements):
        what = told[0] if len(told) == 1 else f"one of {told}"
        out.append(f"{where}: a {s.role} sentence carries {what}, the story's {s.role}")
    for sid in [x for x in s.statements if x in told]:
        st = (statements or {}).get(sid)
        words = own_words(st.text) if st is not None else set()
        if words and len(words & style.stems(s.text)) < CONSEQUENCE_OVERLAP * len(words):
            out.append(
                f"{where}: a {s.role} sentence carrying {sid} says what {sid} says, in most of its "
                f"words (“{st.text.strip()}”); say it, or carry {sid} in no sentence of this role"
            )
    return out


def own_words(text: str) -> set[str]:
    """The stems a sentence must keep of a text: its words, without marks or function words."""
    return style.stems(TOKEN.sub(" ", text)) - style.stems(" ".join(style.FUNCTION_WORDS))


#: A qualifier written as an instruction to the writer instead of words the claim carries.
INSTRUCTION = re.compile(
    r"^\s*(?:limit|report|describe|specify|state|interpret|treat|define|avoid|use|keep|frame|"
    r"present|note|mention|say|call|word|write|distinguish|clarify|include|emphasi[sz]e|make|"
    r"restrict|qualify|refer)\b|\b(?:do not|don't|should|must)\b",
    re.I,
)
#: A clause about the claim itself ("This is only a comparison …", "the evidence is
#: inconclusive …") instead of a limit on it.
ABOUT_ITSELF = re.compile(
    r"\b(?:this|it|the (?:claim|comparison|evidence|result|finding|conclusion|estimate|gain|"
    r"proposal)) (?:is|was|remains|does)\b",
    re.I,
)
#: Words that open a condition, inside which "the result is …" is a limit, not a description.
CONDITION = {"assuming", "unless", "if", "provided", "when", "whether", "that", "until"}
#: What the claim does not show or mean: an acknowledgment of a reader's objection.
DISCLAIMER = re.compile(
    r"(?:^|[,;]\s*)not\b|\bnot an? (?:endorsement|recommendation|validation|proof)\b|"
    r"\b(?:does|do|is|was) not (?:establish|show|imply|mean|validated|an?)\b",
    re.I,
)


def _about_itself(text: str) -> bool:
    before = (text[: m.start()].split()[-1:] or [""] for m in ABOUT_ITSELF.finditer(text))
    return any(word[0].lower() not in CONDITION for word in before)


def qualifier_problems(where: str, text: str, carried: bool = False) -> list[str]:
    """A qualifier limits the scope or the certainty of a claim, in words the claim's sentence can
    carry: a limiting condition ("within the evaluated splits", "assuming …", "unless …") or a
    hedge (The Craft of Research 8.3). It is never an instruction to the writer, never a clause
    about the claim itself, and holds one condition. It carries no strong claim verb: the claim's
    own verb sets how strongly it is said. The qualifier a claim's own sentence carries
    is also never what the claim does not show: that answers a reader's objection, an
    acknowledgment the book keeps apart from the limitation on the claim (8.3.1)."""
    text = text.strip()
    if not text:
        return []
    out = one_sentence_problems(where, text)
    if INSTRUCTION.search(text):
        out.append(
            f"{where}: a qualifier is words the claim carries, never an instruction to the writer "
            "(“within the evaluated splits”, “assuming …”, “unless …”)"
        )
    if _about_itself(text):
        out.append(
            f"{where}: a qualifier limits the claim (“within the evaluated splits”), it does not "
            "describe the claim or its evidence (“This is only …”, “the evidence is …”)"
        )
    if ";" in text:
        out.append(f"{where}: a qualifier is one condition, without a semicolon")
    verb = style.strong_claim_verb(text)
    if verb:
        out.append(
            f"{where}: “{verb}” is a claim verb, and a qualifier carries none (show, establish, "
            "demonstrate, indicate; “within the cited sources”, not “as far as the sources "
            "establish”): the claim's own verb sets its strength, so drop the words"
        )
    if carried and DISCLAIMER.search(text):
        out.append(
            f"{where}: the claim's own qualifier is the condition it holds under, not what it does "
            "not show (“not an endorsement …”, “does not establish …”): that is an "
            "acknowledgment, kept among the concessions"
        )
    return out


#: Words that name a rerun of a comparison, as planned after a deviation.
RERUN = re.compile(r"\b(?:re-?run|as planned)\b", re.I)


def rerun_scope_problems(where: str, qualifier: str, claim: str, frame: Frame) -> list[str]:
    """A qualifier that names the rerun as planned stretches the claim to a run whose values sit
    under their own keys. A claim that carries the values as run ({{A1}}) without the rerun's
    ({{D1.A1}}) holds only for the run that gave them."""
    if not RERUN.search(qualifier):
        return []
    marks = {k for k, _ in token_keys(f"{claim} {qualifier}")}
    devs = [d.deviation_id for d in frame.evidence.pkg.protocol.deviations]
    missing = [
        f"{d}.{k}"
        for k in sorted(marks)
        for d in devs
        if f"{d}.{k}" in frame.ledger and f"{d}.{k}" not in marks
    ]
    if not missing:
        return []
    return [
        f"{where}: the qualifier names the rerun as planned, but the claim's values are those of "
        f"the run as recorded; the rerun has its own ({missing}): limit the claim to the run that "
        "gave its values, or carry the rerun's marks too"
    ]


def one_sentence_problems(where: str, text: str) -> list[str]:
    """One item holds one sentence: the verifier checks, drops and rewrites sentence by
    sentence, so a second sentence in the same item goes unchecked."""
    parts = style.split_sentences(text)
    if len(parts) < 2:
        return []
    return [
        f"{where}: holds {len(parts)} sentences; give each sentence its own item, with its "
        "own role and statements"
    ]


#: The cost a consequence states: what someone cannot do until the answer is known.
COST = re.compile(r"\b(?:cannot|can not|could not|unable|without|until)\b", re.I)
#: The study speaking of itself, which a consequence never does.
SELF = re.compile(r"\b(?:this|the|our|present) (?:study|paper|analysis|work)\b|\bwe\b", re.I)
#: What a launching point promises beyond a topic: what the paper compares or tests, and to
#: decide what (The Craft of Research, 16.4.2).
PLAN_OF_ARGUMENT = re.compile(
    r"\b(?:compar\w*|test\w*|evaluat\w*|whether|to determine|to find out|which of)\b", re.I
)
#: A verdict given as a label ("H3, H5 and H6: {{H3.verdict}}") instead of in a sentence.
VERDICT_LABEL = re.compile(
    r":\s*\{\{[A-Za-z0-9-]+\.verdict\}\}\s*[.;]?\s*$|\(\{\{[A-Za-z0-9-]+\.verdict\}\}\)"
)
#: A point that announces itself instead of saying what was found.
ANNOUNCED = re.compile(
    r"\b(?:our|this paper's|the study's) (?:main |central |key )?point\b"
    r"|\bthe (?:main|central|key) point\b",
    re.I,
)
#: Share of a span's or a statement's own words the sentence that says it keeps.
CONSEQUENCE_OVERLAP = 0.5
#: Who a consequence may not be about unless its premise names them.
REMOTE = re.compile(r"\b(society|stakeholders?|policy ?makers?|the public|humanity)\b", re.I)


def paper_said_once_problems(paper: Paper, frame: Frame) -> list[str]:
    return [
        p
        for sec in paper.sections
        for p in said_once_problems(
            sec.section_id,
            [
                (f"{q.paragraph_id}.s{i}", x)
                for q in sec.paragraphs
                for i, x in enumerate(q.sentences, start=1)
            ],
            frame,
        )
    ]


def exhibit_claim_problems(paper: Paper) -> list[str]:
    """Evidence never speaks for itself: the first sentence that names a figure or table says
    what the reader should see in it. It carries a statement, or a sentence before it in the same
    paragraph does."""
    seen: set[str] = set()
    out = []
    for sec in paper.sections:
        for p in sec.paragraphs:
            claimed = False
            for i, s in enumerate(p.sentences, start=1):
                claimed = claimed or bool(s.statements)
                for key, _ in token_keys(s.text):
                    if not key.startswith(("fig:", "tab:")) or key in seen:
                        continue
                    seen.add(key)
                    if not claimed:
                        out.append(
                            f"{p.paragraph_id}.s{i}: {{{{{key}}}}} is first named without a "
                            "claim; say what the reader should see in it, in a sentence that "
                            "carries a statement, at or before the pointer"
                        )
    return out


def unify_scales(paper: Paper, frame: Frame) -> Paper:
    """One scale per value: a value printed as a percentage in one place and as a fraction in
    another reads as two values. Code picks the scale, as it prints the value: the scale of the
    tables, else the one a code-written sentence uses, else the first in reading order. Model text
    takes that scale; code-written sentences are never touched."""
    in_tables = {k for t, keys in frame.shown.items() if t.startswith("tab:") for k in keys}
    uses: dict[str, list[tuple[bool, bool]]] = {}  # key -> (as a percentage, written by code)
    texts = [(paper.title, False), (paper.abstract, False)]
    texts += [(s.text, frame.trusted(s)) for _, s in paper.sentences()]
    for text, by_code in texts:
        for key, form in token_keys(text):
            if not key.startswith(("fig:", "tab:")):
                uses.setdefault(key, []).append((form == "pct", by_code))
    target: dict[str, bool] = {}
    for key, seen in uses.items():
        if len({pct for pct, _ in seen}) < 2:
            continue
        entry = frame.ledger.get(key)
        if key in in_tables or entry is None or entry.kind != "share":
            target[key] = False
        else:
            target[key] = next((pct for pct, by_code in seen if by_code), seen[0][0])
    if not target:
        return paper

    def rescale(text: str) -> str:
        def one(m: re.Match) -> str:
            key, form = m[1], m[2]
            if key not in target or (form == "pct") == target[key]:
                return m[0]
            return f"{{{{{key}|pct}}}}" if target[key] else f"{{{{{key}}}}}"

        return TOKEN.sub(one, text)

    def para(p: DraftParagraph) -> DraftParagraph:
        sentences = [
            s if frame.trusted(s) else s.model_copy(update={"text": rescale(s.text)})
            for s in p.sentences
        ]
        return p.model_copy(update={"sentences": sentences})

    return paper.model_copy(
        update={
            "title": rescale(paper.title),
            "abstract": rescale(paper.abstract),
            "sections": [
                s.model_copy(update={"paragraphs": [para(p) for p in s.paragraphs]})
                for s in paper.sections
            ],
        }
    )


def problem_locator(problem: str) -> str:
    """The paragraph, sentence, title or abstract a problem names; "paper" when none."""
    head = re.match(r"^(?:paragraph )?([a-z_]+-\d+(?:\.s\d+)?|title|abstract)\b", problem)
    return head[1] if head else "paper"


#: Where a sentence says by which unit an interval was resampled: "course-resampled", "a
#: student-level bootstrap", "resampled over courses".
UNIT_SAID = re.compile(
    r"\b([a-z]+)[- ](?:level|resampled)\b|\bresampl\w* (?:by|over) (?:test )?([a-z]+)|"
    r"\bbootstrap\w* (?:by|over) (?:test )?([a-z]+)",
    re.I,
)
#: The unit a comparison's method resamples: "bootstrap over test students".
UNIT_OF = re.compile(r"\b(?:over|by) (?:test )?([a-z]+)", re.I)


def _unit(word: str) -> str:
    w = word.lower()
    return w[:-1] if w.endswith("s") and not w.endswith("ss") and len(w) > 3 else w


def resample_unit_problems(text: str, frame: Frame) -> list[str]:
    """An interval is said to be resampled by the unit its comparison resampled: the main
    interval of a result that resampled students is not "course-resampled" when another
    comparison holds the course-level one. Each value is read with the unit its own clause says:
    "the student-level estimate was {{A1}}; the course-level one was {{A1-course}}" says both
    rightly."""
    out: list[str] = []
    for clause in re.split(r"(?<=[.!?])\s+|;", text):
        out += _resample_unit_problems(clause, frame)
    return list(dict.fromkeys(out))


def _resample_unit_problems(text: str, frame: Frame) -> list[str]:
    pkg = frame.evidence.pkg
    units = {_unit(u.name) for u in pkg.protocol.specification.units}
    said = {_unit(next(g for g in m.groups() if g)) for m in UNIT_SAID.finditer(text)} & units
    if not said:
        return []
    comps = {c.comparison_id: c for c in pkg.results.comparisons}

    def unit_of(c) -> str | None:
        m = UNIT_OF.search(c.method or "")
        return _unit(m[1]) if m else None

    out = []
    for key in dict.fromkeys(k.split(".")[0] for k, _ in token_keys(text)):
        c = comps.get(key)
        has = unit_of(c) if c else None
        if has is None:
            continue
        for unit in sorted(said - {has}):
            other = next(
                (
                    x.comparison_id
                    for x in comps.values()
                    if x.analysis_id == c.analysis_id and unit_of(x) == unit
                ),
                None,
            )
            out.append(
                f"{{{{{key}}}}} comes from an interval resampled by {has}, not by {unit}"
                + (f"; the {unit}-level interval is {{{{{other}.ci}}}}" if other else "")
            )
    return list(dict.fromkeys(out))
