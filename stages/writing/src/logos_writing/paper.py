"""The paper as data, and the checks every version passes.

The outline places the frozen statements in sections; a paragraph contract says what each
paragraph does, sentence by sentence; a draft paragraph is sentences, each naming the statements
it carries. Paragraph text is Markdown with the marks of :mod:`logos_writing.tokens`. The checks
here are the hard rules of the stage; each is stated in the prompt of the step it checks.
"""

from __future__ import annotations

import functools
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from typing import Any, Literal

from pydantic import BaseModel, Field
from pydantic.json_schema import SkipJsonSchema

from logos_writing import craft, style
from logos_writing.argument import WARRANTED, Statement, ToulminCard, rested_on
from logos_writing.evidence import (
    RECORD_WORDED,
    Entry,
    Evidence,
    Obligation,
    flag_readings,
    level_words,
    required_groups,
    required_verdicts,
)
from logos_writing.journal import (
    REASONS_BACKGROUND,
    JournalProfile,
    home,
    homes_of,
    settled_deviations,
    use_bounds,
)
from logos_writing.patterns import SingleSentence
from logos_writing.sources import Source, short_authors
from logos_writing.studies import HYPOTHESIS, letters_of, study_of
from logos_writing.synthesis import SynthesisPlan, comparison_problems, stance_problems
from logos_writing.tokens import (
    NUMBER_WORDS,
    NUMERAL,
    TOKEN,
    UNRESOLVED_OPEN,
    VALUE_KINDS,
    WORD_NUMBER,
    TypedNumbers,
    carried_pointer_problems,
    cite_keys,
    denominator_problems,
    fraction_of_problems,
    noun_after_count_problems,
    noun_repeat_problems,
    numerals_of,
    pointer_problems,
    recount_problems,
    scale_problems,
    share_after_count_problems,
    share_form_problems,
    stated_counts,
    strip_marks,
    table_count_problems,
    taken_over_problems,
    token_keys,
    token_problems,
    twin_word_problems,
    typed_number_problems,
    value_list_problems,
    verdict_marks,
    verdict_word,
)

TABLES = {
    "tab:main": "The planned comparisons, their robustness checks and the sensitivity analysis",
    "tab:models": "Each model's mean over the runs, by metric",
    "tab:flow": "The rows that remain after each filtering step of the analysis",
}
#: The same tables in a paper on several studies, and the one that sets the studies side by side.
STUDIES_TABLES = {
    "tab:studies": "The studies side by side: their data, how each was split and when each plan "
    "was locked; the Data and the Methods, which code writes, point at it",
    "tab:main": "The comparisons that decide each shared hypothesis, study by study, each with "
    "the margin it was read against and its verdict",
    "tab:models": "Each model's scores on the rows its study kept aside, with its skill score",
}


def table_title(key: str, pkg) -> str:
    return (STUDIES_TABLES if pkg.studies else TABLES).get(key) or TABLES.get(key, key)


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
    spans: list[str] = Field(
        default_factory=list,
        description="Ids of the source sentences a sentence that cites rests on, at least one of "
        "each source it cites, unless a statement it carries rests on them",
    )


class ParagraphContract(BaseModel):
    paragraph_id: str = Field(description="<section_id>-<n>")
    job: str = Field(description="What the paragraph does, in one sentence")
    adds: str = Field(
        default="",
        description="What the reader knows after this paragraph that the paper has not yet said, "
        "in one sentence",
    )
    moves: list[str]
    sentences: list[SentencePlan] = Field(min_length=1)
    obligations: list[str] = Field(default_factory=list)
    needs: list[str] = Field(
        default_factory=list,
        description="Facts the record lacks, as short noun phrases; the paragraph is written "
        "without them and they go on the authors' list to complete",
    )
    single_sentence: SingleSentence | None = Field(
        default=None,
        description="Only for a paragraph of one sentence: transition (one sentence linking two "
        "parts), declaration (back matter) or enumeration (one method sentence that lists, such "
        "as a grid of settings); checked by code",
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


class StepChoice(BaseModel):
    """Whether a section takes one step of the venue's outline that is not obligatory, and why,
    from what this paper has to say there."""

    step: str = Field(description="A step id of venue_steps")
    take: bool
    reason: str = Field(
        min_length=1,
        max_length=300,
        description="Why, from this paper's record: what the step would carry, or that the paper "
        "has nothing for it",
    )


class SectionContracts(BaseModel):
    paragraphs: list[ParagraphContract] = Field(min_length=1)
    steps: list[StepChoice] = Field(
        default_factory=list,
        description="With venue_steps: one choice for each step that is not obligatory",
    )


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
    #: The Writing Bank step the sentence does, for its trace (logos spec 11, WB-702).
    step: str = Field(
        default="",
        description="Only when the task gives bank steps for the paragraph's moves: the id of the "
        "one step this sentence does, from those steps; else empty.",
    )


class DraftParagraph(BaseModel):
    paragraph_id: str
    sentences: list[Sentence] = Field(min_length=1)
    #: The logos move of a paragraph code writes (Data, Methods), which names its bank steps.
    move: SkipJsonSchema[str | None] = None

    @property
    def text(self) -> str:
        return " ".join(s.text.strip() for s in self.sentences)


#: Where the numbers of the paragraphs a section's writer divided for itself begin: its
#: paragraph n is ``<section>-<FREE_ID + n>``, so it is never taken for the plan's paragraph of
#: the same place ("discussion-2" is the plan's; "discussion-102" the writer's own second).
FREE_ID = 100


def free_paragraph(paragraph_id: str) -> bool:
    """A paragraph of a section written free inside its plan (spec 15, 5.6): the writer divided
    it, so no paragraph contract is its, and no step rewrites a sentence of it alone."""
    head, _, n = paragraph_id.rpartition("-")
    return bool(head) and n.isdigit() and int(n) > FREE_ID


def free_id(section_id: str, n: int) -> str:
    return f"{section_id}-{FREE_ID + n}"


class SectionDraft(BaseModel):
    paragraphs: list[DraftParagraph] = Field(min_length=1)


class Front(BaseModel):
    title: str = Field(min_length=10)
    abstract: str = Field(min_length=1)
    keywords: list[str] = Field(min_length=3, max_length=6)
    abstract_steps: list[str] = Field(
        default_factory=list,
        description="With abstract_moves: the step id each sentence of the abstract does, one per "
        "sentence, in order",
    )


class WrittenSection(BaseModel):
    section_id: str
    heading: str
    paragraphs: list[DraftParagraph]


class Paper(BaseModel):
    title: str
    abstract: str
    keywords: list[str]
    #: The step of the venue's outline each sentence of the abstract does, in order.
    abstract_steps: list[str] = Field(default_factory=list)
    sections: list[WrittenSection]
    #: Statements after the body (data and code availability, AI use, declarations).
    back_matter: list[WrittenSection] = Field(default_factory=list)
    #: Who wrote the paper, in the authors' own words (names, affiliations, ORCID, corresponding
    #: author): empty until they give it, and never written by the system.
    byline: str = ""
    #: The abstract as it was written free and passed the verifier at two looks, sentence by
    #: sentence: while the abstract reads so, it is not judged again nor rewritten alone.
    abstract_judged: str = ""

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
    significance: str | None = None  # the implication the story ends the argument on
    further: list[str] = field(default_factory=list)  # what the conclusion may leave open
    #: What the Conclusion's point may grant and give as its reason, in the form "Although …,
    #: claim because …" (8.2.1).
    although: list[str] = field(default_factory=list)
    #: The reader already knows the problem: the Introduction omits its context and cost (16.6).
    known: bool = False
    #: The Introduction ends on the main point, or on a launching point that promises it (16.4).
    response: Literal["point", "launch"] = "point"
    #: What each acknowledgment's answer rests on (the limitations, checks and values the debate
    #: named), by its statement id: the Limitations put a conceded objection with the threat it
    #: rests on.
    rests_on: dict[str, list[str]] = field(default_factory=dict)


@dataclass(frozen=True)
class ResearchGap:
    """A gap the hypothesis stage found in the prior studies before the study was run: its id,
    its words, and the citation keys of the cards that show it that the paper cites."""

    gap_id: str
    text: str
    keys: list[str]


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
    #: The sentences code writes from the record, by paragraph, where the paper prints the
    #: paragraph in prose: what every check reads the paper against.
    record_facts: dict[str, str] = field(default_factory=dict)
    _results_core: set[str] | None = field(default=None, repr=False)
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
    #: The judge of the step's later rewrites, by the comparison plan it reads (``judge_of``).
    judges: dict[int, Any] = field(default_factory=dict, repr=False, compare=False)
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
    #: The metric entries of the Writing Bank the run's frame holds, which code reads to class
    #: whether a prior study's result is on this study's measure; empty without a frame.
    bank_metrics: list = field(default_factory=list)
    #: The reporting standards the bank ties to the study's design, by name ("STROBE").
    design_standards: list = field(default_factory=list)
    #: The revisions the reading of the whole paper made to the synthesis plan where a source's
    #: own sentence showed it wrong (``revision.PlanRevision.as_json``), in order.
    plan_revisions: list = field(default_factory=list)
    #: The limitations weighed at the lock as changing no claim, which a supplementary table
    #: lists with why each changes none (each a frozen statement entry with its ``weight``).
    aside: list = field(default_factory=list)
    #: The supplementary tables that set prior studies beside this one, when the paper has them,
    #: each by its ``name`` and what it ``holds`` (``signoff.supplement_tables``).
    prior_tables: list[dict[str, str]] = field(default_factory=list)
    #: The kind of validity each limitation bears on (``external``, ``internal`` …), by its
    #: statement id: the type the bank gives the threat the limit was weighed as a case of. A
    #: limit weighed as a case of no bank threat has none.
    validity: dict[str, str] = field(default_factory=dict)
    #: The gaps the hypothesis stage found before the study, which the paper's gap is worded
    #: from (empty when the run has none: the gap is then worded from the cards).
    research_gaps: list[ResearchGap] = field(default_factory=list)
    #: The Toulmin card of each argued claim, by its id, as the frozen graph keeps it: where the
    #: claim holds (its qualifier) and where it fails (its rebuttals).
    bounds: dict[str, ToulminCard] = field(default_factory=dict)
    #: Verified sources the run has no card for: listed for the authors, never cited.
    candidates: list[Source] = field(default_factory=list)
    #: The researcher's own words for the study (the case's intent, problem and context): what
    #: the system was asked, never what the reader is told.
    brief: str = ""
    #: The least an acknowledgment must grant, by the id of the statement that carries it
    #: (The Craft of Research, 10.5.1): 5 for a conceded or undecided objection.
    ack_levels: dict[str, int] = field(default_factory=dict)
    #: The acknowledgments whose objection rests on evidence, by statement id: only these may
    #: open "Some evidence may suggest that …" (10.5.1).
    ack_evidenced: set[str] = field(default_factory=set)
    #: The answers code writes, by the id of the acknowledgment they answer: the record's reading
    #: of a result the study could not settle (which way it went, how far its interval reaches),
    #: printed by its marks, so no writer can drop or bend it.
    answers: dict[str, str] = field(default_factory=dict)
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

    def placeholder(self, section_id: str, uncited: bool = False) -> str | None:
        """What the authors write in place of the literature the run has not read: what prior
        studies report (Introduction) and how the findings compare with them (Discussion).
        ``uncited``: the run read cards, but none is a study the paper may compare with."""
        if self.cards and not uncited:
            return None
        spec = self.evidence.pkg.protocol.specification
        if section_id == "introduction":
            topic = (spec.title or spec.objective).rstrip(".")
            return TO_COMPLETE.format(
                f"what prior studies report on {topic[:1].lower() + topic[1:]}, with citations"
            )
        if section_id == "discussion":
            hs = required_verdicts(self.evidence.judgements, self.evidence.pkg)
            named = ", ".join(hs[:-1]) + f" and {hs[-1]}" if len(hs) > 1 else "".join(hs)
            return TO_COMPLETE.format(
                f"comparison with prior studies on {named or 'the findings'}"
                + (f"; {self.no_study_reason()}" if uncited else "")
            )
        return None

    def no_study_reason(self) -> str:
        """Why the paper compares with no prior study, as the search record says it."""
        foundation = self.evidence.pkg.scientific_foundation
        said = [
            f"{k.removeprefix('pair_studies:')}: {v}"
            for k, v in sorted((foundation.not_available if foundation else {}).items())
            if k.startswith("pair_studies:")
        ]
        base = "the literature search held no study this paper may compare with"
        return f"{base}; the search record says {'; '.join(said)}" if said else base

    @property
    def results_core(self) -> set[str]:
        """The core sentences code writes for the planned results."""
        from logos_writing.verbalize import result_sentences

        if self._results_core is None:
            self._results_core = result_sentences(self.evidence)
        return self._results_core

    def core_of(self, plan: SentencePlan, paragraph_id: str = "") -> str | None:
        """The core sentence code writes in place of a planned sentence: the evidence sentence
        that reports a planned result's estimate and interval, and the Introduction's sentence
        on the hypotheses the study tested."""
        from logos_writing.verbalize import (
            REACH,
            components_sentence,
            hypotheses_sentence,
            open_questions_sentence,
            reach_sentence,
            result_sentence,
        )

        if paragraph_id.startswith("introduction") and self.tests_hypotheses(plan):
            return hypotheses_sentence(self.evidence.pkg, plan.statements)
        if paragraph_id.startswith("conclusion") and self.leaves_open(plan):
            return open_questions_sentence(self.evidence.pkg, plan.statements)
        if self.bounds_comparison(plan, paragraph_id):
            return self.bounds_of(plan.cites)

        # The answer to an objection the record settles: the sentence after the objection that
        # carries both it and the result it is raised against.
        for sid in plan.statements:
            answer = self.answers.get(sid)
            st = self.statements.get(sid)
            if answer and st is not None and set(st.links_from) & set(plan.statements):
                return answer
        # A result is code's sentence wherever it is planned: as evidence, or as the topic of
        # the Results paragraph that reports it (written by the writer, the same result came
        # out without its estimate in one run, without its verdict in another).
        if paragraph_id.startswith("results") and plan.role == "qualification":
            # How far an unsettled result reaches the way its hypothesis predicted, from the
            # end of its interval on that side: code's, as its estimate is.
            ends = [k for k in plan.keys if REACH.match(k)]
            if len(ends) == 1 and len(plan.keys) == 1:
                return reach_sentence(self.evidence, ends[0])
        if plan.role != "evidence" and not (
            plan.role == "topic" and paragraph_id.startswith("results")
        ):
            return None
        # A result is said in full once, where it is reported: the Results. A section that sums
        # up or discusses it names it in its writer's words, so the paper never repeats the
        # Results sentence for sentence.
        if paragraph_id and not paragraph_id.startswith("results"):
            return None
        shown = [k for k in plan.keys if f"{k}.ci" in plan.keys]
        if len(shown) > 1 and (joint := components_sentence(self.evidence, shown)):
            return joint
        for key in plan.keys:
            if f"{key}.ci" in plan.keys:
                text = result_sentence(self.evidence, key, f"{key}.cases" in plan.keys)
                if text:
                    return text
        return None

    def tests_hypotheses(self, plan: SentencePlan) -> bool:
        """The planned sentence says what the study tested: it carries planned hypotheses and
        nothing else."""
        held = [self.statements.get(x) for x in plan.statements]
        return bool(held) and all(
            st is not None and st.type == "hypothesis" and st.status != "deferred" for st in held
        )

    def leaves_open(self, plan: SentencePlan) -> bool:
        """The planned sentence says what the study leaves open: it carries the hypotheses the
        study did not test, and at most the limitations that state them."""
        held = [self.statements.get(x) for x in plan.statements]
        return (
            plan.role == "further_research"
            and any(
                st is not None and st.type == "hypothesis" and st.status == "deferred"
                for st in held
            )
            and all(
                st is not None
                and (st.type == "hypothesis" and st.status == "deferred" or st.type == "limitation")
                for st in held
            )
        )

    @property
    def deferred_limits(self) -> set[str]:
        """The limitations that state a hypothesis the study put off."""
        deferred = {j.hypothesis_id for j in self.evidence.judgements if j.verdict == "deferred"}
        return {
            k
            for k, v in self.statements.items()
            if v.type == "limitation" and v.hypothesis_id in deferred
        }

    def bounds_of(self, cites: list[str]) -> str | None:
        """The sentence code writes on how far the one source of ``cites`` is like this study,
        from the comparison the synthesis plan made with it and the argument locked; None
        without one."""
        from logos_writing.verbalize import comparison_bounds_sentence

        if len(cites) != 1 or self.synthesis is None:
            return None
        # A comparison that disagrees is bounded by the warrant the two rest on differently,
        # which the writer words from the plan; one that agrees, by its attributes alone.
        made = [
            c
            for c in self.synthesis.comparisons
            if c.statement_id and c.warrant == "none" and self.card_keys.get(c.card_id) == cites[0]
        ]
        return comparison_bounds_sentence(made[0], cites[0]) if made else None

    def bounds_comparison(self, plan: SentencePlan, paragraph_id: str = "") -> bool:
        """The planned sentence bounds a comparison: in the Discussion, a qualification that
        carries no statement and cites the one source a locked comparison was made with."""
        return (
            paragraph_id.startswith("discussion")
            and plan.role == "qualification"
            and not plan.statements
            and self.bounds_of(plan.cites) is not None
        )

    def polish(self, text: str) -> str:
        """Text as the paper prints it: one spelling, and each term in the one case it has inside
        a sentence. The stored text, which the checks read, is left as it is."""
        text = craft.polish(text, self.spelling, self.terms, self.numbers)
        if self.interval_label == "CI":
            text = INTERVAL_WORD.sub(r"\1 CI\2", text)
        # the record's word for rows no model saw is the reader's "held-out"; a quotation stands
        parts = re.split(r"(“[^”]*”)", text)
        parts[::2] = [
            SEALED.sub(lambda m: f"{'H' if m[0][0] == 'S' else 'h'}eld{'-' if m[1] else ' '}out", x)
            for x in parts[::2]
        ]
        return "".join(parts)

    @property
    def ledger(self) -> dict[str, Entry]:
        return self.evidence.ledger

    @property
    def keys(self) -> list[str]:
        return [s.key for s in self.sources]

    @property
    def obligations(self) -> dict[str, Obligation]:
        return {o.obligation_id: o for o in self.evidence.obligations}

    def typed_allowed(self) -> TypedNumbers:
        """What a writer may type, with the count of the prior studies a gap is open among: the
        one count the gap's scope says ("among the six studies reviewed"), never another."""
        if not self.cards:
            return self.allowed
        studies = len(reviewed_keys(self))
        if not studies:
            return self.allowed
        lists = {k: set(v) for k, v in self.allowed.lists.items()}
        for noun in ("studies", "study"):
            lists.setdefault(noun, set()).add(studies)
        return replace(self.allowed, lists=lists)

    def source_figures(self, statements: Iterable[str] = (), sources: Iterable[str] = ()) -> set:
        """The figures a comparison with prior work may state as its source gives them: those of
        the quoted sentences of the sources a comparison cites. ``statements``: what a sentence
        carries; ``sources``: the sources of a comparison that is being worded."""
        keys = set(sources)
        for sid in statements:
            st = self.statements.get(sid)
            if st is not None and st.type == "comparison":
                keys |= set(st.sources)
        if not keys:
            return set()
        return figures_of(a.quote for a in self.atoms if a.quoted and a.key in keys)

    def recorded_words(self, statement: Statement) -> list[str]:
        """The record's own words of what a statement is worded from (a condition, a violated
        check, a claim the producer withholds), and the statement's own, held to the record when
        it was made: the figures those words give are the record's ("attributes 1–43")."""
        own = self.obligations
        return [
            own[o].what for o in statement.obligations if o in own and own[o].kind in RECORD_WORDED
        ] + [TOKEN.sub(" ", x) for x in (statement.text, statement.approved_text) if x]

    def value_words(self, text: str) -> list[str]:
        """What the values a sentence prints are, in the record's words: "the main analysis
        repeated without 72 columns" is said with its 72 (COIL run c8ae194c: refused in every
        paragraph of the Results and in the data report)."""
        return [self.ledger[k].label for k, _ in token_keys(text) if k in self.ledger]

    def studies_told(
        self, text: str, statements: Iterable[str] = (), about: Iterable[str] = ()
    ) -> set[str]:
        """The studies a text is about, by the results it prints and the hypotheses, analyses and
        flags of its statements (``about``: the ids of one being worded); empty when it does not
        say, or when the paper is of one study."""
        ids = {*about, *(k for k, _ in token_keys(text))}
        for sid in statements:
            if s := self.statements.get(sid):
                ids |= records_told(s)
        return letters_of(self.evidence.pkg, ids | {i.split(".", 1)[0] for i in ids})

    def text_problems(
        self,
        where: str,
        text: str,
        *,
        reader: bool = True,
        statements: Iterable[str] = (),
        sources: Iterable[str] = (),
        recorded: Iterable[str] = (),
        about: Iterable[str] = (),
    ) -> list[str]:
        """``reader``: the text is for the paper's reader, who never sees the writer's inputs; a
        report on those inputs (the data report) may name them. ``statements``, ``sources``: see
        ``source_figures``. ``recorded``: the record's own words of a statement being worded,
        whose figures it may give; a statement it carries gives its own (``recorded_words``):
        a limitation told to "keep the record's own numbers as its words give them" was then
        refused for typing them (COIL run 31aa998e)."""
        statements = list(statements)
        recorded = list(recorded) + [
            w
            for sid in statements
            if (s := self.statements.get(sid))
            for w in self.recorded_words(s)
        ]
        recorded += self.value_words(text)
        problems = [
            f"{where}: {p}"
            for p in token_problems(text, self.ledger, {k: k for k in self.labels}, self.keys)
        ]
        if UNRESOLVED_OPEN in text:
            problems.append(f"{where}: a value could not be traced; print it with a valid key")
        typed = typed_number_problems(
            text,
            self.ledger,
            self.typed_allowed(),
            self.source_figures(statements, sources) | figures_of(recorded),
        )
        if typed:
            problems.append(
                f"{where}: typed numbers {', '.join(typed)}; print results only with {{{{key}}}} "
                "marks (a typed number may only be a year, the number of a figure or table, part "
                "of a name the package gives, a constant the protocol fixed before the results, "
                "or the size of a list such as five splits)"
            )
        if any(VERDICT_LABEL.search(x) for x in style.split_sentences(text)) or bare_verdict(text):
            problems.append(
                f"{where}: a verdict is said in a sentence (“H3 was {{{{H3.verdict}}}}”), never "
                "as a label after a colon or in brackets"
            )
        problems += [f"{where}: {p}" for p in twin_word_problems(text, self.ledger)]
        problems += [f"{where}: {p}" for p in whether_verdict_problems(text)]
        problems += [f"{where}: {p}" for p in direction_problems(text, self.ledger)]
        problems += [f"{where}: {p}" for p in signed_by_problems(text, self.ledger)]
        problems += [f"{where}: {p}" for p in sign_agreement_problems(text, self.ledger)]
        problems += [f"{where}: {p}" for p in pointer_only_problems(text)]
        if reader:
            problems += [
                f"{where}: {p}"
                for p in section_where_problems(text, [x.heading for x in self.profile.sections])
            ]
        problems += [f"{where}: {p}" for p in bracketed_object_problems(text)]
        if reader:
            problems += [f"{where}: {p}" for p in cite_then_bracket_problems(text)]
        if reader:
            problems += [f"{where}: {p}" for p in bound_claim_problems(text)]
            problems += [f"{where}: {p}" for p in stacked_hedge_problems(text)]
            problems += [f"{where}: {p}" for p in term_as_metric_problems(text, self)]
            of = self.studies_told(text, statements, about)
            problems += [f"{where}: {p}" for p in reading_problems(text, self.evidence.pkg, of)]
        typed_exhibit = TYPED_EXHIBIT.search(TOKEN.sub(" ", text)) if reader else None
        if typed_exhibit:
            problems.append(
                f"{where}: “{typed_exhibit[0]}” is typed: name a figure or table only by its mark "
                "(“({{fig:<id>}})”); code numbers it in the paper's order, and a typed number "
                "may name another"
            )
        if self.interval_label == "interval" and CI_LABEL.search(TOKEN.sub(" ", text)):
            problems.append(
                f"{where}: the paper calls its intervals “95% interval”, as code prints them; "
                "write that label, never “CI” or “confidence interval”"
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
        problems += [f"{where}: {p}" for p in attribution_problems(text, self.sources)]
        problems += [f"{where}: {p}" for p in misnamed_problems(text, self.sources)]
        if ONLY_WHERE.search(text):
            problems.append(
                f"{where}: it says only where something is shown; say what it shows, the claim "
                "the exhibit bears out, with the exhibit in brackets after it"
            )
        problems += [f"{where}: {p}" for p in pointer_problems(text, self.shown)]
        carried = [self.statements[x].keys for x in statements if x in self.statements]
        problems += [
            f"{where}: {p}"
            for p in carried_pointer_problems(text, carried, self.shown)
            if f"{where}: {p}" not in problems
        ]
        problems += [f"{where}: {p}" for p in class_word_problems(text, statements, self)]
        problems += [f"{where}: {p}" for p in table_count_problems(text, self.shown)]
        problems += [
            f"{where}: {p}" for p in recount_problems(text, self.ledger, self.typed_allowed().lists)
        ]
        problems += [f"{where}: {p}" for p in denominator_problems(text, self.ledger)]
        problems += [f"{where}: {p}" for p in share_after_count_problems(text)]
        problems += [f"{where}: {p}" for p in taken_over_problems(text, self.ledger)]
        problems += [f"{where}: {p}" for p in share_form_problems(text, self.ledger)]
        problems += [f"{where}: {p}" for p in fraction_of_problems(text, self.ledger)]
        problems += [f"{where}: {p}" for p in noun_repeat_problems(text, self.ledger)]
        problems += [f"{where}: {p}" for p in noun_after_count_problems(text, self.ledger)]
        in_tables = {k for t, keys in self.shown.items() if t.startswith("tab:") for k in keys}
        problems += [
            f"{where}: {{{{{k}|pct}}}}: a table prints this value as a fraction; print it as the "
            f"table does, {{{{{k}}}}}"
            for k, form in token_keys(text)
            if form == "pct"
            and k in in_tables
            and not getattr(self.ledger.get(k), "percent", False)
        ]
        return problems

    def shows_value(self, s: Sentence) -> bool:
        """An evidence sentence that prints a value of the ledger."""
        return s.role == "evidence" and any(k in self.ledger for k, _ in token_keys(s.text))

    def joint_answer(self, statements: list[str]) -> str | None:
        """Code's one answer to the objection that two unsettled results show no effect, when
        its answers to each end alike: which way each estimate went, then that each interval
        holds the null value, said once. None when the statements carry other than two such
        answers, or when their answers end otherwise."""
        acks = sorted(x for x in statements if x.endswith(".framing") and x in self.answers)
        if len(acks) != 2:
            return None
        parts = [self.answers[x].partition(", but its interval includes ") for x in acks]
        if not all(sep for _, sep, _ in parts) or parts[0][2] != parts[1][2]:
            return None
        tail = (
            parts[0][2]
            .replace("as large as its upper end", "as large as either upper end")
            .replace("as large as its lower end", "as large as either lower end")
            .replace("the result is no clear difference", "each result is no clear difference")
        )
        first, second = parts[0][0], parts[1][0]
        both = f"{first}, and {second[:1].lower()}{second[1:]}"
        return f"{both}, but each interval includes {tail}"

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
        if s.text in self.results_core or bare_of_pointers(s.text) in self.results_core:
            return True
        if s.text in self.answers.values():
            return True
        if s.statements and s.text == self.joint_answer(s.statements):
            return True
        if (
            s.role == "qualification"
            and not s.statements
            and s.text == self.bounds_of(cite_keys(s.text))
        ):
            return True
        if s.statements:
            from logos_writing.verbalize import hypotheses_sentence, open_questions_sentence

            held = SentencePlan(role=s.role or "method", statements=s.statements)
            if self.tests_hypotheses(held) and s.text == hypotheses_sentence(
                self.evidence.pkg, s.statements
            ):
                return True
            if self.leaves_open(held) and s.text == open_questions_sentence(
                self.evidence.pkg, s.statements
            ):
                return True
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
        # The reruns of a deviation print in the supplementary table of deviations.
        deviations = {d.deviation_id for d in self.evidence.pkg.protocol.deviations}
        keys |= {k for k, e in self.ledger.items() if e.source in deviations}
        return {_result(k) for k in keys}

    def sentence_problems(self, where: str, s: Sentence) -> list[str]:
        if self.trusted(s):
            return []  # written by code from the package; a claimed origin alone is not trusted
        problems = self.text_problems(where, s.text, statements=s.statements)
        problems += [f"{where}: {p}" for p in statement_id_problems(s.text, self.statements)]
        if not where.startswith(("methods", "data")):
            problems += [
                f"{where}: {p}"
                for p in analysis_id_problems(s.text, analysis_ids(self.evidence.pkg))
                + hypothesis_label_problems(s.text, introduced_hypotheses(self.evidence.pkg))
            ]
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
        if not claims:
            problems += [f"{where}: {p}" for p in style.unclaimed_problems(s.text)]
        if any(c.type == "implication" for c in carried):
            problems += [f"{where}: {p}" for p in untested_use_problems(s.text, self.statements)]
        problems += [f"{where}: {p}" for p in style.sentence_style_problems(s.text)]
        problems += [f"{where}: {p}" for p in argued_problems(s, self)]
        problems += [f"{where}: {p}" for p in citing_problems(s.text, self)]
        problems += [f"{where}: {p}" for p in typed_verdict_problems(s.text, self.ledger)]
        problems += [f"{where}: {p}" for p in shared_verdict_problems(s.text, self.ledger)]
        problems += [f"{where}: {p}" for p in foreign_verdict_problems(s.text, self)]
        problems += [
            f"{where}: {p}" for p in carried_direction_problems(s.text, carried, self.ledger)
        ]
        if claims:
            settings = tuple(
                style.setting_nouns(self.evidence.pkg.protocol.specification.population)
            )
            problems += [f"{where}: {p}" for p in scope_problems(s.text, claims, settings)]
        problems += [
            f"{where}: {p}"
            for p in craft.hard_problems(
                s.text,
                significant=self.significant,
                supported=self.all_supported(carried),
                equivalence=self.reads_equivalence(s.text, carried),
                exploratory=any(c.status == "exploratory" for c in carried),
                claim=bool(claims) or bool(token_keys(s.text)),
                question=where.startswith("introduction"),
                conclusion=where.startswith("conclusion"),
                robustness=self.reports_robustness(s.text, carried),
                names=[t.name for t in self.evidence.pkg.protocol.specification.treatments],
                reported=reports_a_source(s.text, carried),
            )
        ]
        return problems

    def reports_robustness(self, text: str, carried: list[Statement]) -> bool:
        """The sentence prints, or carries a statement of, a robustness analysis of the record:
        the one place "robust" is the record's word, not hype (Writing Craft 6.8)."""
        robust = {
            c.comparison_id for c in self.evidence.pkg.results.comparisons if c.role == "robustness"
        }
        keys = [k for c in carried for k in c.keys] + [k for k, _ in token_keys(text)]
        return any(k.split(".", 1)[0] in robust for k in keys)

    def reads_equivalence(self, text: str, carried: list[Statement]) -> bool:
        """The sentence rests on an equivalence the record tested and found: it prints a value or
        the verdict of such a hypothesis, or carries a statement drawn from one or worded with
        the same word; or it says how the rule or its margin reads something. Only then may it
        say "equivalent" or "similar"; the switch was never set, so a study whose verdicts were
        equivalences could not use the word (COIL run 31aa998e)."""
        found = {
            j.hypothesis_id: j.analysis_ids
            for j in self.evidence.judgements
            if (v := self.ledger.get(f"{j.hypothesis_id}.verdict")) is not None
            and str(v.value) == "equivalent"
        }
        if not found:
            return False
        own = {a for ids in found.values() for a in ids} | set(found)
        drawn = [self.statements[x] for c in carried for x in c.links_from if x in self.statements]
        keys = [k for c in [*carried, *drawn] for k in c.keys] + [k for k, _ in token_keys(text)]
        return (
            any(k.split(".", 1)[0] in own for k in keys)
            or any(craft.SAMENESS.search(c.text) for c in carried)
            or RULE_READS.search(text) is not None
        )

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


def reports_a_source(text: str, carried: list[Statement]) -> bool:
    """The sentence cites a study and says nothing of this one's results: it carries no statement
    of them, prints no value and does not speak of this study or its authors."""
    return (
        bool(cite_keys(text))
        and not token_keys(text)
        and all(c.type in ("background", "gap") for c in carried)
        and not OWN_VOICE.search(style.plain(text))
    )


#: This study or its authors, as a sentence's own voice.
OWN_VOICE = re.compile(r"\b(?:we|our|ours|us|(?:this|the\s+present|the\s+current)\s+study)\b", re.I)
#: The decision rule, or the margin it uses, as what a sentence speaks of.
RULE_READS = re.compile(r"\b(?:margin|rule)\b", re.I)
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


def source_spans(sources: Iterable[Source]) -> list[dict]:
    """Each sentence a verified source states, with its place: the paper of a literature card by
    the sentences of its own the card rests on, any other source by its abstract. A statement
    about a source rests on these, one by one (The Craft of Research, 6.6.4; 14.6.1: cite each
    use individually)."""
    out: list[dict] = []
    for s in sources:
        if s.status != "verified":
            continue
        place, sentences = ("states", s.quotes) if s.quotes else ("abstract", None)
        if sentences is None:
            sentences = style.split_sentences(s.abstract)
        out += [
            {"span_id": f"{s.key}#{place}.{i}", "source": s.key, "text": text}
            for i, text in enumerate(sentences, start=1)
        ]
    return out


#: Where a gap turns from what prior studies found to what they leave open.
NOT_KNOWN = re.compile(
    r"\b(?:(?:it\s+)?(?:is|remains)\s+(?:not\s+(?:yet\s+)?known|unknown|unclear)|"
    r"no\s+(?:prior\s+|earlier\s+|reviewed\s+)?(?:study|studies)\b|"
    r"none\s+of\s+(?:them|these|those)\b|"
    r"(?:has|have)\s+not\s+(?:yet\s+)?been\s+(?:tested|reported|examined|studied|measured))",
    re.I,
)
#: What a background says when it reports prior work, which it then cites.
PRIOR_WORK = re.compile(
    r"\b(?:stud(?:y|ies)|literature|prior\s+work|previous\s+work|earlier\s+work|authors?|"
    r"researchers?|reported|reports|have\s+been\s+shown|has\s+been\s+shown)\b",
    re.I,
)
#: This paper's own study, which a background of its case may name without a source.
OWN_STUDY = re.compile(
    r"\b(?:this|the\s+present|the\s+current|our|the)\s+study\b(?!\s+(?:by|of)\b)", re.I
)
#: A capitalised word that names something of the sources (a model, a dataset, a place).
NAME = re.compile(r"\b[A-Z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)*\b")
#: Words that open sentences or clauses with a capital and name nothing.
UNNAMED = frozenset(["A", "An", "The", "In", "For", "At", "Prior", "Previous", "Earlier", "It"])


def known_part(gap: str) -> str:
    """What a gap says prior studies found, before it turns to what they leave open; empty when
    it opens on what is not known."""
    found = NOT_KNOWN.search(gap)
    return gap[: found.start()].strip(" ,;:-") if found else ""


def span_problems(text: str, spans: list[str]) -> list[str]:
    """What a sentence says of its sources that the source sentences it rests on do not say: a
    number, a name, or a claim verb stronger than theirs (The Craft of Research, 9.4.1: report
    evidence accurately; 6.6.4: record the scope and confidence of a claim)."""
    said = " ".join(spans)
    bare = strip_marks(text)
    out = []
    typed, given = figures_of([bare]), figures_of([said])
    missing = sorted(typed - given)
    if missing:
        out.append(
            f"{', '.join(missing)}: no sentence it rests on gives this number; give the number "
            "as the source states it, or leave it out"
        )
    lower = craft.style_stems(said) | {w.lower() for w in re.findall(r"[A-Za-z0-9-]+", said)}
    first = {m.group(0).split()[-1] for m in re.finditer(r"(?:^|[.;:]\s+)([A-Z]\w*)", bare)}

    def opens(name: str) -> bool:
        """The word names nothing: it has its capital for opening a sentence, alone or as the
        first part of a compound ("Probability-estimation trees …")."""
        head, *rest = name.split("-")
        return name in first or (head in first and bool(rest) and all(x.islower() for x in rest))

    names = [
        n
        for n in dict.fromkeys(NAME.findall(bare))
        if n not in UNNAMED
        and not re.fullmatch(HYPOTHESIS, n)
        and n.lower() not in lower
        and not craft.style_stems(n) <= lower
        and not opens(n)
    ]
    if names:
        out.append(
            f"“{names[0]}”: no sentence it rests on names it; say what the source says, in its "
            "terms, and say a fact of this study in a statement of its own"
        )
    strongest = max((style.ORDER[style.strength_of(sp)] for sp in spans), default=0)
    said_as = style.strength_of(bare)
    if style.ORDER[said_as] > strongest:
        out.append(
            f"“{style.strong_claim_verb(bare) or said_as}” says it more firmly than the sentences "
            "it rests on; use their strength (a source that reports a result is said to report "
            "it)"
        )
    return out


def source_statement_problems(
    kind: str,
    text: str,
    sources: list[str],
    span_ids: list[str],
    spans: dict[str, dict],
    unreadable: set[str],
) -> list[str]:
    """What a gap or a background says of its sources that they do not bear out. Each cited
    source is cited for sentences of its own, named by span id (The Craft of Research, 14.6.1);
    what the statement says of them keeps their numbers, names and strength (9.4.1, 6.6.4). A
    gap opens on what those sentences show before it turns to what they leave open (16.2-16.3),
    when a source it cites can be read. A background that reports no prior work is a fact of the
    study's own case and cites none."""
    out: list[str] = []
    unknown = [x for x in span_ids if x not in spans]
    if unknown:
        out.append(f"{unknown} are not source sentences: name ids of the sentences given")
    rests = [spans[x] for x in span_ids if x in spans]
    stray = sorted({r["source"] for r in rests} - set(sources))
    if stray:
        out.append(f"it rests on sentences of {stray}, which it does not cite: cite them or drop")
    for key in sources:
        if key not in unreadable and not any(r["source"] == key for r in rests):
            out.append(
                f"it cites {key} but rests on none of its sentences: name the sentences "
                f"({span_form(key, spans)}) that show what it says"
            )
    texts = [r["text"] for r in rests]
    if kind == "background":
        if not sources and (prior := PRIOR_WORK.search(OWN_STUDY.sub(" ", text))):
            out.append(
                f"“{prior[0]}” reports prior work without its sources: cite the sources and the "
                "sentences that show it; a fact of this study's own case cites none and is said "
                f"without “{prior[0]}”"
            )
        elif texts:
            out += span_problems(text, texts)
    if kind == "gap" and any(key not in unreadable for key in sources):
        known = known_part(text)
        if len(own_words(known)) < 3:
            out.append(
                "it says what is not known without what the cited studies found (The Craft of "
                "Research, 16.2-16.3): open on what their sentences show, then turn to what they "
                "leave open (“Prior studies found that …; it is not known whether …”)"
            )
        elif texts:
            out += span_problems(known, texts)
    return out


def readable_sources(frame: Frame) -> set[str]:
    """The keys of the verified sources whose own sentences the run has."""
    return {s.key for s in frame.sources if s.status == "verified" and not s.unreadable}


def held_gaps(frame: Frame) -> dict[str, str]:
    """The gaps held back after their repairs, each with why."""
    return {
        sid: s.blocked_reason or "blocked"
        for sid, s in frame.statements.items()
        if s.type == "gap" and s.status == "blocked"
    }


def cited_span_problems(plan: SentencePlan, frame: Frame) -> list[str]:
    """A planned sentence that cites a source rests on sentences of it, named in its spans or in
    those of a statement it carries (The Craft of Research, 14.6.1), and on no sentence of a
    source it does not cite."""
    spans = {x["span_id"]: x for x in source_spans(frame.sources)}
    unreadable = {s.key for s in frame.sources if s.unreadable}
    carried = [
        x for sid in plan.statements if sid in frame.statements for x in frame.statements[sid].spans
    ]
    out = []
    unknown = [x for x in plan.spans if x not in spans]
    if unknown:
        out.append(f"{unknown} are not source sentences: name ids of the sentences given")
    stray = sorted({spans[x]["source"] for x in plan.spans if x in spans} - set(plan.cites))
    if stray:
        out.append(f"its spans are sentences of {stray}, which it does not cite")
    rests = {spans[x]["source"] for x in [*plan.spans, *carried] if x in spans}
    for key in plan.cites:
        if key in spans_sources(spans) and key not in unreadable and key not in rests:
            out.append(
                f"it cites {key} but rests on none of its sentences: name them in its spans "
                f"({span_form(key, spans)}), or carry the statement that rests on them"
            )
    # A citation stands on the claim its source supports. A sentence that says a statement of
    # prior work says what that statement's sources state: a source the statement does not rest
    # on, cited there, is credited with a claim it never made.
    sourced = [
        frame.statements[sid]
        for sid in plan.statements
        if sid in frame.statements and frame.statements[sid].sources
    ]
    if sourced:
        theirs = {k for st in sourced for k in st.sources}
        beside = [k for k in plan.cites if k not in theirs]
        if beside:
            out.append(
                f"it says {', '.join(st.statement_id for st in sourced)}, which rests on "
                f"{', '.join(sorted(theirs))}, and cites {', '.join(beside)} beside them: a "
                "reader takes every source cited there to state it. Cite a source only in a "
                "sentence that carries a statement resting on it"
            )
    return out


def span_form(key: str, spans: dict[str, dict]) -> str:
    """How the sentence ids of a source read: its card's sentences or its abstract's."""
    place = next((x.split("#")[1].split(".")[0] for x in spans if x.startswith(key + "#")), "")
    return f"{key}#{place or 'abstract'}.N"


def spans_sources(spans: dict[str, dict]) -> set[str]:
    return {x["source"] for x in spans.values()}


def _number_words(text: str) -> list[int]:
    return [NUMBER_WORDS[m[1].lower()] for m in WORD_NUMBER.finditer(text)]


def figures_of(texts: Iterable[str]) -> set[str]:
    """The numbers these texts give, in figures or in words: a source that writes "all four
    algorithms" gives four (COIL run c8ae194c: its own words refused in six answers)."""
    texts = list(texts)
    return numerals_of(texts) | {str(n) for t in texts for n in _number_words(t)}


def _record_strings(value: Any) -> list[str]:
    """Every string the record holds, wherever it sits."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for v in value.values() for s in _record_strings(v)]
    if isinstance(value, list):
        return [s for v in value for s in _record_strings(v)]
    return []


def uncited_quotation_problems(text: str, frame: Frame) -> list[str]:
    """A quotation in a sentence that cites no source: a quotation of another work stands only
    with its citation (Writing Craft CR-1305). The study's own record is not another work: its
    words, as the record states them (a protocol's split rule), may be quoted without one."""
    spans = [m[1] for m in style.QUOTED.finditer(text)]
    if not spans:
        return []
    record = "\n".join(style._same(s) for s in _record_strings(frame.evidence.pkg.model_dump()))
    return [
        f"the quotation “{span[:40]}…” needs the citation of its source; a sentence that cites "
        "none says it in its own words"
        for span in spans
        if style._same(span) not in record
    ]


def citing_problems(text: str, frame: Frame) -> list[str]:
    """A sentence that cites a source: prints none of the study's own computed values; quotes
    the source only word for word; and attributes no finding to a source whose content the run
    could not read, which it may only list among the studies of its topic."""
    keys = cite_keys(text)
    if not keys:
        return uncited_quotation_problems(text, frame)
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
            "a conceded objection is granted plainly (“Admittedly, …”, “We "
            "cannot rule out that …”), never waved away with “despite” or “although”"
        )
    own = [x for x in s.statements if x in frame.assumed]
    if own and not ASSUMES.search(text):
        # The warrant is named: "a warrant no source states …" said of a paragraph went back
        # seven times while the claim's own sentence listed it (COIL run 8e6e2995).
        out.append(
            f"{own[0]} is a warrant no source states, the study's own assumption: the sentence "
            f"that lists {own[0]} says so (“We assume that …”, “This comparison rests on the "
            "assumption that …”), never as settled fact, and in this study's terms (its decision, "
            "measure and splits), never the warrant's general rule; a sentence that states the "
            "claim does not list it, so say the warrant in a sentence of its own"
        )
    out += [p for x in s.statements for p in response_problems(text, frame.statements.get(x))]
    record = frame.sex_term
    for word, pattern in SEX_GENDER.items():
        if record and word != record and pattern.search(text):
            out.append(f"the record's variable is “{record}”; call it that, not “{word}”")
    return out


#: A sentence that says where a result is reported, and nothing of what it is: in the passive
#: ("is shown in"), in the active ("the analysis reported monthly reductions"), or as a spread
#: that says neither which way nor how far ("varied across months").
REPORTED_WHERE = re.compile(
    r"\b(?:is|are|was|were)\s+(?:\w+\s+)?(?:reported|shown|presented|given|listed|"
    r"summari[sz]ed|displayed|collected|gathered|included\s+(?:with|alongside))\b|"
    r"\b(?:reported|reports|showed|shows|presented|presents|displayed|displays|listed)\b|"
    r"\bvar(?:y|ies|ied|ying)\b|"
    r"\bappears?\b|\bbrings?\s+together\b|\bcan be found\b",
    re.I,
)
#: Words that say what a result was.
RESULT_WORDS = re.compile(
    r"\b(?:higher|lower|larger|smaller|gain\w*|los[st]|rose|fell|increase\w*|decrease\w*|"
    r"improv\w*|exceed\w*|differ(?:s|ed|ing)?|zero|clear|above|below|retain\w*|kept|held|same|"
    r"highest|lowest|most|least|supported|shown|not shown)\b",
    re.I,
)


def pointer_only_problems(text: str) -> list[str]:
    """A sentence that names a table or figure only to say a result is reported there tells the
    reader nothing they could not get from the bracket (The Craft of Research, 13.4: each
    sentence does something for the argument): it says what the result was, the exhibit in
    brackets. A sentence that prints a value says what it is."""
    marks = [k for k, _ in token_keys(text)]
    if not marks or any(not k.startswith(("tab:", "fig:")) for k in marks):
        return []
    plain = style.plain(TOKEN.sub(" ", text))
    if not REPORTED_WHERE.search(plain) or RESULT_WORDS.search(REPORTED_WHERE.sub(" ", plain)):
        return []
    return [
        "the sentence only says where a result is reported; say what it was (its direction, "
        "whether its interval included zero), naming it, with the exhibit in brackets"
    ]


def section_where_problems(text: str, headings: Iterable[str]) -> list[str]:
    """The same for a sentence that sends the reader to a section of the paper: "the
    course-level check is also reported in Results" says nothing of what it found (v142pf6
    Discussion, four sentences). ``headings``: the paper's section headings, as the venue's
    profile names them."""
    plain = style.plain(TOKEN.sub(" ", text))
    names = [h for h in headings if h and re.search(rf"\b{re.escape(h)}\b", plain)]
    # A supplementary table is a place the same way ("… is reported in Supplementary Table S5").
    names += re.findall(r"Supplementary Table S\d+", plain)
    if not names or not REPORTED_WHERE.search(plain):
        return []
    if RESULT_WORDS.search(REPORTED_WHERE.sub(" ", plain)):
        return []
    return [
        f"the sentence only says that something is reported in {names[0]}; say what it found "
        "(its direction, whether its interval stayed above the smallest gain of interest or "
        "included zero, whether the verdict held)"
    ]


#: An exhibit mark in brackets that a preposition governs ("shown in ({{tab:models}})"): the
#: bracket makes the sentence read "shown in (Table 1)".
BRACKETED_OBJECT = re.compile(
    r"\b(?:in|see|from|of|on|by|with)\s+\(\s*\{\{(?:tab|fig):[^}]+\}\}\s*\)", re.I
)


def bracketed_object_problems(text: str) -> list[str]:
    """A table or figure the sentence names as part of it is written bare ("as Table 1
    shows"), and one it only points to stands in brackets after the claim ("… (Table 1)"):
    never both, as "shown in (Table 1)"."""
    found = BRACKETED_OBJECT.search(text)
    return (
        [
            f"“{found[0]}” reads “in (Table 1)”: point to the exhibit in brackets after the claim "
            "(“… lower error ({{tab:<id>}})”), or name it bare in the sentence (“as {{tab:<id>}} "
            "shows”)"
        ]
        if found
        else []
    )


#: A citation bracket and then another bracket right after it.
CITE_THEN_BRACKET = re.compile(r"\[@[^\]]+\]\s*\(")


def cite_then_bracket_problems(text: str) -> list[str]:
    """A citation and a pointer each in its own bracket, side by side, print as two brackets in
    a row ("(Andika Putra et al., 2025) (Supplementary Table S8)", v142pf10 Discussion), which the
    whole document's read finds: the pointer goes where the sentence names what it shows, or the
    two share the sentence's end in one order the reader can follow."""
    return (
        [
            "a citation's bracket is followed at once by another bracket, which prints as two "
            "brackets in a row: put the pointer after the clause it supports, apart from the "
            "citation, or name the exhibit in the sentence"
        ]
        if CITE_THEN_BRACKET.search(text)
        else []
    )


#: Where the paper's response begins after an acknowledgment (The Craft of Research, 10.5.2).
#: Where a sentence turns from the reader's view to the paper's answer ("…, but …", "…, although
#: the record shows …").
RESPONSE = re.compile(
    r"(?:,|;)\s*(?:but|however|yet|although|though|whereas)\b|\.\s+(?:But|However)\b"
)


#: The words an acknowledgment opens with (The Craft of Research, 10.5.1).
ACKNOWLEDGES = re.compile(
    r"\s*(?:it is easy to|some evidence|it may seem|this may have|a reader may think|"
    r"a natural first reading|at first sight|others might object|"
    r"there are (?:those|some|many)|"
    r"some (?:researchers|critics|scholars)|it must be acknowledged|admittedly|granted|"
    r"we cannot rule out|although|while|despite|even though)\b",
    re.I,
)


#: How much of a claim's own words a Limitations sentence may say before it says the claim again.
STANDING_OVERLAP = 0.7


def standing_claim_problems(para: DraftParagraph, frame: Frame) -> list[str]:
    """A Limitations paragraph closes on what of the claim still stands under its limit, the
    claim named briefly by what it found and bounded by that limit, never the claim's whole
    sentence nor its verdict again: the claim
    and its verdict were said where they were reached. The claim is held in both its wordings:
    the locked one and the one the researcher approved, which adds its scope and its hedge, so
    a sentence that says the locked claim again ("consistent with the conclusion that, for the
    evaluated period, B predicted with a lower error than A") is found though it leaves out
    the words the approved wording adds."""
    if not para.paragraph_id.startswith("limitations-"):
        return []
    out = []
    for i, s in enumerate(para.sentences, start=1):
        if frame.trusted(s):
            continue
        claims = [
            frame.statements[x]
            for x in s.statements
            if x in frame.statements
            and frame.statements[x].type in ("finding", "conclusion", "implication")
        ]
        if not claims:
            continue
        said = style.stems(TOKEN.sub(" ", s.text))
        verdict = any(k.endswith(".verdict") for k, _ in token_keys(s.text))
        whole = [
            c.statement_id
            for c in claims
            if any(
                (words := own_words(wording)) and len(words & said) >= STANDING_OVERLAP * len(words)
                for wording in dict.fromkeys(x for x in (c.approved_text, c.text) if x)
            )
        ]
        if verdict or whole:
            out.append(
                f"{para.paragraph_id}.s{i}: it says the claim again"
                + (f" ({', '.join(whole)}, in most of its words)" if whole else " with its verdict")
                + ": say only what of it still stands under this paragraph's limit, the claim "
                "named briefly by what it found and bounded by that limit in words of its own, "
                "never its whole sentence or its verdict"
            )
    return out


#: How many words of another paragraph's limit, its own and no other's, a Limitations closing
#: may say before it names that limit.
OTHER_LIMIT_WORDS = 2
#: Words every closing may say, whatever its limit: how a claim is bounded, not by what.
BOUNDING_WORDS = (
    "not no hold holds within mean means include includes zero interval intervals establish "
    "established show shows result results finding findings claim conclusion therefore thus "
    "limit limits limited bound bounded study evaluated split splits data estimate difference"
)


def closing_limit_problems(paragraphs: list[DraftParagraph], frame: Frame) -> list[str]:
    """Each Limitations paragraph closes on what of the claim stands under its own limit, never
    under another paragraph's: a closing that says the words only another paragraph's limit says
    ("not for later periods" in a paragraph on shared courses) says that limit twice, and every
    paragraph would close alike."""
    statements = getattr(frame, "statements", None) or {}
    limits = ("limitation", "acknowledgment")

    def carried(para: DraftParagraph, kinds) -> list[str]:
        return [
            x
            for s in para.sentences
            for x in s.statements
            if x in statements and statements[x].type in kinds
        ]

    def words_of(ids) -> set[str]:
        return {
            w
            for x in ids
            for wording in (statements[x].approved_text, statements[x].text)
            if wording
            for w in own_words(TOKEN.sub(" ", wording))
        }

    mine = [p for p in paragraphs if p.paragraph_id.startswith("limitations-")]
    terms = {w for t in getattr(frame, "key_terms", []) or [] for w in own_words(t)}
    out = []
    for para in mine:
        own = words_of(carried(para, limits))
        for i, s in enumerate(para.sentences, start=1):
            claims = [
                x
                for x in s.statements
                if x in statements
                and statements[x].type in ("finding", "conclusion", "implication")
            ]
            if not claims or frame.trusted(s):
                continue
            said = style.stems(TOKEN.sub(" ", s.text))
            known = own | words_of(claims) | terms | style.stems(BOUNDING_WORDS)
            for other in mine:
                if other is para:
                    continue
                for x in dict.fromkeys(carried(other, ("limitation",))):
                    theirs = words_of([x]) - known
                    shared = sorted(theirs & said)
                    if len(shared) >= OTHER_LIMIT_WORDS:
                        out.append(
                            f"{para.paragraph_id}.s{i}: it bounds the claim by the limit of "
                            f"{other.paragraph_id} ({x}: “{', '.join(shared)}”), which that "
                            "paragraph states: bound it by this paragraph's own limit"
                        )
                        break
                else:
                    continue
                break
    return out


#: How many words only one limit, objection or note says a sentence of another paragraph may say
#: before it says that point again.
ELSEWHERE_WORDS = 3
#: The sections that discuss what the Results report: each point they make is made once.
DISCUSSING = ("discussion", "limitations", "conclusion")
#: A prior study named in the running text ("Xin (2026) reported …", "Smith et al. (2020)").
NAMED_STUDY = re.compile(r"\b[A-Z][\w'-]+(?: et al\.| and [A-Z][\w'-]+)? \(\d{4}[a-z]?\)")


def said_elsewhere(
    sentences: list[tuple[str, Sentence]], frame: Frame
) -> list[tuple[str, str, str]]:
    """Each sentence of the sections that discuss the results that says the point of a limit, an
    objection or a note another paragraph carries, in words only that point says: (sentence id,
    statement id, the paragraph that carries it). The story recalls claims; it says each of
    these in one paragraph."""
    statements = getattr(frame, "statements", None) or {}
    ideas = ("limitation", "acknowledgment", "note")
    homes: dict[str, set[str]] = {}
    for sid, s in sentences:
        for x in s.statements:
            homes.setdefault(x, set()).add(sid.rsplit(".s", 1)[0])

    def words_of(x: str) -> set[str]:
        st = statements[x]
        return {
            w
            for wording in (st.approved_text, st.text)
            if wording
            for w in own_words(TOKEN.sub(" ", wording))
        }

    # The note of a planned analysis's rechecks says the reading of the locked rule, in the words
    # every finding is read in: those words are no point of its own.
    points = {
        x: words_of(x)
        for x in homes
        if x in statements and statements[x].type in ideas and not x.startswith("R-")
    }
    terms = {w for t in getattr(frame, "key_terms", []) or [] for w in own_words(t)}
    common = terms | style.stems(BOUNDING_WORDS)
    # A word two points share says neither alone.
    seen: Counter = Counter(w for ws in points.values() for w in ws)
    out = []
    for sid, s in sentences:
        pid = sid.rsplit(".s", 1)[0]
        # A sentence that cites a prior study says that study's setting, which a limit of this
        # one may share words with.
        if (
            pid.split("-", 1)[0] not in DISCUSSING
            or frame.trusted(s)
            or cite_keys(s.text)
            or NAMED_STUDY.search(s.text)
        ):
            continue
        claims = [x for x in s.statements if x in statements]
        own = {w for x in claims for w in words_of(x)} | common
        said = style.stems(TOKEN.sub(" ", s.text))
        for x, ws in points.items():
            if x in s.statements or pid in homes[x]:
                continue
            only = {w for w in ws if seen[w] == 1} - own
            if len(only & said) >= ELSEWHERE_WORDS:
                out.append((sid, x, sorted(homes[x])[0]))
                break
    return out


def answered_once_problems(para: DraftParagraph, frame: Frame) -> list[str]:
    """A paragraph that raises a reader's objection says it, then answers it once (The Craft of
    Research, 10.4): the objection's sentence ends on the objection, and the next sentence that
    carries the acknowledgment answers it from its grounds ("But the course-level interval …").
    An objection's sentence that turns on "but" to the answer, followed by another sentence
    that answers it, says the answer twice."""
    out = []
    for x in dict.fromkeys(x for s in para.sentences for x in s.statements):
        st = frame.statements.get(x)
        if st is None or st.type != "acknowledgment":
            continue
        carrying = [(i, s) for i, s in enumerate(para.sentences, 1) if x in s.statements]
        if len(carrying) < 2:
            continue
        i, first = carrying[0]
        text = style.plain(first.text)
        if not frame.trusted(first) and ACKNOWLEDGES.match(text) and RESPONSE.search(text):
            out.append(
                f"{para.paragraph_id}.s{i}: the objection's sentence also gives the answer, which "
                f"the next sentence carrying {x} gives again; end this one on the objection and "
                "answer it once, in the next sentence, from its grounds (“But …”)"
            )
    return out


def _ack_parts(st: Statement) -> tuple[str, str]:
    """An acknowledgment statement's objection and the paper's answer, as code words them."""
    objection, _, rest = st.text.removeprefix("A reader may object: ").partition(
        " The paper's answer: "
    )
    return objection, rest.split(" What the claim grants: ")[0]


def response_problems(text: str, st: Statement | None) -> list[str]:
    """After an acknowledgment, the words that begin with "but" or "however" are the paper's
    response, its answer from the record (The Craft of Research, 10.5.1-10.5.2): what follows
    them says what the answer says beyond the objection. A sentence that puts the objection's own
    reason there ("…, but students share courses") argues the reader's side as the paper's."""
    if st is None or st.type != "acknowledgment" or not ACKNOWLEDGES.match(text):
        return []
    found = list(RESPONSE.finditer(text))
    if not found:
        return []
    objection, answer = _ack_parts(st)
    own = style.stems(answer) - style.stems(objection) - style.stems(" ".join(style.FUNCTION_WORDS))
    said = style.stems(text[found[-1].end() :])
    if not own or said & own:
        return []
    return [
        "after “but” comes the paper's answer, from its grounds, not the objection's own reason: "
        f"say what the answer says ({answer})"
    ]


#: Words that draw a conclusion from what came before.
INFERENCE = re.compile(
    r"\b(?:therefore|thus|hence|consequently|as a result)\b|(?:^|[,;] )so\b(?! that| far)", re.I
)


#: The kinds of statement whose limit a later sentence of the paragraph may draw on: "the gain
#: is therefore a within-period estimate" after the limitation that bounds it.
BOUNDS = ("limitation", "assumption")


def inference_problems(s: Sentence, before: set[str], frame: Frame) -> list[str]:
    """ "Therefore" draws a conclusion, so it stands only where the paragraph has given its
    premise: in the same sentence, as the clause before the word ("the gain held when courses
    were resampled, so it does not rest on a few courses"); in an earlier sentence that says
    the premise of the conclusion or implication this one carries; or, for a sentence that
    qualifies a claim or sums the paragraph up, in an earlier sentence that states the limit it
    draws on. Anywhere else it asserts a step the argument does not make."""
    text = style.plain(s.text)
    found = INFERENCE.search(text)
    if not found:
        return []
    head = text[: found.end() - len(found[0].lstrip(",; "))]
    if head.rstrip().endswith((",", ";")) and len(head.split()) >= 4:
        return []
    drawn = [
        st
        for x in s.statements
        if (st := frame.statements.get(x)) is not None and st.type in WARRANTED
    ]
    if any(set(st.links_from) & before for st in drawn):
        return []
    limits = {x for x in before if getattr(frame.statements.get(x), "type", "") in BOUNDS}
    if s.role in ("qualification", "summary") and limits:
        return []
    return [
        f"“{found[0].strip(',; ')}” draws a conclusion the paragraph has not argued for: carry the "
        "conclusion after the statement it is drawn from, or use a connective that claims no "
        "inference (“also”, “then”, “in addition”)"
    ]


#: A verdict said in words: "H2 was supported", "H4 was not shown".
TYPED_VERDICT = re.compile(
    r"(?i:\b(?:was|were|is|are)\s+(?:not\s+)?(?:supported|shown|contradicted|deferred|tested)\b)"
    # A verdict said of a label with no verb: "with H1 supported and H2 and H4 not shown".
    r"|(?<![\w-])[A-Z]+\d+[a-z]?\s+(?i:(?:not\s+)?(?:supported|shown|contradicted|deferred))\b",
)


#: Where one clause of a sentence ends and another begins.
TYPED_VERDICT_CLAUSE = re.compile(r"[;:]|\b(?:while|whereas|but)\b", re.I)


#: Words that give a comparison a direction: "higher … than", "improved", "exceeded".
DIRECTION = re.compile(
    r"\b(?:higher|lower|greater|smaller|larger|better|worse)\b(?:\s+\S+){0,4}?\s+than\b"
    r"|\b(?:improv|increas|decreas|outperform|exceed|reduc)\w*\b"
    # a comparative said of a result without "than" (an outside review of I05 v3: "ROC AUC was
    # lower with balanced class weights" of a difference of -0.001, [-0.006, 0.004])
    r"|\b(?:was|were|is|are|remained)\s+(?:slightly\s+|somewhat\s+|marginally\s+)?"
    r"(?:higher|lower|greater|smaller|larger|better|worse)\b",
    re.I,
)
#: Words before a direction that deny or ask it ("did not improve", "whether it improved").
DENIED = re.compile(r"\b(?:not|no|never|whether|if|nor)\b", re.I)
#: A sign said of an estimate in words ("remained positive", "was above zero").
SIGNED = re.compile(
    r"\b(?:remained|was|were|stayed|stays|is|are)\s+(?:positive|negative|above\s+zero|below\s+zero)\b",
    re.I,
)


def _directed(text: str) -> re.Match[str] | None:
    """The words that give a comparison a direction, when nothing before them denies it."""
    bare = TOKEN.sub("X", text)
    for found in (DIRECTION.search(bare), SIGNED.search(bare)):
        if found and not DENIED.search(" ".join(bare[: found.start()].split()[-6:])):
            return found
    return None


def direction_problems(text: str, ledger: dict[str, Entry]) -> list[str]:
    """An estimate whose interval includes 0 shows no clear direction: the clause that prints it
    says "no clear difference" with the interval, never which way it went. Clause by clause, so
    a sentence may still give the direction of another estimate whose interval excludes 0."""
    out = []
    for clause in re.split(r";|\.\s", text):
        open_ = []
        for key, _ in token_keys(clause):
            base = key.removesuffix(".ci")
            entry = ledger.get(f"{base}.ci")
            if entry is not None and isinstance(entry.value, tuple):
                lo, hi = entry.value
                if lo < 0 < hi and base not in open_:
                    open_.append(base)
        if not open_:
            continue
        found = _directed(clause)
        if found:
            out.append(
                f"“{found[0]}”: the interval of {', '.join(open_)} includes 0, so it shows no "
                "clear direction; write “no clear difference” with the interval"
            )
    return out


#: A comparison label that names its two sides: "GB-CW − GB-C" (target minus control).
SIDES = re.compile(r"^(\S+) − (\S+)$")
LOWER_WORDS = {"lower", "less", "smaller", "fewer"}
HIGHER_WORDS = {"higher", "more", "greater", "larger"}


#: Words that set a bound on how large an effect could be ("an upper bound on the benefit", "an
#: upper benchmark", "the most a perfect input could bring", "at most what … could provide", "the
#: benefit of a perfect forecast", "the best case").
BOUND_CLAIM = re.compile(
    r"\b(?:upper|lower)[- ](?:bounds?|benchmarks?|limits?|ceilings?)\b|\bat most what\b|"
    r"\bthe most (?:that )?(?:a|an|any)\b[^.;]{0,40}?\b(?:could|can|would|might)\b|"
    r"\bceiling (?:on|for)\b|\bbest[- ]case\b|"
    r"\b(?:maximum|largest possible|greatest possible) (?:benefit|gain|improvement|reduction)\b|"
    r"\bperfect (?:forecasts?|information|knowledge|foresight|inputs?)\b",
    re.I,
)
#: A sentence that says a bound is the authors' reasoning, an assumption they state, not a
#: result: "we treat … as an upper bound", "assuming …". The paper never speaks of "the record",
#: the writer's input, so the reasoning is the authors' own.
RECORD_REASONING = re.compile(
    r"\bwe (?:treat|regard|take|read|judge|consider)\b|\bassum\w*\b",
    re.I,
)


#: A figure or table named by a typed number ("Figure 3"), not by its mark.
TYPED_EXHIBIT = re.compile(r"\b(?:figures?|figs?\.|tables?)\s+\d+\b", re.I)


def analysis_ids(pkg) -> set[str]:
    """The ids of the study's analyses and of their comparisons ("A1", "A3-week"), apart from
    those that also name a model or a hypothesis, which the paper defines for its reader."""
    spec = pkg.protocol.specification
    ids = {a.analysis_id for a in spec.analyses} | {
        c.comparison_id for c in pkg.results.comparisons
    }
    ids |= {a.analysis_id for a in pkg.results.added_analyses}
    named = {t.treatment_id for t in spec.treatments} | {h.hypothesis_id for h in spec.hypotheses}
    return ids - named


def analysis_id_problems(text: str, ids: set[str]) -> list[str]:
    """Outside Methods a result is named by what it compares, as its ledger label says ("the
    B − A difference", "the week-level check of it"), never by its analysis id: Methods
    introduces the ids, and a reader of the other sections does not keep them in mind."""
    bare = TOKEN.sub(" ", text)
    used = sorted(x for x in ids if re.search(rf"(?<![\w-]){re.escape(x)}(?![\w-])", bare))
    return [
        f"“{x}” is an analysis id: outside Methods name the result by what it compares (“the "
        "B − A difference”, “the week-level check of it”)"
        for x in used
    ]


def introduced_hypotheses(pkg) -> set[str]:
    """The hypotheses whose label the Methods introduce: code's Methods tie every hypothesis of
    the protocol to what it says ("H1 states that …"), the ones it put off too, with why, so
    every section may call each by its label."""
    return {h.hypothesis_id for h in pkg.protocol.specification.hypotheses} | {
        f.family_id for f in pkg.families
    }


#: A hypothesis's label as a reader meets it ("H3"), not part of a longer name ("GB-H3").
HYPOTHESIS_LABEL = re.compile(rf"(?<![\w-]){HYPOTHESIS}(?![\w-])")


def hypothesis_label_problems(text: str, labels: set[str]) -> list[str]:
    """A hypothesis is called by a label the Methods introduced: a label the protocol does not
    hold names nothing a reader was told of. ``labels``: the labels introduced; a verdict mark,
    which names its hypothesis for code, is not a label the reader reads."""
    bare = TOKEN.sub(" ", text)
    used = sorted({m[0] for m in HYPOTHESIS_LABEL.finditer(bare)} - set(labels))
    return [
        f"“{x}” is no hypothesis of the protocol, whose hypotheses the Methods introduce: call a "
        "hypothesis by its own label"
        for x in used
    ]


def bound_claim_problems(text: str) -> list[str]:
    """A bound on an effect that no analysis estimated (how much an input could at most bring)
    is reasoning, not a result: the paper says it as the record's, or says what the results
    support, never as a finding. An interval's bounds, which its mark prints, are results."""
    out = []
    for sentence in style.split_sentences(text):
        found = BOUND_CLAIM.search(TOKEN.sub(" ", sentence))
        if not found or RECORD_REASONING.search(sentence):
            continue
        if any(k.endswith(".ci") for k, _ in token_keys(sentence)) or "interval" in sentence:
            continue
        out.append(
            f"“{found[0]}” sets a bound on an effect that no analysis estimated: say it as the "
            "authors' reasoning (“we treat … as an upper bound on …, assuming …”), or say only "
            "what the results "
            "support (the measured difference may overstate what the untested case would bring)"
        )
    return out


#: Words that say a thing as possible, or as what the data cannot tell, never as found.
POSSIBLE = re.compile(
    r"\b(?:may|might|could|possibly|perhaps|potentially|whether|suggests?|suggesting|"
    r"cannot\s+(?:be\s+)?(?:tell|told|say|said|known|determined|established|shown))\b",
    re.I,
)
#: How many of a reading's own words make a sentence say it.
READING_WORDS = 3
#: Where a sentence's clauses part: a comma alone does not ("some flags may have, in effect,
#: come after …" is one clause).
CLAUSES = re.compile(r"[;:]|\b(?:because|since|so|but|although|though|while|whereas)\b", re.I)


#: How a reading said as found is named: code finds it by its words, and a sentence written free
#: is held to it by the reader who checks each sentence against the record (``free_read``).
READ_AS_FOUND = "says as found what flag"


def free_read(problems: list[str], paragraph: DraftParagraph) -> list[str]:
    """``problems`` of a sentence of ``paragraph`` without a reading said as found when the
    paragraph is written free: whether a clause says the reading or says what the data cannot
    tell is a matter of reading, which the reader who judges each free sentence against the
    record decides, and a sentence it refuses stands only on the researcher's ruling."""
    if not free_paragraph(paragraph.paragraph_id):
        return problems
    return [p for p in problems if READ_AS_FOUND not in p]


def records_told(s: Any) -> set[str]:
    """The records a statement is about, by id: its hypothesis, its analyses, the values it rests
    on and the flag or deviation its duty names ("flag-L2a")."""
    duties = getattr(s, "obligations", None) or []
    told = {getattr(s, "hypothesis_id", None) or "", *s.keys}
    told |= set(getattr(s, "analysis_ids", None) or [])
    return told | {o.partition("-")[2] for o in duties}


def reading_problems(text: str, pkg, studies: set[str] | None = None) -> list[str]:
    """What a flag reads into a measurement is a reading, not a result: the record measured one
    thing ("sat no first-semester evaluation") and the flag infers another from it ("the student
    stopped attending"), which no analysis observed. A sentence says the reading as a
    possibility, or says what the data cannot tell, never as found. ``studies``: the studies the
    text is about, whose flags alone it is held to: what a flag reads into COIL's margin says
    nothing of a sentence on German Credit."""
    of = {f.flag_id: study_of(f) for f in pkg.results.flags} if studies else {}

    def roots(words: set[str]) -> set[str]:
        # A word's first five letters: "attendance" says what "attend" says.
        return {w[:5] for w in words}

    out = []
    for fid, (seen, read) in flag_readings(pkg).items():
        if studies and of.get(fid) not in studies:
            continue
        # The reading's own claim is the part the flag says only as possible ("some flags may
        # come after …"); a part that says what the data cannot tell ("the data has no date to
        # tell") is what a sentence may say as it stands.
        parts = [c for c in re.split(r"[;:]", read) if c.strip()]
        claimed = [c for c in parts if POSSIBLE.search(c)] or parts
        untold = roots(own_words(" ".join(c for c in parts if c not in claimed)))
        # The hedge of the reading is how it is said, not what it says.
        words = (
            roots(own_words(POSSIBLE.sub(" ", " ".join(claimed)))) - roots(own_words(seen)) - untold
        )
        if len(words) < 2:
            continue
        need = min(READING_WORDS, len(words))
        for sentence in style.split_sentences(text):
            bare = TOKEN.sub(" ", sentence)
            if len(words & roots(style.stems(bare))) < need:
                continue
            # The hedge belongs to the clause that says the reading ("this may mean that …"): a
            # "whether" in another clause hedges another claim.
            clauses = [c for c in CLAUSES.split(bare) if c.strip()]
            said = max(clauses, key=lambda c: len(words & roots(style.stems(c))))
            # A reading is said in one clause: words of it spread over clauses that each say
            # something else ("the records do not date when …, so they cannot show …") say none.
            if len(words & roots(style.stems(said))) < need:
                continue
            # A clause that says what the reading says the data cannot tell ("the records do
            # not date when …") says the reading's own limit.
            # Stems of one word may differ by an ending ("date", "dat" of "dates").
            if any(
                a.startswith(b) or b.startswith(a)
                for a in untold
                for b in roots(style.stems(said))
                if min(len(a), len(b)) >= 3
            ):
                continue
            if not POSSIBLE.search(said):
                out.append(
                    f"it {READ_AS_FOUND} {fid} only reads into a measurement (“{read}”): "
                    f"what was measured is “{seen}”, and nothing observed the rest; say the "
                    "reading as a possibility (“…, so some … may …”), or say that the data cannot "
                    "tell it"
                )
                break
    return out


#: A use set on the condition that the result holds where the study did not test it ("if the
#: gain holds on later data", "worth testing on later data before it is relied on").
_LATER = r"\b(?:later|new|future|subsequent|prospective|unseen)\b"
_TESTED = r"\b(?:test\w*|validat\w*|confirm\w*|check\w*)\b"
LATER_CONDITION = re.compile(
    rf"\b(?:if|provided|once|until|unless|before)\b[^.;]*{_LATER}|{_LATER}[^.;]*{_TESTED}|"
    rf"{_TESTED}[^.;]*{_LATER}",
    re.I,
)
#: The limit that says the test sets were not later than the training sets.
TIME_SPLIT = "LIM-time-split"


def untested_use_problems(text: str, statements: dict) -> list[str]:
    """An implication proposes a use on data later than the study's (next year's units): when
    its test sets were not later than its training sets, nothing tested that use, so the
    implication states it on that condition, never as what the results support."""
    if TIME_SPLIT not in statements or LATER_CONDITION.search(TOKEN.sub(" ", text)):
        return []
    return [
        "the test sets were not later than the training sets, so nothing tested how the "
        "results hold on later data: state the implication on that condition (“…, if the gain "
        "holds on later data”, or “… is worth testing on later data before it is relied on”)"
    ]


#: A claim verb that hedges the clause it governs ("the results suggest that …").
CLAIM_VERB = re.compile(
    r"\b(?:suggests?|suggested|indicates?|indicated|impl(?:y|ies|ied))\s+(?:that\b)?", re.I
)
#: Where the clause a claim verb governs ends.
CLAUSE_END = re.compile(r"[.;]|,\s+(?:but|while|whereas|although|though|and)\b", re.I)
#: A second hedge in that clause.
MODAL = re.compile(r"\b(?:may|might|could)\b(?!\s+not\b)", re.I)


#: A sentence that says what a term means.
MEANS = r"\s+(?:here\s+)?(?:means|refers to|is defined as|denotes|is)\s+"


def term_as_metric_problems(text: str, frame) -> list[str]:
    """A term the paper argues about is measured by a metric, never the metric itself: "risk
    ranking means recall among the top fifth flagged" (the stored run) makes a ranking a share of
    students, and the claim about the one reads as a claim about the other."""
    metrics = [m.name for m in frame.evidence.pkg.protocol.specification.metrics if m.name]
    terms = [t for t in getattr(frame, "key_terms", []) or [] if t]
    bare = style.plain(TOKEN.sub(" ", text))
    out = []
    for t in terms:
        if any(t.lower() == m.lower() for m in metrics):
            continue
        for m in metrics:
            head = re.escape(m.split()[0])
            if re.search(rf"\b{re.escape(t)}{MEANS}(?:the\s+)?{head}\b", bare, re.I):
                out.append(
                    f"“{t}” is said to be {m}: a term is measured by a metric, not the metric; "
                    f"say what it is and that it is measured by {m.lower()} (“…, measured by …”)"
                )
                break
    return out


def stacked_hedge_problems(text: str) -> list[str]:
    """One hedge a clause: the claim verb is the hedge, so the clause it governs says its claim
    flat ("the results suggest that the model lowers …"); "suggest that … may lower" hedges it
    twice and reads weaker than the evidence allows."""
    out = []
    for m in CLAIM_VERB.finditer(TOKEN.sub(" ", text)):
        rest = TOKEN.sub(" ", text)[m.end() :]
        end = CLAUSE_END.search(rest)
        modal = MODAL.search(rest[: end.start() if end else len(rest)])
        if modal:
            out.append(
                f"“{m[0]} … {modal[0]}” hedges one claim twice: the claim verb is its hedge, so "
                f"say what it governs without “{modal[0]}”"
            )
    return out


def sign_agreement_problems(text: str, ledger: dict[str, Entry]) -> list[str]:
    """A sentence that says one side had the lower or the higher value and prints their
    difference says the same thing twice, so the two must agree: with the label "X − Y", "X had
    lower … than Y" goes with a negative difference and "higher" with a positive one (and the
    other way round when Y comes first). A writer told not to say "lower … by" a negative value
    may turn the word instead of the wording."""
    out = []
    for clause in re.split(r";|(?<=[.!?])\s", text):
        for key, _ in token_keys(clause):
            entry = ledger.get(key)
            sides = SIDES.match(entry.label) if entry is not None else None
            if sides is None or not isinstance(entry.value, (int, float)) or entry.value == 0:
                continue
            x, y = (re.escape(s) for s in sides.groups())
            words = "|".join(sorted(LOWER_WORDS | HIGHER_WORDS))
            for first, second, flip in ((x, y, False), (y, x, True)):
                m = re.search(
                    rf"(?<![\w-]){first}(?![\w-])[^;]*?\b({words})\b[^;]*?\bthan\s+(?:the\s+)?"
                    rf"{second}(?![\w-])",
                    clause,
                    re.I,
                )
                if m is None:
                    continue
                lower = m[1].lower() in LOWER_WORDS
                negative = entry.value < 0
                if lower != (negative != flip):
                    right = "lower" if negative != flip else "higher"
                    out.append(
                        f"“{m[0]}”: {{{{{key}}}}} ({entry.label}) is "
                        f"{'negative' if negative else 'positive'}, so the word that says which "
                        f"way it went is “{right}”, not “{m[1]}”"
                    )
                break
    return out


#: A word that says which way a value went, then "by" and the value ("lower MAE … by {{A1}}").
BY_AMOUNT = re.compile(
    r"\b(?:lower|higher|less|more|greater|smaller|larger|fewer|reduc\w*|decreas\w*|"
    r"increas\w*|improv\w*|rais\w*|rose|fell|cut|gain\w*|outperform\w*|exceed\w*)\b"
    r"[^;.{}]{0,80}?\bby\s+(?:[a-z-]+\s+){0,3}\{\{([^}|]+)"
    r"|\b(?:reduction|decrease|increase|improvement|gain|drop|rise|fall|decline|advantage|"
    r"benefit)s?(?:\s+(?:in|over|from|for|of)\s+[^;.{}]{0,40}?)?\s+(?:of|was|were|is|are)\s+"
    r"(?:[a-z-]+\s+){0,3}\{\{([^}|]+)",
    re.I,
)


def signed_by_problems(text: str, ledger: dict[str, Entry]) -> list[str]:
    """A value printed after a word that already says which way it went is its size: "lower …
    by {{A1}}", "lower … by an estimated {{A1}}", "a reduction of {{A1}}" or "the advantage
    was {{A1}}" with A1 negative (an
    estimate is target minus control) reads "lower by −12.973", which says higher. The sentence
    gives the signed value as what it is, a difference."""
    out = []
    for m in BY_AMOUNT.finditer(text):
        key = m[1] or m[2]
        entry = ledger.get(key)
        if entry is None or isinstance(entry.value, (str, tuple)):
            continue
        if isinstance(entry.value, (int, float)) and entry.value < 0:
            out.append(
                f"“{m[0].split()[0]} … {{{{{key}}}}}”: {{{{{key}}}}} is negative "
                f"({entry.label}), so the direction word and the sign say it twice and read as "
                f"the opposite; say the direction in words and give the value as the difference "
                f"it is (“… had the lower …, a difference of {{{{{key}}}}} ({entry.label})”)"
            )
    return out


#: How a sentence says that a comparison it carries shows no direction, or an equivalence.
TOLD_APART = re.compile(
    r"\bno clear difference\b|\binclud\w*\s+(?:0|zero)\b|\bequivalen(?:t|ce)\b|"
    r"\bwithin\s+(?:the|its|a)\s+(?:[\w-]+\s+){0,3}margin\b",
    re.I,
)


def carried_direction_problems(
    text: str, carried: list[Statement], ledger: dict[str, Entry]
) -> list[str]:
    """The same rule for an estimate a sentence names in words, through the statements it
    carries, without printing it: a sentence that says the course-level check of a comparison
    "remained positive" gives that comparison a direction its interval does not show."""
    printed = {k.removesuffix(".ci") for k, _ in token_keys(text)}
    open_ = []
    for st in carried:
        for key in st.keys:
            base = key.removesuffix(".ci")
            entry = ledger.get(f"{base}.ci")
            if (
                base not in printed
                and entry is not None
                and isinstance(entry.value, tuple)
                and entry.value[0] < 0 < entry.value[1]
                and base not in open_
            ):
                open_.append(base)
    # A sentence that also says which one shows no clear difference has told them apart; so has
    # one that says which the record reads as equivalent, a word it may use of nothing else
    # (``craft.sameness_claimed``). COIL run 52a0fa62: "… a worse Brier score than …, while ROC
    # AUC remained practically equivalent" went back twice.
    told = TOLD_APART.search(text)
    found = _directed(text) if open_ and not told else None
    if found is None:
        return []
    return [
        f"“{found[0]}”: it carries {', '.join(open_)}, whose interval includes 0, so that "
        "comparison shows no clear direction; say which comparison has which result, and "
        "write “no clear difference” for this one"
    ]


#: Where one clause of a verdict ends and another begins.
VERDICT_CLAUSE = re.compile(r";|,\s*(?:while|whereas|but)\b", re.I)


def foreign_verdict_problems(text: str, frame: Frame) -> list[str]:
    """A sentence that prints a comparison's values never names, in one verdict, a hypothesis
    that comparison judges together with one it does not: the reader takes the values to decide
    both ("… {{A3}} (95% interval {{A3.ci}}); H2 and H4 were not shown" makes A3, the GB-E
    against LR-E comparison, decide H2, the admission-grade one). The other hypotheses' verdicts
    may follow in a clause of their own ("…, whereas H2 was not shown")."""
    tests: dict[str, set[str]] = {}
    for j in frame.evidence.judgements:
        for a in j.analysis_ids:
            tests.setdefault(a, set()).add(j.hypothesis_id)
    hypotheses = {h for hs in tests.values() for h in hs}
    out = []
    for sentence in SENTENCE_END.split(text):
        keys = [k for k, _ in token_keys(sentence)]
        shown = {a for k in keys for a in tests if k == a or k.startswith((f"{a}.", f"{a}-"))}
        if not shown:
            continue
        judged = set().union(*(tests[a] for a in shown))
        for clause in VERDICT_CLAUSE.split(sentence):
            if not any(k.endswith(".verdict") for k, _ in token_keys(clause)):
                continue
            named = [
                h for h in hypotheses if re.search(rf"\b{re.escape(h)}\b", TOKEN.sub(" ", clause))
            ]
            foreign = sorted(h for h in named if h not in judged)
            if foreign and any(h in judged for h in named):
                # Two that share a verdict are named together once ("H2 and H3 were …"), so a
                # clause after "whereas" is refused for them: say the way that stands (COIL run
                # 31aa998e: the Results were written twice more between the two rules).
                verdicts = {
                    verdict_word(e.value)
                    for h in {*foreign, *(h for h in named if h in judged)}
                    if (e := frame.ledger.get(f"{h}.verdict")) is not None
                }
                way = (
                    "leave "
                    f"{' and '.join(foreign)} to the sentence that reports the values it is "
                    "judged by"
                    if len(verdicts) == 1
                    else "give its verdict a clause after “whereas” or a sentence of its own "
                    "that says what it compared"
                )
                out.append(
                    f"{', '.join(foreign)}: named in one verdict with "
                    f"{', '.join(sorted(h for h in named if h in judged))} beside the values of "
                    f"{', '.join(sorted(shown))}, which judge {', '.join(sorted(judged))} only; "
                    f"{way}"
                )
    return out


def bracketed_ids(words: str, statements: dict) -> list[str]:
    """Statement ids that stand alone in a bracket: there a short id is a label ("… prospective
    early warning (C1)", v142pf10 Conclusion), never the word of the field it may spell."""
    ids = {k for k, v in statements.items() if v.type != "hypothesis"}
    out: list[str] = []
    for bracket in re.findall(r"\(([^()]*)\)", words):
        parts = [x.strip() for x in re.split(r"[,;]|\band\b", bracket) if x.strip()]
        if parts and all(x in ids for x in parts):
            out += parts
    return out


def statement_id_problems(text: str, statements: dict) -> list[str]:
    """A statement's id typed into the text ("… in later periods (LIM-time-split)", v142pf4
    Limitations): the reader sees a code of the writer's inputs. Ids that read as a word of the
    field (a hypothesis's label, "F1") are left to the reader, as the whole paper's read does."""
    from logos_writing.limit_weighing import printed_ids

    ids = [
        k
        for k, v in statements.items()
        if v.type != "hypothesis" and ("-" in k or len(re.match(r"[A-Za-z]*", k)[0]) >= 2)
    ]
    words = TOKEN.sub(" ", text)
    found = sorted(set(printed_ids(words, ids)) | set(bracketed_ids(words, statements)))
    return (
        [
            f"{', '.join(found)} {'is the id' if len(found) == 1 else 'are ids'} of a statement, "
            "which the reader never sees: say what it says, in words"
        ]
        if found
        else []
    )


#: A verdict said of a question ("whether the gain was larger … were both {{H2.verdict}}").
WHETHER_SUBJECT = re.compile(
    rf"\bwhether\b(?:(?!\b{HYPOTHESIS}\b)[^;.!?])*?\{{\{{({HYPOTHESIS})\.verdict\}}\}}", re.I
)


def whether_verdict_problems(text: str) -> list[str]:
    """A verdict mark is said of its hypothesis by its label, not of a "whether" clause: a
    question is not supported or not shown (v142pf3 Introduction: "whether this gain was larger …
    and whether gradient boosting … had higher recall … were both not shown")."""
    return [
        f"{{{{{m[1]}.verdict}}}} is said of a question (“whether …”): say it of the hypothesis "
        f"by its label (“{m[1]} was {{{{{m[1]}.verdict}}}}”), or say what the test found"
        for m in WHETHER_SUBJECT.finditer(text)
    ]


def shared_verdict_problems(text: str, ledger: dict[str, Entry]) -> list[str]:
    """A verdict mark prints the verdict of its own hypothesis only: a hypothesis named together
    with it ("H2 and H4 were {{H2.verdict}}") is said to have that verdict, which is wrong when
    its own differs. Hypotheses whose verdicts agree, as they are said of a hypothesis, may
    share one mark."""
    verdicts = {
        k.removesuffix(".verdict"): str(e.value)
        for k, e in ledger.items()
        if e.kind == "word" and k.endswith(".verdict")
    }
    ids = sorted(verdicts, key=len, reverse=True)
    if not ids:
        return []
    one = "|".join(re.escape(h) for h in ids)
    together = re.compile(
        rf"\b(?:{one})\b(?:\s*,\s*(?:{one})\b)*\s*,?\s*(?:and|or|&)\s+(?:{one})\b"
    )
    out = []
    for sentence in SENTENCE_END.split(text):
        for clause in VERDICT_CLAUSE.split(sentence):
            marks = {
                k.removesuffix(".verdict")
                for k, _ in token_keys(clause)
                if k.endswith(".verdict") and k.removesuffix(".verdict") in verdicts
            }
            if not marks:
                continue
            for group in together.finditer(TOKEN.sub(" ", clause)):
                named = set(re.findall(rf"\b(?:{one})\b", group[0]))
                printed = {
                    word
                    for k, word in verdict_marks(clause, ledger)
                    if k.removesuffix(".verdict") in named
                }
                wrong = sorted(
                    h
                    for h in named - marks
                    if not {verdicts[h], verdict_word(verdicts[h])} & printed
                )
                if wrong and printed:
                    shared = ", ".join(f"{{{{{m}.verdict}}}}" for m in sorted(marks & named))
                    own = f"{wrong[0]} was {{{{{wrong[0]}.verdict}}}}"
                    out.append(
                        f"“{group[0]}” share one verdict mark, {shared}, which prints its own "
                        f"hypothesis's verdict, not that of {', '.join(wrong)}; give each its "
                        f"own (“{own}”)"
                    )
    return out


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
        clause = next(c for c in TYPED_VERDICT_CLAUSE.split(bare) if TYPED_VERDICT.search(c))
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


@functools.cache
def wider(extra: tuple[str, ...] = ()) -> re.Pattern[str]:
    """Words that carry a result past the sample the record holds; ``extra``: the setting nouns
    the record states (``style.setting_nouns``)."""
    where = style.places(extra)
    return re.compile(
        rf"\b(?:generally|in general|universally|in (?:other|all|any) (?:{where})|"
        rf"across (?:{where}))\b",
        re.I,
    )


WIDER = wider()
#: Words that hold such a phrase back: a limit, a doubt or a question.
HELD_BACK = re.compile(r"\b(?:not|may|might|whether|cannot|unknown|untested|remains?)\b", re.I)


def scope_problems(text: str, claims: list[Statement], settings: tuple[str, ...] = ()) -> list[str]:
    """A claim stays within the sample of the record unless its statement says otherwise: "in
    other institutions" or "generally" is said only as a limit or a question. ``settings``: the
    setting nouns the record states, beside the places of every field."""
    found = wider(settings).search(style.plain(text))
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
    r"(?:within|in|among|across)\s+the\s+(?:(?:cited|reviewed|selected|listed)\s+)+"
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


#: A sentence that says only that something is shown somewhere ("The comparison interval is
#: reported (Table 2).", "Both checks are given in {{tab:main}}."): it carries no claim.
ONLY_WHERE = re.compile(
    r"^\s*(?:the|a|an|both|all|each)\b[^.;,]{0,60}?\b(?:is|are)\s+(?:reported|shown|given|listed|"
    r"presented|summari[sz]ed|provided|displayed)\s*(?:in\s+)?\(?\{\{(?:tab|fig):[^}]+\}\}\)?\s*\.?\s*$",
    re.I,
)
#: The verbs that report what a study did or found, in the present tense ("report", "finds").
REPORTING_NOW = re.compile(
    r"^(?:reports?|describes?|finds?|shows?|states?|notes?|evaluates?|argues?|suggests?|"
    r"proposes?|observes?|demonstrates?|compares?|examines?|uses?|appl(?:y|ies)|tests?|"
    r"concludes?|claims?|indicates?|predicts?|models?|trains?|identif(?:y|ies)|highlights?|"
    r"emphasi[sz]es?|presents?|analy[sz]es?|investigates?|assess(?:es)?|measures?)$",
    re.I,
)


#: A sentence's subject named by authors and year: "Smith et al. (2003)", "Lee and Kim (2020)".
NARRATED = re.compile(
    r"\b([A-Z][\w'’-]*(?:[ -][A-Z][\w'’-]*)*)(?:\s+et\s+al\.|\s+and\s+[A-Z][\w'’-]+)?\s+"
    r"\((\d{4})\)"
)


def misnamed_problems(text: str, sources: list[Source]) -> list[str]:
    """A work named as a sentence's subject is named as its source names its authors: a name
    the source does not have ("Andersen" for Andersson, a key run together) points the reader
    at no work in the references, and the bracket that cites it stays beside it."""
    cited = set(cite_keys(text))
    out = []
    for m in NARRATED.finditer(TOKEN.sub(" ", text)):
        year = m[2]
        mine = [s for s in sources if s.key in cited and str(s.year) == year and s.authors]
        if any(_family(s) in m[0] for s in mine):
            continue
        # The works of that year the sentence cites and names nowhere: the ones meant.
        mine = [s for s in mine if _family(s) not in text]
        if not mine:
            continue
        names = ", ".join(f"“{short_authors(s)} ({s.year})”" for s in mine)
        out.append(
            f"“{m[0]}” names no work this sentence cites; name its authors as the source gives "
            f"them: {names}"
        )
    return out


def _family(source: Source) -> str:
    return source.authors[0].split(",")[0].strip()


def attribution_problems(text: str, sources: list[Source]) -> list[str]:
    """A sentence that names a study's authors as its subject gives the year after the names,
    which the printed paper keeps in place of the bracket ("Kaufman et al. (2012) described"),
    and reports what the study did in the past tense: it was done once, and is reported, while
    what is established stands in the present ("Early records predict dropout [@a]")."""
    bare = TOKEN.sub(" ", text)
    out = []
    for s in sources:
        if not s.authors:
            continue
        family = re.escape(s.authors[0].split(",")[0].strip())
        # "(Song et al., 2023 [@song2023])": the mark prints the authors and the year in its
        # bracket, so typed beside it they print twice.
        typed = re.search(
            rf"\b{family}(?:\s+et\s+al\.?|\s+and\s+[A-Z][\w'-]+)?,\s*{s.year}\b", bare
        )
        if s.year and typed:
            out.append(
                f"“{typed[0]}” is typed beside the mark, which prints it: write the mark alone "
                f"([@{s.key}]), or name the authors with the year after them (“"
                f"{typed[0].rsplit(',', 1)[0]} ({s.year})”)"
            )
        for m in re.finditer(
            rf"(?<!and )(?<!& )\b{family}(?:\s+et\s+al\.?|\s+and\s+[A-Z][\w'-]+)?"
            r"(\s+\((\d{4})\))?\s+([A-Za-z]+)\b",
            bare,
        ):
            names = m[0][: m.start(1) - m.start(0)] if m[1] else m[0].rsplit(" ", 1)[0]
            verb = m[3]
            if not REPORTING_NOW.match(verb) and not verb.endswith("ed") and not m[1]:
                continue
            if not m[1]:
                out.append(
                    f"“{names} {verb}”: give the year after the authors (“{names} "
                    f"({s.year or 'n.d.'})”), so the paper cites them once"
                )
            if REPORTING_NOW.match(verb):
                out.append(
                    f"“{verb}”: what a study did or found is reported in the past tense "
                    f"(“{names} ({s.year or 'n.d.'}) reported”); the present is for what is "
                    "established"
                )
    return list(dict.fromkeys(out))


def reviewed_keys(frame: Frame) -> list[str]:
    """The prior studies a gap is open among: those of the hypothesis stage's gaps the paper's
    gaps are worded from, which showed that gap; without such gaps, every study the literature
    cards come from."""
    keys = [s.key for s in frame.sources if s.card_id]
    named = {g for s in frame.statements.values() if s.type == "gap" for g in s.from_gaps}
    rooted = {k for g in frame.research_gaps if g.gap_id in named for k in g.keys}
    return [k for k in keys if k in rooted] or keys


def gap_cite_problems(
    where: str, statements: list[str], cited: set[str], frame: Frame
) -> list[str]:
    """A gap is open among the studies the paper reviewed, and says how many: by the sentence
    that states it, the section has cited each of them (the paragraph on prior studies before
    it does), so the reader knows which studies the count means. ``cited``: the sources the
    section cites up to and including this sentence."""
    gaps = [x for x in statements if x in frame.statements and frame.statements[x].type == "gap"]
    studies = reviewed_keys(frame)
    missing = [k for k in studies if k not in cited]
    if not gaps or not frame.cards or not missing:
        return []
    return [
        f"{where}: {gaps[0]} is open {reviewed_scope(len(studies))}; cite each of "
        f"them by this sentence, in it or in the paragraph on prior studies before it, so the "
        f"reader knows which ({missing} missing)"
    ]


def crowded_cite_problems(planned: list[tuple[str, list[str]]], most: int) -> list[str]:
    """A sentence planned to cite more sources than the journal prints in one bracket: the
    writer cites as planned, so the plan is where it is fixed. ``planned``: each sentence's
    place and the sources it is planned to cite; ``most``: the journal's limit."""
    return [
        f"{where}: cites {len(cites)} sources; the journal prints at most {most} in one "
        f"bracket: keep the {most} its point rests on most and let the evidence sentences cite "
        "the rest"
        for where, cites in planned
        if len(cites) > most
    ]


def uncrowded(
    paragraphs: list[ParagraphContract], most: int, frame: Frame
) -> list[ParagraphContract]:
    """A section's plan with each sentence that cites more sources than the journal prints in
    one bracket cut to the ``most`` its point rests on most: those the statements it carries rest
    on, then those its own spans rest on. A source is cut only when a sentence before it in the
    section cites it, so the reader still meets every study a gap is open among, each where the
    point it supports is made; a sentence whose extra sources no sentence before cites keeps
    them, and the plan's score says so."""
    cited: set[str] = set()
    out = []
    for p in paragraphs:
        plans = []
        for plan in p.sentences:
            if len(plan.cites) > most:
                carried = [frame.statements[x] for x in plan.statements if x in frame.statements]
                spans = [*plan.spans, *(x for st in carried for x in st.spans)]

                def weight(key: str, carried=carried, spans=spans) -> tuple[int, int]:
                    return (
                        sum(key in st.sources for st in carried),
                        sum(x.split("#", 1)[0] == key for x in spans),
                    )

                ranked = sorted(plan.cites, key=lambda k: (-weight(k)[0], -weight(k)[1]))
                # The least rested on go first, and only those the reader has met already.
                cut = [k for k in reversed(ranked) if k in cited][: len(plan.cites) - most]
                if cut:
                    plan = plan.model_copy(
                        update={
                            "cites": [k for k in plan.cites if k not in cut],
                            "spans": [x for x in plan.spans if x.split("#", 1)[0] not in cut],
                        }
                    )
            cited |= set(plan.cites)
            plans.append(plan)
        out.append(p.model_copy(update={"sentences": plans}))
    return out


def gap_scope_problems(sentences: list[tuple[str, Sentence]], frame: Frame) -> list[str]:
    """A gap keeps the scope it was approved with: what is not known is not known among the
    studies the paper reviewed, said with their number, never as true of all research. The scope
    is said once where the gaps are stated: a gap is in scope when a sentence of its paragraph,
    its own or one before it, says the scope, so the gaps that follow in that paragraph go on in
    it rather than say it again. ``sentences``: the section's, each with where it is."""
    n = len(reviewed_keys(frame))
    if not frame.cards or n < 1:
        return []
    scope = counted_scope(n)
    scoped: set[str] = set()  # the paragraphs whose scope has been said, up to this sentence
    carried: dict[str, list[str]] = {}
    in_scope: set[str] = set()
    again: list[str] = []
    for where, s in sentences:
        pid = where.rsplit(".s", 1)[0]
        if scope.search(style.plain(s.text)):
            if pid in scoped and not frame.trusted(s):
                again.append(where)
            scoped.add(pid)
        for x in s.statements:
            if x in frame.statements and frame.statements[x].type == "gap" and not frame.trusted(s):
                carried.setdefault(x, []).append(where)
                if pid in scoped:
                    in_scope.add(x)
    return [
        f"{said[0]}: {gap} is said without its scope; say it is open "
        f"{reviewed_scope(n)}, as approved, not of all research: once in the paragraph, in the "
        "first sentence that states a gap, the gaps after it going on in that scope"
        for gap, said in carried.items()
        if gap not in in_scope
    ] + [
        f"{where}: it says the scope of the gaps again ({reviewed_scope(n)}); say it once in the "
        "paragraph, and let this gap go on in it (“Nor do they establish …”)"
        for where in again
    ]


#: What a sentence says is still open, as a gap says it.
STILL_OPEN = re.compile(
    rf"{NOT_KNOWN.pattern}|"
    r"\b(?:leaves?|left|leaving)\s+(?:\w+\s+){0,4}?(?:unresolved|unanswered|open)\b|"
    r"\b(?:remains?|remained|is|are)\s+(?:still\s+)?(?:unresolved|unanswered|unexplored)\b|"
    r"\b(?:remains?|remained)\s+(?:an\s+)?open\b|"
    r"\b(?:does|do|did)\s+not\s+(?:resolve|answer|settle|address)\b|"
    r"\b(?:has|have)\s+not\s+been\s+(?:tested|examined|compared|established)\b",
    re.I,
)


def unknown_once_problems(sentences: list[tuple[str, Sentence]], frame: Frame) -> list[str]:
    """The Introduction says what prior studies leave open once for each gap, in the sentence
    that carries it: said anywhere else, it is a gap without its scope, or the gap again. Each
    of several gaps is its own thing left open, so each carrying sentence may say so. A gap may
    still run over two sentences, what the studies found, then what they leave open.
    ``sentences``: the section's, each with where it is."""
    if not frame.cards:
        return []
    gaps = {k for k, s in frame.statements.items() if s.type == "gap"}
    out: list[str] = []
    said: dict[str, str] = {}  # each gap said open, with where
    for where, s in sentences:
        if not where.startswith("introduction-") or frame.trusted(s):
            continue
        if not STILL_OPEN.search(PLACEHOLDER_TEXT.sub("", style.plain(s.text))):
            continue
        carried = sorted(gaps & set(s.statements))
        # A claim of this study that says what its own evidence leaves open (“…, while the
        # evidence does not resolve whether …”) is that claim, not a gap of prior studies: the
        # sentence that carries it says what it says.
        bounded = [
            x
            for x in s.statements
            if x in frame.statements
            and frame.statements[x].type in ("conclusion", "implication")
            and STILL_OPEN.search(style.plain(frame.statements[x].text))
        ]
        if not carried and bounded:
            continue
        if not carried:
            out.append(
                f"{where}: it says what prior studies leave open, but carries no gap: only the "
                f"sentence that carries the gap ({', '.join(sorted(gaps)) or 'none planned'}) "
                "says it, with its scope; say here what the studies found or how they differ"
            )
            continue
        again = [x for x in carried if x in said]
        if again and len(again) == len(carried):
            out.append(
                f"{where}: it says again what {', '.join(again)} said is open at "
                f"{said[again[0]]}; say it once, and here what it costs the reader or what the "
                "studies found"
            )
        for x in carried:
            said.setdefault(x, where)
    return out


def _studies(n: int) -> str:
    return f"{SMALL[n] if n < len(SMALL) else n} {'study' if n == 1 else 'studies'}"


def reviewed_scope(n: int) -> str:
    """The scope a gap is open in: "among the six studies reviewed", "in the one study
    reviewed" (one study is not something to be among)."""
    return f"{'in' if n == 1 else 'among'} the {_studies(n)} reviewed"


def counted_scope(n: int) -> re.Pattern[str]:
    """The number of studies a gap is open among, as a text says it: "five studies reviewed",
    "5 reviewed studies"."""
    word = SMALL[n] if n < len(SMALL) else str(n)
    noun = "study" if n == 1 else "studies"
    return re.compile(rf"\b(?:{word}|{n}) ((?:{noun} reviewed|reviewed {noun})\b)", re.I)


def abstract_scope(text: str, frame: Frame) -> str:
    """The scope of a gap as the abstract says it: among the studies reviewed, with no number.
    In the body the number stands beside the studies it counts; read alone, "The five studies
    reviewed did not report …" gives the reader five as all the paper read, where it cites
    seventeen (COIL run c8ae194c)."""
    n = len(reviewed_keys(frame)) if frame.cards else 0
    return counted_scope(n).sub(r"\1", text) if 0 < n < len(frame.sources) else text


def scoped_gap(text: str, studies: int) -> str:
    """A gap worded with its scope, the number of prior studies the paper read: what is not
    known is not known among those, never in general. A scope the writer worded on its own
    ("within the cited sources") gives way to it, so the gap says its scope once."""
    if REVIEWED.search(text) or studies < 1:
        return text
    text = re.sub(r"\s+", " ", OWN_SCOPE.sub(" ", text)).strip()
    body = re.sub(r"[\s,]*\.?$", "", text[:1].upper() + text[1:])
    return f"{body}, {reviewed_scope(studies)}."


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
    # What each study of several is called, how it was split and what its search chose. A number
    # alone is a constant of the plan and no name: "5" held as a name took the 5 out of "0.005".
    counted: list[str] = []
    for part in pkg.studies:
        names += [part.name, part.title]
        for step in part.preprocessing or [] if isinstance(part.preprocessing, list) else []:
            fitting += [str(v) for v in step.values() if v] if isinstance(step, dict) else []
        if isinstance(part.tuning, dict):
            fitting += [str(v) for v in part.tuning.values() if v]
        if part.split is not None:
            counted += [str(part.split.folds or ""), str(part.split.repeats or "")]
        for searched in (part.tuned or {}).values():
            counted += [
                f"{v:g}" if isinstance(v, (int, float)) else str(v)
                for values in (searched.get("grid") or {}).values()
                for v in values
            ]
            counted += [str(v) for v in (searched.get("chosen") or {}).values()]
    names += fitting
    for env in pkg.provenance.environments:
        names += [str(v) for v in (env.runtime, getattr(env, "hardware", None)) if v]
    for level in {c.ci_level for c in res.comparisons if c.ci_level}:
        pct = level_words(level)
        names += [f"{pct} {w}" for w in ("confidence interval", "interval", "CI")]
    names += [a.interval for a in spec.analyses if a.interval]
    # A limitation in the record's own words ("the smallest difference those rows detect is 0.56
    # standard deviations"): kept whole, its numbers are the record's.
    names += [o.what for o in evidence.obligations if o.kind in RECORD_WORDED]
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
    protocol += [
        f"{v:g}" if isinstance(v, (int, float)) else str(v)
        for t in spec.treatments
        for grid in t.grid.values()
        for v in grid
    ]
    for a in spec.analyses:
        protocol += [a.estimand, a.comparison, a.method, a.multiplicity or "", a.failure_policy]
        protocol += [a.interval or ""]  # the interval's level ("95% percentile interval")
        if a.decision is not None:
            protocol += [str(a.decision.null_value), str(a.decision.min_effect or "")]
    randomization = pkg.design.randomization
    protocol += [randomization.method, *{s.method for s in randomization.splits}]
    protocol += [str(seed) for seed in randomization.seeds]
    protocol += [level for f in spec.factors for level in f.levels]
    # a package need not state a data version, licence or citation (the contract allows none)
    protocol += [x for d in pkg.provenance.data for x in (d.version, d.license, d.citation) if x]
    protocol += fitting + counted
    # The checks of the analyses, each with the assumption and the threshold the plan set
    # before the results ("every column's VIF below 10"): the record's own words.
    checked = [c.assumption for c in res.checks if getattr(c, "assumption", "")]
    protocol += checked
    names += checked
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
    if pkg.studies:
        add(["studies", "benchmarks", "sets", "datasets", "plans"], len(pkg.studies))
        add(["hypotheses", "families"], len(pkg.families))
        for f in pkg.families:
            add(["studies", "benchmarks", "sets", "datasets"], len(f.members))
        for part in pkg.studies:
            add(["hypotheses"], len(part.hypothesis_ids))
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
#: The record's word for the rows kept apart, never in a mark's key; before a noun it is a modifier.
SEALED = re.compile(
    r"(?<![\w{.-])[Ss]ealed(?![\w}-]|\.\w)"
    r"(?= (rows?|data|trips|records|sample|subset|part|block|set|split|test|estimate|result|"
    r"comparison|analysis|outcomes?|card|observed)\b)?"
)
#: An interval named as a confidence interval, in a paper whose label is "interval".
CI_LABEL = re.compile(r"\bCIs?\b|\b[Cc]onfidence intervals?\b")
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


@functools.lru_cache(maxsize=20_000)  # one paper's sentences are read thousands of times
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
        said = {word for _, word in verdict_marks(sentence, ledger)}
        if not said:
            continue  # no verdict mark: the sentence names no hypothesis by its verdict
        bare = TOKEN.sub(" ", sentence)
        out |= {
            f"{h}.verdict"
            for h, v in verdicts.items()
            if {v, verdict_word(v)} & said and re.search(rf"\b{re.escape(h)}\b", bare)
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


def unmet_words(o: Obligation) -> str:
    """An obligation the text does not meet, with what meets it: the values of which it prints
    one, by their marks. Told only the limit, a writer that had said it at once was sent back 24
    times over nine answers (COIL run 31aa998e, the Limitations: four minutes)."""
    ways = "; and ".join(
        ("one of " if len(group) > 1 else "") + ", ".join(f"{{{{{k}}}}}" for k in group)
        for group in o.requires
    )
    return (
        f"{o.section}: obligation {o.obligation_id} is not met ({o.what}): where the text says "
        f"it, print {ways}"
    )


def code_scales(paper: Paper, frame: Frame) -> dict[str, bool]:
    """The values the sentences code writes print, and whether each as a percentage."""
    return {
        key: form == "pct"
        for _, s in paper.sentences()
        if frame.trusted(s)
        for key, form in token_keys(s.text)
    }


def obligations_to_print(section_id: str, frame: Frame) -> list[Obligation]:
    """The obligations a section meets by printing a value of the record: those whose home it
    is, but the verdicts and what code prints itself."""
    ids = [s.section_id for s in frame.profile.sections]
    return [
        o
        for o in frame.evidence.obligations
        if o.requires
        and o.kind != "verdicts"
        and home(o.section, ids) == section_id
        and not _meets(o, set(), frame.code_printed)
    ]


def values_to_print(section_id: str, frame: Frame) -> list[dict]:
    """What a section has to report with values of the record: each obligation whose home it is,
    in the record's words, with the values of which the text prints one a group."""
    return [
        {
            "what": o.what,
            "print_one_of_each": [[f"{{{{{k}}}}}" for k in group] for group in o.requires],
        }
        for o in obligations_to_print(section_id, frame)
    ]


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
    ids |= {f.family_id for f in pkg.families}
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
    # The data set's own name ("COIL 2000") is a proper name: nothing longer stands for it.
    names -= data_names(frame)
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
                "hypothesis that the added inputs lower the error”), and state a "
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


def abstract_opening_problems(abstract: str, frame: Frame) -> list[str]:
    """The abstract opens on the problem the study serves or its context, never on a measure
    (the stored run: "Recall at 20% flagged informs how a … team can rank students"): a reader
    who meets a measure first is told how a thing is counted before what the thing is for."""
    first = (style.split_sentences(abstract) or [""])[0]
    opening = " ".join(style.plain(TOKEN.sub(" ", first)).split()[:MEASURE_OPENING])
    for m in frame.evidence.pkg.protocol.specification.metrics:
        names = [x for x in (m.name, m.metric_id.replace("_", " ")) if x]
        if any(re.search(rf"\b{re.escape(n)}\b", opening, re.I) for n in names):
            return [
                f"abstract: it opens on the measure “{m.name}”: open on the problem the study "
                "serves or its context (who needs to know what, and why), and name the measure "
                "where the results are"
            ]
    return []


#: The words of a sentence's opening.
MEASURE_OPENING = 10


def abstract_deferred_problems(abstract: str, frame: Frame) -> list[str]:
    """What the study did not test is said once in the abstract, in one sentence: a sentence
    for each hypothesis put off (the stored run gave three, "The hypothesis that … was
    deferred.") spends the abstract on what has no result."""
    deferred = {
        h.hypothesis_id
        for h in frame.evidence.pkg.protocol.specification.hypotheses
        if h.status != "planned"
    }
    if len(deferred) < 2:
        return []
    saying = [
        x
        for x in style.split_sentences(abstract)
        if {k.removesuffix(".verdict") for k, _ in token_keys(x)} & deferred
        or re.search(r"\b(?:deferred|put off)\b", style.plain(x), re.I)
    ]
    if len(saying) <= 1:
        return []
    return [
        f"abstract: {len(saying)} sentences say what the study did not test; say it once, in one "
        "sentence (“Three further hypotheses, on …, on … and on …, were deferred.”)"
    ]


def abstract_verdict_problems(abstract: str, frame: Frame) -> list[str]:
    """The abstract reports every hypothesis the conclusion must state: its verdict by its mark,
    or the estimate and the interval of its comparison by theirs. Leaving a failed result out is
    spin; saying it as the numbers code printed is the result itself, which a reader of the
    abstract alone can judge (a reviewer read an abstract of verdict words as a table of
    hypotheses)."""
    stated = stated_verdicts(abstract, frame.ledger)
    printed = {k for k, _ in token_keys(abstract)}
    compared = {j.hypothesis_id: j.comparison_ids for j in frame.evidence.judgements}

    def shown(h: str) -> bool:
        return any(
            c in printed and (f"{c}.ci" in printed or {f"{c}.lo", f"{c}.hi"} <= printed)
            for c in compared.get(h, [])
        )

    missing = [
        group[0]
        for group in required_groups(frame.evidence.judgements, frame.evidence.pkg)
        if not any(f"{h}.verdict" in stated or shown(h) for h in group)
    ]
    if not missing:
        return []
    return [
        f"abstract: states no verdict for {', '.join(missing)}; state each with its mark "
        f"({{{{{missing[0]}.verdict}}}}) or print the estimate and interval of its comparison, "
        "whatever the verdict"
    ]


# ---------- checks ----------
def required_sections(frame: Frame) -> list[str]:
    """The sections the paper must have: those its profile requires, but Related work only when
    the run has literature cards, since without them it has nothing to review."""
    return [
        s.section_id
        for s in frame.profile.sections
        if s.required and (s.section_id != "related_work" or frame.cards)
    ]


def in_their_homes(o: Outline, frame: Frame, frozen: list[str]) -> Outline:
    """The outline with each locked statement in the section it belongs in, and with what Related
    work's comparison stands on (the gap and the objective) given to it: where a rule leaves one
    answer, code gives it. The writer wrote the whole outline again to add two ids it was told to
    add (COIL run 52a0fa62: 34 s). What it cannot place (an unknown id, a figure) is told."""
    needed: dict[str, list[str]] = {}
    for sid, place in out_of_place(o, frame, frozen):
        needed.setdefault(place, []).append(sid)
    if left := comparison_stands_on(o, frame, frozen):
        needed.setdefault("related_work", []).extend(left)
    for sec in o.sections:
        sec.statements = list(dict.fromkeys([*sec.statements, *needed.get(sec.section_id, [])]))
    return o


def out_of_place(o: Outline, frame: Frame, frozen: list[str]) -> list[tuple[str, str]]:
    """Each locked statement its section does not carry, with that section."""
    implied = any(s.type == "implication" for s in frame.statements.values())
    bounds = use_bounds(frame.statements)
    settled = settled_deviations(frame.evidence.pkg)
    out = []
    for sid in frozen:
        st = frame.statements.get(sid)
        if st is None:
            continue
        homes = [h for h in homes_of(sid, st.type, implied, bounds, settled) if o.section(h)]
        if st.type == "background" and any(sid in o.section(h).statements for h in homes):  # type: ignore[union-attr]
            continue  # background on prior studies is carried by the Introduction or Related work
        if homes and sid not in o.section(homes[0]).statements:  # type: ignore[union-attr]
            out.append((sid, homes[0]))
    return out


def comparison_stands_on(o: Outline, frame: Frame, frozen: list[str]) -> list[str]:
    """What Related work's comparison lacks. It positions this study against the work the section
    maps: it says how this study differs and why that matters, which is what the gap says is not
    known and what the objective sets out to do. Without them it can only compare the prior
    studies with each other."""
    given = o.section("related_work")
    if given is None or "comparison" not in given.moves:
        return []
    return [
        k
        for k, st in frame.statements.items()
        if st.type in ("gap", "objective")
        and st.status != "blocked"
        and k in frozen
        and k not in given.statements
    ]


def outline_problems(o: Outline, frame: Frame, frozen: list[str]) -> list[str]:
    """``frozen``: the statements the paper must carry (the locked claims and their context)."""
    problems: list[str] = []
    order = [s.section_id for s in frame.profile.sections]
    ids = [s.section_id for s in o.sections]
    unknown = [s for s in ids if s not in order]
    if unknown:
        problems.append(f"unknown section ids {unknown}; use only {order}")
    missing = [x for x in required_sections(frame) if x not in ids]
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
    problems += [
        f"{sid} ({frame.statements[sid].type}) belongs in {place}"
        for sid, place in out_of_place(o, frame, frozen)
    ]
    related = next((s for s in frame.profile.sections if s.section_id == "related_work"), None)
    if related is not None and related.required and frame.cards:
        given = o.section("related_work")
        carried = [
            x
            for x in (given.statements if given else [])
            if (st := frame.statements.get(x)) is not None and st.type == "background"
        ]
        if not carried:
            problems.append(
                "related_work: the venue's template requires Related work: give it the "
                "background statements on prior studies (BG…), which it maps and sets this study "
                "against; the Introduction states the gap first"
            )
    if missing := comparison_stands_on(o, frame, frozen):
        problems.append(
            f"related_work: its comparison says how this study differs from the work it "
            f"maps: give it {missing} too, which its last paragraph says as what the "
            "studies leave open and what this study does; the Introduction states them first"
        )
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
    placed: set[str] | None = None,
    placement: bool = True,
) -> list[str]:
    """``obligations``: the obligations this section must meet. ``recalls``: claims carried in
    other sections that a summary may restate. ``slots``: the skeleton slot each paragraph
    fills. ``placed``: the moves the section's skeleton has a slot for; a move the outline lists
    for which the record gives the skeleton nothing to place is no paragraph's to make (None:
    the section has no skeleton, and every listed move is made). ``placement``: False for a
    section its writer writes free, dividing its own paragraphs and placing its own citations:
    the plan is held only to what the section must carry (statements, obligations, exhibits,
    keys and sources that exist), not to where a sentence or citation stands, which the
    writer's own checks hold the written text to."""
    # Code leaves each result to the first paragraph that prints it before any rule reads the
    # plan, so the plan the rules pass is the plan kept.
    print_once(sec.section_id, c.paragraphs, frame)
    problems: list[str] = []
    seen: set[str] = set()
    carried: set[str] = set()
    met_here: set[str] = set()
    spec = frame.profile.section(sec.section_id)
    allowed = printable(sec.section_id, sec.statements, obligations, frame)
    cited_so_far: set[str] = set()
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
            if not placement:
                continue
            problems += [f"{where}.s{n}: {x}" for x in cited_span_problems(plan, frame)]
            cited_so_far |= set(plan.cites)
            problems += gap_cite_problems(f"{where}.s{n}", plan.statements, cited_so_far, frame)
            marks = " ".join(f"{{{{{k}}}}}" for k in plan.keys)
            problems += [f"{where}.s{n}: {x}" for x in pointer_problems(marks, frame.shown)]
            problems += recap_problems(f"{where}.s{n}", sec.section_id, plan.keys, allowed, frame)
            if plan.role == "comparison" and plan.cites and not this_side(plan, frame):
                problems.append(
                    f"{where}.s{n}: a comparison sentence sets a prior study beside this one, and "
                    "each side rests on its own premise: the source's on its sentences (spans), "
                    "this study's on a statement the sentence carries (the locked comparison "
                    "CMP… the slot gives, else the finding or claim it is set beside)"
                )
            # A limit of the record is evidence of its threat: a fact the record states ("the
            # students still enrolled were excluded"), whatever value it prints.
            states_limit = sec.section_id == "limitations" and any(
                getattr(frame.statements.get(x), "type", None) == "limitation"
                for x in plan.statements
            )
            if plan.role == "evidence" and not plan.keys and not plan.cites and not states_limit:
                problems.append(
                    f"{where}.s{n}: an evidence sentence shows its evidence (The Craft of "
                    "Research, 9.2): a value of the record, the table or figure it is in, or a "
                    "source; one with none is a reason: give it the role topic, summary or "
                    "qualification"
                )
        carried |= set(p.statements)
        listed = {o for q in c.paragraphs for o in q.obligations}
        # An obligation no paragraph lists is met by the first that carries the statement code
        # made for it (the flag's limit, said where it bounds the implication), which then prints
        # what it requires.
        owned = [
            o
            for x in p.statements
            for o in getattr(frame.statements.get(x), "obligations", [])
            if o in obligations
            and o not in listed
            and o not in met_here  # an earlier paragraph carrying it took it
        ]
        for o in dict.fromkeys([*p.obligations, *owned]):
            ob = frame.obligations.get(o)
            if ob is None:
                problems.append(f"{where}: {o} is not an obligation id")
                continue
            met_here.add(o)
            for group in ob.requires if placement else []:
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
    unmade = [m for m in sec.moves if m not in made and (placed is None or m in placed)]
    if unmade:
        problems.append(
            f"moves {unmade} are made by no paragraph that can be written without facts the "
            "record lacks; what the study record states (data, design, models, analyses, "
            "software) and the statements given are evidence"
        )
    unmet = [o for o in obligations if o not in met_here]
    if unmet:
        problems.append(f"obligations of this section no paragraph meets: {unmet}")
    if not placement:
        return problems + [
            f"no paragraph names {ex}: put {ex} in the keys of the sentence that points to it"
            for ex in sec.exhibits
            if ex not in {k for p in c.paragraphs for k in p.keys}
        ]
    problems += contract_said_once_problems(sec.section_id, c.paragraphs, frame)
    problems += grouped_verdict_problems(c.paragraphs, frame)
    problems += role_count_problems(
        sec.section_id, [plan.role for p in c.paragraphs for plan in p.sentences], frame
    )
    if frame.story is not None:
        problems += story_contract_problems(
            sec.section_id,
            c.paragraphs,
            frame.story,
            {k: v.type for k, v in frame.statements.items()},
        )
    problems += shape_problems(sec.section_id, c.paragraphs, frame)
    problems += arc_problems(sec.section_id, c.paragraphs, frame, slots)
    named = {k for p in c.paragraphs for k in p.keys}
    for ex in sec.exhibits:
        if ex not in named:
            problems.append(
                f"no paragraph names {ex}: put {ex} in the keys of the sentence that points to it"
            )
    return problems


#: The statements that say this study's side of a comparison with prior work.
THIS_SIDE = ("comparison", "finding", "conclusion", "implication")


def this_side(plan: SentencePlan, frame: Frame) -> list[str]:
    """The statements of this study a planned comparison sentence carries."""
    return [x for x in plan.statements if getattr(frame.statements.get(x), "type", "") in THIS_SIDE]


def main_point_homes(section_id: str, first: bool, last: bool) -> int:
    """How many sentences of a paragraph may carry the main point: one where the story places
    it (the end of the Introduction, the opening of the Discussion, the end of the Conclusion,
    and the closing of the Limitations, which says what of it still stands), none elsewhere.
    ``first``, ``last``: the paragraph is its section's first, its last."""
    if section_id in ("introduction", "conclusion"):
        return 1
    if section_id == "discussion":
        return 1 if first else 0
    if section_id == "limitations":
        return 1 if last else 0
    return 0


def shared_spans(statements: dict[str, Statement]) -> list[dict[str, Any]]:
    """The source sentences that more than one of ``statements`` rests on, each with those
    statements: a source sentence is the evidence of one sentence of a section, so only one of
    them can be carried as evidence or in a comparison, and the others are carried by a sentence
    that refers back. The planner is given this; the plan is checked against the same spans."""
    by_span: dict[str, list[str]] = {}
    for sid, st in statements.items():
        for span in st.spans:
            by_span.setdefault(span, []).append(sid)
    return [
        {"source_sentence": span, "statements": sorted(ids)}
        for span, ids in sorted(by_span.items())
        if len(ids) > 1
    ]


def shared_values(statements: dict[str, Statement]) -> list[dict[str, Any]]:
    """The results that more than one of ``statements`` carries, each with those statements: a
    result is printed in one paragraph of a section, so the paragraph of one of them prints it
    and the others name it in words. The planner is given this before it plans."""
    by_result: dict[str, list[str]] = {}
    for sid, st in statements.items():
        for result in dict.fromkeys(_result(k) for k in st.keys):
            if not result.startswith(("fig:", "tab:")) and not result.endswith(".verdict"):
                by_result.setdefault(result, []).append(sid)
    return [
        {"result": result, "statements": sorted(ids)}
        for result, ids in sorted(by_result.items())
        if len(ids) > 1
    ]


def main_point_places(section_id: str, frame: Frame) -> dict[str, Any] | None:
    """Where the plan of a section may carry the main point, as the planner is told it: the
    statement, and how many sentences may list it, by paragraph (what
    ``main_point_plan_problems`` checks). None before the story names a main point."""
    message = frame.story.message if frame.story else None
    if not message:
        return None
    if section_id in ("introduction", "conclusion"):
        return {"statement": message, "sentences_in_the_section": 1}
    return {
        "statement": message,
        "sentences_in_the_first_paragraph": main_point_homes(section_id, True, False),
        "sentences_in_the_last_paragraph": main_point_homes(section_id, False, True),
        "sentences_in_any_other_paragraph": main_point_homes(section_id, False, False),
    }


def main_point_plan_problems(
    section_id: str, p: ParagraphContract, paragraphs: list[ParagraphContract], frame: Frame
) -> list[str]:
    """The plan says the main point only where the story places it, once there (v128 said it
    seven times: the Discussion's answer, the close of its first reason and its comparison, and
    every Limitations paragraph)."""
    message = frame.story.message if frame.story else None
    if not message:
        return []
    carrying = [n for n, x in enumerate(p.sentences, start=1) if message in x.statements]
    if not carrying:
        return []
    at = next(i for i, q in enumerate(paragraphs) if q is p)
    if section_id in ("introduction", "conclusion"):
        before = sum(message in x.statements for q in paragraphs[:at] for x in q.sentences)
        extra = carrying[max(0, 1 - before) :]
    else:
        extra = carrying[main_point_homes(section_id, at == 0, at == len(paragraphs) - 1) :]
    if not extra:
        return []
    return [
        f"paragraph {p.paragraph_id}.s{extra[0]}: carries the main point {message}, which the "
        "paper says only at the end of the Introduction, the opening of the Discussion, the end "
        "of the Conclusion and the closing of the Limitations, once in each: say what this "
        "sentence adds, or leave it out"
    ]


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
        out += main_point_plan_problems(section_id, p, paragraphs, frame)
        if section_id == "results" and findings and not set(findings) & opens:
            out.append(
                f"{where}: open with the finding it reports ({findings[0]}), then the numbers"
            )
        if section_id == "limitations":
            # Only the section's last paragraph closes on what of the claim still stands: one
            # sentence for every threat before it. A closing in each paragraph said the main
            # point once a paragraph (v128: three times in the Limitations alone); each other
            # paragraph ends on what its own threat bounds, in the threat's sentences.
            ends = p is paragraphs[-1]
            claimed = [
                (n, x)
                for n, sent in enumerate(p.sentences, start=1)
                for x in sent.statements
                if x in frame.statements
                and frame.statements[x].type in ("finding", "conclusion", "implication")
            ]
            claims = [x for n, x in claimed if n == len(p.sentences)]
            if ends and not claims:
                held = [x for x, s in frame.statements.items() if s.type == "conclusion"]
                out.append(
                    f"{where}: end with the sentence that says what of the claim the limits bear "
                    "on still stands (role qualification, carrying that claim"
                    + (f": one of {', '.join(held)}" if held else "")
                    + "); a limitation there states the threat again"
                )
            if not ends and claimed:
                n, x = claimed[0]
                out.append(
                    f"{where}.s{n}: carries the claim {x}, but only the section's last paragraph "
                    "says what of the claim still stands, once for every threat: end this "
                    "paragraph on what its own threat bounds, in the threat's sentences"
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
                        f"{', '.join(other)}, a limitation of its own: give it a sentence of its "
                        "own before it (role evidence) when it is the same threat, or a "
                        "paragraph of its own"
                    )
            # One limit a sentence, with what it bounds: the stored run's topic sentence carried
            # four (one site, the excluded students, the split, unexamined groups) and said none
            # of what each bounds. The deferred hypotheses are one limit, stated together.
            for n, x in enumerate(p.sentences, start=1):
                limits = [
                    s
                    for s in x.statements
                    if s in frame.statements
                    and frame.statements[s].type == "limitation"
                    and not frame.statements[s].hypothesis_id
                ]
                if len(limits) > LIMITS_A_SENTENCE:
                    out.append(
                        f"{where}.s{n}: it carries {len(limits)} limits ({', '.join(limits)}): a "
                        f"sentence states at most {LIMITS_A_SENTENCE} and what each bounds; open "
                        "the paragraph on the threat they share and give each other limit a "
                        "sentence of its own (role evidence)"
                    )
    return out


#: How many limits one sentence of the Limitations states.
LIMITS_A_SENTENCE = 2


#: What a sentence that only sets the stage carries (Schimel, 11.2): the issue, what is not
#: known, the question and what the study set out to test; never an argument of its own.
STAGE_TYPES = ("background", "gap", "question", "objective", "hypothesis")
#: Sentences that set the stage whatever they carry.
STAGE_ROLES = ("launch", "transition", "definition", "method")
#: Sentences that may follow a paragraph's point without moving it: the research it leaves open
#: and the limits it sets.
TRAILING = ("further_research", "qualification")


def argues(role: str, statements: list[str], types: dict[str, str] | None) -> bool:
    """Whether a sentence makes an argument rather than set the stage for one (Schimel, 11.2): a
    paragraph that builds to its point from an argument is LDR, from a stage set is OCAR."""
    if role in STAGE_ROLES:
        return False
    return any((types or {}).get(s) not in STAGE_TYPES for s in statements)


def closing_index(roles: list[str]) -> int:
    """The sentence a paragraph that builds to its point ends on: its last before the research
    it leaves open and the limits it sets."""
    ends = [n for n, r in enumerate(roles) if r not in TRAILING]
    return ends[-1] if ends else len(roles) - 1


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
        roles = [x.role for x in p.sentences]
        carrying = [n for n, x in enumerate(p.sentences) if x.statements]
        if "placeholder" in roles:
            continue
        if not carrying:
            # A paragraph on prior work makes its point in a topic sentence that cites them; one
            # the record cannot fill is said so by its needs.
            if p.single_sentence is None and not p.needs and not p.sentences[0].cites:
                out.append(
                    f"{where}: it makes no point: no sentence states a statement and its topic "
                    "sentence cites no source, so the reader takes nothing from it (Schimel, "
                    "11.2: no point-nowhere paragraphs); give the sentence that makes its point "
                    "the statement it makes"
                )
            continue
        first = carrying[0] == 0
        last = closing_index(roles) in carrying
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
    paragraphs = [with_core(p, by_id.get(p.paragraph_id), frame) for p in d.paragraphs]
    for para in paragraphs:
        problems += paragraph_problems(para, by_id.get(para.paragraph_id), frame)
    sentences = [
        (f"{p.paragraph_id}.s{i}", s) for p in paragraphs for i, s in enumerate(p.sentences, 1)
    ]
    cited: set[str] = set()
    for where, s in sentences:
        cited |= set(cite_keys(s.text))
        if not frame.trusted(s):
            problems += gap_cite_problems(where, s.statements, cited, frame)
    problems += gap_scope_problems(sentences, frame)
    problems += unknown_once_problems(sentences, frame)
    problems += style.repeats(
        [(where, s.text) for where, s in sentences],
        frozenset(where for where, s in sentences if s.origin == "code"),
    )
    problems += alike_opening_problems(paragraphs, frame)
    problems += closing_limit_problems(paragraphs, frame)
    problems += same_opening_problems(sentences, frame)
    problems += back_reference_problems(sentences, frame)
    problems += verdict_list_problems(paragraphs, frame)
    if contracts:
        problems += hypothesis_order_problems(
            contracts[0].paragraph_id.rsplit("-", 1)[0], sentences, frame
        )
        problems += role_count_problems(
            contracts[0].paragraph_id.rsplit("-", 1)[0], [s.role for _, s in sentences], frame
        )
        problems += said_once_problems(
            contracts[0].paragraph_id.rsplit("-", 1)[0], sentences, frame
        )
        problems += abbreviation_problems(
            contracts[0].paragraph_id.rsplit("-", 1)[0], sentences, frame
        )
        problems += written_plan_problems(
            contracts[0].paragraph_id.rsplit("-", 1)[0], sentences, frame
        )
        problems += twice_word_for_word_problems(sentences)
        if contracts[0].paragraph_id.startswith("limitations-"):
            problems += closing_again_problems(paragraphs, frame)
        if contracts[0].paragraph_id.startswith("discussion-"):
            problems += comparison_problems(
                [(where, s.role, s.text) for where, s in sentences],
                frame.synthesis,
                frame.atoms,
                frame.card_keys,
            )
            problems += stance_problems(
                [(where, s.statements, s.text) for where, s in sentences if not frame.trusted(s)],
                frame.synthesis,
            )
    return problems


#: How many paragraphs of a section opening with the same words read as a list, not an argument,
#: wherever they stand; two in a row already do.
ALIKE_OPENINGS = 3
#: The words of an opening compared.
OPENING_WORDS = 3


def lone_verdict(text: str, frame: Frame) -> str | None:
    """The verdict a sentence prints when it prints one hypothesis's verdict and no other result:
    "The test of whether … was {{H3.verdict}}, because …". None for any other sentence."""
    keys = [k for k, _ in token_keys(text)]
    verdicts = [k for k in keys if k.endswith(".verdict") and k in frame.ledger]
    values = [
        k
        for k in keys
        if not k.endswith(".verdict") and k in frame.ledger and frame.ledger[k].kind in VALUE_KINDS
    ]
    if len(set(verdicts)) != 1 or values:
        return None
    return dict(verdict_marks(text, frame.ledger)).get(verdicts[0])


def verdict_list_problems(paragraphs: list[DraftParagraph], frame: Frame) -> list[str]:
    """Hypotheses with the same verdict are named together once ("H3, H5 and H6 were
    {{H3.verdict}}"), and a sentence for one of them gives only what it adds: sentences in a row
    of one shape, each printing one hypothesis's verdict, the verdict the one before it printed,
    read as a list, whatever words they open with."""
    out = []
    for p in paragraphs:
        run: list[tuple[int, str]] = []
        for i, s in enumerate(p.sentences, start=1):
            value = lone_verdict(s.text, frame)
            if value is not None and run and run[-1][1] == value:
                run.append((i, value))
                continue
            if len(run) >= 2:
                out.append(_verdict_list(p.paragraph_id, run))
            run = [(i, value)] if value is not None else []
        if len(run) >= 2:
            out.append(_verdict_list(p.paragraph_id, run))
    return out


def _verdict_list(pid: str, run: list[tuple[int, str]]) -> str:
    where = ", ".join(f"s{i}" for i, _ in run)
    return (
        f"{pid}.s{run[-1][0]}: sentences {where} each give one hypothesis the same verdict; name "
        "them together once (“H3, H5 and H6 were {{H3.verdict}}”), and let a sentence for one of "
        "them give only its reason, without its verdict"
    )


#: How many sentences of a section may open with the same words, wherever they stand.
SAME_OPENINGS = 2


def opening_of(text: str) -> str:
    """A sentence's first words as a reader meets them, its marks left out: "" for a sentence
    shorter than that."""
    words = re.findall(r"[a-z0-9%]+", style.plain(TOKEN.sub(" ", text)).lower())
    return " ".join(words[:OPENING_WORDS]) if len(words) >= OPENING_WORDS else ""


def same_opening_problems(sentences: list[tuple[str, Sentence]], frame: Frame) -> list[str]:
    """No more than two sentences of a section open with the same three words, wherever they
    stand ("For recall at 20% flagged …" seven times reads as a list, each claim announced by its
    scope): each opens on its own subject, the scope it shares with the others after it. Code's
    own sentences count, but only a writer's sentence is told to change, the later ones first.
    ``sentences``: the section's sentences in order, each with its locator."""
    by: dict[str, list[tuple[str, Sentence]]] = {}
    for where, s in sentences:
        if opening := opening_of(s.text):
            by.setdefault(opening, []).append((where, s))
    out = []
    for words, said in by.items():
        if len(said) <= SAME_OPENINGS:
            continue
        mine = [where for where, s in said if not frame.trusted(s)]
        excess = len(said) - SAME_OPENINGS
        others = ", ".join(where for where, _ in said)
        out += [
            f"{where}: it opens with “{words}”, as {len(said) - 1} other sentences of its section "
            f"do ({others}); at most {SAME_OPENINGS} open alike: open it on its own subject, with "
            "the words it shares placed later"
            for where in mine[-excess:]
        ]
    return out


def back_reference_problems(sentences: list[tuple[str, Sentence]], frame: Frame) -> list[str]:
    """The paper's first sentence, the abstract's or the first section's, points back to nothing
    ("have also been used", "These …"): the reader has met nothing before it. A later section
    opens after the one before it, which its first sentence may point back to ("These results
    …" after the Results). Within a section, a later sentence that opens its scope on "this" or
    "these" names what the section has named before it. Only a writer's sentence is told.
    ``sentences``: the section's sentences in order, each with its locator."""
    out = []
    said = ""
    first = {"abstract", frame.profile.sections[0].section_id} if frame.profile.sections else set()
    opens_paper = bool(sentences) and sentences[0][0].split("-", 1)[0].split(".", 1)[0] in first
    for where, s in sentences:
        mine = s.origin != "code" and not frame.trusted(s)
        if not said.strip() and not opens_paper:
            said += " " + s.text
            continue
        if mine and (words := craft.back_reference(s.text, said)) is not None:
            out.append(
                f"{where}: “{words}” points back, but the section's first sentence has nothing "
                "before it: open on what the reader needs first, said in full"
                if not said.strip()
                else f"{where}: “{words}” points back to what the section has not named: name "
                "it in full (“In the exploratory month-by-month analysis, …”)"
            )
        said += " " + s.text
    return out


def hypothesis_order_problems(
    section_id: str, sentences: list[tuple[str, Sentence]], frame: Frame
) -> list[str]:
    """A sentence that states a hypothesis gives its label at the first statement ("…, by at
    least five points (H1)"), and a label is used only after the sentence that gave it: the
    reader has met nothing else by that name. The Methods introduce every label ("H1 states
    that …"), so the rule holds in the sections a reader meets before them. ``sentences``: the
    section's, in order."""
    order = [s.section_id for s in frame.profile.sections]
    if "methods" not in order or section_id not in order:
        return []
    if order.index(section_id) >= order.index("methods"):
        return []
    labels = introduced_hypotheses(frame.evidence.pkg)
    known: set[str] = set()
    out = []
    for where, s in sentences:
        used = {m[0] for m in HYPOTHESIS_LABEL.finditer(TOKEN.sub(" ", s.text))} & labels
        stated = [
            x
            for x in s.statements
            if x in labels and x in frame.statements and frame.statements[x].type == "hypothesis"
        ]
        if not frame.trusted(s):
            out += [
                f"{where}: it states {h} without its label: give it where the hypothesis is first "
                f"stated, after what it tests (“… ({h})”), so the reader knows the name later "
                "sentences call it by"
                for h in stated
                if h not in known and h not in used
            ]
            early = sorted(used - known - set(stated))
            if early:
                out.append(
                    f"{where}: it calls {', '.join(early)} by a label no sentence before it has "
                    "given: state the hypothesis with its label first, then call it by it"
                )
        known |= used | set(stated)
    return out


def alike_opening_problems(paragraphs: list[DraftParagraph], frame: Frame) -> list[str]:
    """A section whose paragraphs open with the same words reads as a list, each paragraph
    announced the same way (The Craft of Research, 13.5): each opens on its own subject, what its
    point is about, with a term they share placed later in the sentence."""
    opens: dict[str, list[str]] = {}
    in_order: list[tuple[str, str]] = []
    for p in paragraphs:
        first = p.sentences[0] if p.sentences else None
        if first is None or frame.trusted(first):
            in_order.append((p.paragraph_id, ""))
            continue
        words = re.findall(r"[a-z0-9%]+", style.plain(TOKEN.sub(" ", first.text)).lower())
        opening = " ".join(words[:OPENING_WORDS]) if len(words) >= OPENING_WORDS else ""
        in_order.append((p.paragraph_id, opening))
        if opening:
            opens.setdefault(opening, []).append(p.paragraph_id)
    out = [
        f"{ids[-1]}.s1: paragraphs {', '.join(ids)} all open with “{words}”; open each on its own "
        "subject (the threat, the comparison, the objection), with the term they share later in "
        "the sentence"
        for words, ids in opens.items()
        if len(ids) >= ALIKE_OPENINGS
    ]
    listed = {pid for words, ids in opens.items() if len(ids) >= ALIKE_OPENINGS for pid in ids}
    out += [
        f"{pid}.s1: it opens with “{words}”, as the paragraph before it does; open it on its own "
        "subject (the threat, the comparison, the objection), with the term they share later in "
        "the sentence"
        for (_, before), (pid, words) in zip(in_order, in_order[1:], strict=False)
        if words and words == before and pid not in listed
    ]
    return out


def with_core(
    para: DraftParagraph, contract: ParagraphContract | None, frame: Frame
) -> DraftParagraph:
    """The paragraph with code's core sentences: the sentence a contract plans to report a
    planned result is code's, whatever the writer put there. The writer's sentence that prints
    the result takes it; without one, it stands where the contract plans it."""
    if contract is None:
        return para
    sentences = list(para.sentences)
    for n, plan in enumerate(contract.sentences):
        text = frame.core_of(plan, para.paragraph_id)
        if text is None:
            continue
        if frame.bounds_comparison(plan, para.paragraph_id):
            # How far the source is like this study is code's sentence: it takes the place of
            # the writer's sentence that bounds the same comparison, once, wherever it stands.
            core = Sentence(text=text, role=plan.role, origin="code", check="code")
            bounding = [
                i
                for i, s in enumerate(sentences)
                if bare_of_pointers(s.text) == text
                or (
                    s.origin != "code"
                    and s.role == "qualification"
                    and not s.statements
                    and set(cite_keys(s.text)) == set(plan.cites)
                )
            ]
            if not bounding:
                sentences.insert(min(n, len(sentences)), core)
                continue
            sentences = [
                core if i == bounding[0] else s
                for i, s in enumerate(sentences)
                if i == bounding[0] or i not in bounding
            ]
            continue
        if frame.tests_hypotheses(plan) or frame.leaves_open(plan):
            # What the study tested, and what it left open, is code's one sentence: it takes the
            # place of the writer's sentences that state those hypotheses.
            core = Sentence(
                text=text, role=plan.role, origin="code", check="code", statements=plan.statements
            )
            given = [i for i, s in enumerate(sentences) if bare_of_pointers(s.text) == text]
            if given:
                # Code's sentence is there already, word for word, wherever the writer moved it:
                # it stays there, once, and the writer's other sentences on those hypotheses go.
                sentences = [
                    core if i == given[0] else s
                    for i, s in enumerate(sentences)
                    if i == given[0]
                    or not (
                        i in given
                        or (set(s.statements) & set(plan.statements) and s.origin != "code")
                    )
                ]
                continue
            stating = [
                i
                for i, s in enumerate(sentences)
                if set(s.statements) & set(plan.statements) and s.origin != "code"
            ]
            if not stating:
                sentences.insert(min(n, len(sentences)), core)
                continue
            sentences[stating[0]] = core
            sentences = [s for i, s in enumerate(sentences) if i not in stating[1:]]
            continue
        copied = [i for i, s in enumerate(sentences) if bare_of_pointers(s.text) == text]
        if copied:
            # The writer copied code's sentence word for word: it is code's, as code would have
            # written it, so no check takes it for the writer's own and asks what no writer can
            # mend (two answers code words in one form, said as two things).
            for i in copied:
                sentences[i] = sentences[i].model_copy(update={"origin": "code", "check": "code"})
            continue
        # The writer's sentence that prints the result, by its estimate or by its interval: one
        # that gave the interval without the estimate stood beside code's, the result twice.
        marks = {
            f"{{{{{m}}}}}" for k in plan.keys if f"{k}.ci" in plan.keys for m in (k, f"{k}.ci")
        }
        answers = [x for x in plan.statements if frame.answers.get(x) == text]
        if not marks and not answers and plan.role == "qualification":
            # Code's reading of how far a result reaches takes the place of the writer's
            # sentence planned for it, which says the same in other words.
            own = [
                i
                for i, s in enumerate(sentences)
                if s.origin != "code"
                and s.role == "qualification"
                and set(plan.statements) <= set(s.statements)
            ]
            if own:
                sentences[own[0]] = Sentence(
                    text=text,
                    role=plan.role,
                    origin="code",
                    check="code",
                    statements=plan.statements,
                )
                continue
        core = Sentence(
            text=text,
            role=plan.role if answers or plan.role == "topic" else "evidence",
            origin="code",
            check="code",
            statements=plan.statements,
        )
        at = next((i for i, s in enumerate(sentences) if any(m in s.text for m in marks)), None)
        if answers:
            # The writer's own answer is the sentence after the objection that carries it too:
            # code's takes its place; with none, code's follows the objection.
            carrying = [i for i, s in enumerate(sentences) if set(answers) & set(s.statements)]
            if len(carrying) > 1:
                at = carrying[-1]
            elif carrying:
                sentences.insert(carrying[0] + 1, core)
                continue
        if at is None:
            sentences.insert(min(n, len(sentences)), core)
        else:
            sentences[at] = core
    return para.model_copy(update={"sentences": joined_answers(sentences, frame)})


def joined_answers(sentences: list[Sentence], frame: Frame) -> list[Sentence]:
    """Two of code's answers side by side that read two unsettled results in one form are one
    sentence: the paragraph said "…, but its interval includes zero, so a difference as large as
    its upper end, in the predicted direction, cannot be ruled out: the result is no clear
    difference, not evidence of none" twice in a row (v126, v128)."""
    answers = set(frame.answers.values())
    out: list[Sentence] = []
    for s in sentences:
        prev = out[-1] if out else None
        if (
            prev is not None
            and prev.origin == s.origin == "code"
            and prev.text in answers
            and s.text in answers
        ):
            # In the order of the answers, however the paragraph was placed before.
            pair = sorted(
                (prev, s), key=lambda x: min(a for a in x.statements if a in frame.answers)
            )
            both = list(dict.fromkeys([*pair[0].statements, *pair[1].statements]))
            joint = frame.joint_answer(both)
            if joint:
                out[-1] = prev.model_copy(update={"text": joint, "statements": both})
                continue
        out.append(s)
    return out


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


#: A sentence that says what an analysis asked rather than what it found ("The LR-E comparison
#: tested whether GB-E had higher recall").
ASKED = re.compile(
    r"^(?:(?:for|in|across|at|on|within|among|by|with)\b[^.;,]{0,60},\s*)?(?:in\s+)?"
    r"(?:(?:the|an?|this)\b)?[^.;,]{0,80}?\b(?:comparisons?|"
    r"analys[ie]s|tests?|checks?|models?|bootstraps?)"
    r"\s+(?:assessed|tested|examined|evaluated|asked|checked|compared|investigated|addressed|"
    r"explored|measured)\b",
    re.I,
)


#: A sentence that says what the study expected, in the words of a prediction ("First-semester
#: results would improve recall"), not what it found.
EXPECTED = re.compile(r"\b(?:would|will|should)\s+(?:not\s+)?(?:\w+ly\s+)?\w+", re.I)


#: Words by which a sentence says what a comparison showed: a direction, a difference or its
#: absence, a verdict. A value printed from the record says it too.
SHOWED = re.compile(
    r"\{\{|\b(?:improv|gain|rais|increas|decreas|reduc|lower|higher|larger|smaller|better|worse|"
    r"exceed|outperform|differ|chang|alter|held|hold|remain|retain|support|shown|unchanged|same|"
    r"similar|match|equal|rang|averag|above|below|rose|fell|drop)\w*",
    re.I,
)


#: A sentence whose subject is a table ("Table 2 gives …", "The table reports …").
TABLE_SUBJECT = re.compile(r"^\s*(?:\{\{tab:[^}]+\}\}|the\s+tables?\b|tables?\s+\d)", re.I)


def table_subject_problems(
    para: DraftParagraph, contract: ParagraphContract | None, frame: Frame
) -> list[str]:
    """A table is the subject of a sentence only where the Results give their overview; anywhere
    else the finding is the subject and the table stands in brackets after it ("GB-ES1 had the
    higher recall (Table 2)")."""
    overview = contract is not None and "overview" in contract.moves
    if overview and para.paragraph_id.startswith("results-"):
        return []
    return [
        f"{para.paragraph_id}.s{i}: the table is the subject; make the finding the subject and "
        "put the table in brackets after it (“… (Table 2)”)"
        for i, s in enumerate(para.sentences, start=1)
        if not frame.trusted(s) and TABLE_SUBJECT.match(s.text)
    ]


def finding_first_problems(
    para: DraftParagraph, contract: ParagraphContract | None, frame: Frame
) -> list[str]:
    """A Results paragraph planned to open on what it found states it in its first sentence,
    what the comparison showed, before its numbers (evidence never speaks for itself: The Craft
    of Research, 14.3; a results paragraph leads with its point: Schimel, 8.2.3): a sentence
    that says what was asked, or only sets the comparison up ("LR-E provided the baseline"),
    carries the finding's id, not its claim."""
    if contract is None or not contract.sentences or not para.sentences:
        return []
    if not para.paragraph_id.startswith("results-"):
        return []
    found = [
        x
        for x in contract.sentences[0].statements
        if x in frame.statements and frame.statements[x].type in ("finding", "note")
    ]
    first = para.sentences[0]
    if not found or frame.trusted(first):
        return []
    text = style.plain(first.text)
    if ASKED.search(text):
        why = "it says what the analysis asked, not what it found"
    elif EXPECTED.search(text):
        why = "it says what was expected, not what was found"
    elif not SHOWED.search(first.text):
        why = "it sets the comparison up and says nothing it found"
    else:
        return []
    return [
        f"{para.paragraph_id}.s1: {why}: open the paragraph on {found[0]} (what the comparison "
        "showed), then its numbers"
    ]


def unplanned_bare_problems(
    para: DraftParagraph, contract: ParagraphContract | None, frame: Frame
) -> list[str]:
    """A sentence the contract does not plan carries a statement of it, or prints values it
    plans (a planned sentence split because a sentence prints four values at most): one that
    carries neither pads the paragraph out with what the plan left out on purpose (a deviation
    the Methods report, a verdict said again). So the writer's sentences that carry neither are
    never more than the contract plans; code's own sentences do not count. Those past the
    planned number, the later ones first, are the ones told."""
    if contract is None:
        return []

    def values(keys) -> set[str]:
        """The record's values among keys: results, counts and verdicts, not exhibits."""
        return {k for k in keys if k in frame.ledger}

    planned = [
        i
        for i, plan in enumerate(contract.sentences)
        if not plan.statements and not values(plan.keys) and plan.role != "placeholder"
    ]
    keys = values(contract.keys)
    # The sentence that names the supplementary table of the limits weighed as changing no claim
    # is one the paper asks of its Limitations (``aside_problems``): no plan holds it, and it
    # pads nothing out.
    from logos_writing.limit_weighing import ASIDE_TABLE

    owed = ASIDE_TABLE if frame.aside and para.paragraph_id.startswith("limitations-") else None
    empty = [
        i
        for i, s in enumerate(para.sentences)
        if not s.statements
        and not values(k for k, _ in token_keys(s.text)) & keys
        and s.origin != "code"
        and not frame.trusted(s)
        and s.role != "placeholder"
        and not (owed and owed in s.text)
    ]
    excess = len(empty) - len(planned)
    if excess <= 0:
        return []
    # A sentence where the plan has a sentence of the same kind is the planned one.
    unplanned = [i for i in empty if i not in planned] or empty
    return [
        f"{para.paragraph_id}.s{i + 1}: the contract plans no such sentence, and it carries no "
        "statement and prints no value the contract plans; a sentence the contract does not "
        "plan carries one of its statements, or is left out (a paragraph is as long as its plan)"
        for i in unplanned[-excess:]
    ]


def paragraph_problems(
    para: DraftParagraph, contract: ParagraphContract | None, frame: Frame
) -> list[str]:
    problems: list[str] = []
    para = with_placeholder(with_core(para, contract, frame), frame)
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
    if contract is not None and len(para.sentences) < 2 <= len(contract.sentences):
        problems.append(
            f"paragraph {para.paragraph_id}: one sentence does not develop a point; write each "
            f"sentence its contract plans ({len(contract.sentences)})"
        )
    problems += unplanned_bare_problems(para, contract, frame)
    problems += exploratory_label_problems(para, frame)
    problems += answered_once_problems(para, frame)
    problems += standing_claim_problems(para, frame)
    problems += finding_first_problems(para, contract, frame)
    problems += table_subject_problems(para, contract, frame)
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
            after = para.sentences[i] if i < len(para.sentences) else None
            problems += story_sentence_problems(
                f"{para.paragraph_id}.s{i}",
                s,
                frame.story,
                frame.statements,
                frame.key_terms,
                shown_next=after is not None and frame.shows_value(after),
            )
    for i, s in enumerate(para.sentences, start=1):
        if not frame.trusted(s):
            problems += key_term_variant_problems(f"{para.paragraph_id}.s{i}", s.text, frame)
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


def section_words(section_id: str, paragraphs: int, frame: Frame) -> tuple[int, int] | None:
    """The words a section is written in: the venue's usual range and, where the section's plan
    has more paragraphs than that range holds, the room those paragraphs need. The plan the
    researcher kept says how much there is to say: every limitation that may change a claim is
    discussed, with the direction of its bias, however many the record has, and a usual length
    does not cut that short. A planned paragraph is counted at the middle of the limits each
    paragraph is held to; the paper as a whole stays held to the venue's length."""
    spec = frame.profile.section(section_id)
    if spec is None:
        return None
    low, high = spec.words
    middle = (frame.limits.paragraph_words_min + frame.limits.paragraph_words) // 2
    return low, max(high, paragraphs * middle)


def _length(section_id: str, paragraphs: list[DraftParagraph], frame: Frame):
    words = section_words(section_id, len(paragraphs), frame)
    if words is None:
        return None
    return sum(style.words(p.text) for p in paragraphs), *words


def section_too_long(section_id: str, paragraphs: list[DraftParagraph], frame: Frame) -> list[str]:
    """Past the profile's most: a journal's word limit binds, so the writer cuts."""
    got = _length(section_id, paragraphs, frame)
    if got and got[0] > got[2] * 1.2:
        n, low, high = got
        return [f"the section has {n} words; write {low}-{high}"]
    return []


def section_short_notes(
    section_id: str, paragraphs: list[DraftParagraph], frame: Frame
) -> list[str]:
    """Under the profile's least: a section says what its plan gives it and no more, so a short
    one is never padded to a count; it is a sign to check that nothing planned was left out."""
    got = _length(section_id, paragraphs, frame)
    if got and got[0] < got[1] * 0.8:
        n, low, high = got
        return [
            f"the section has {n} words, under the usual {low}-{high}: check that nothing its "
            "plan gives it is left out; do not pad it"
        ]
    return []


def section_length_problems(
    section_id: str, paragraphs: list[DraftParagraph], frame: Frame
) -> list[str]:
    """Outside the profile's range either way: a revision may not take a section out of it."""
    long = section_too_long(section_id, paragraphs, frame)
    return long or section_short_notes(section_id, paragraphs, frame)


#: Words by which a title says a prediction model is studied.
MODEL_TITLE = re.compile(r"\b(predict|forecast|classif|model|risk|score)\w*\b", re.I)


def primary_addition(frame: Frame) -> str:
    """What the primary comparison adds to its control, in the glossary's words: the target's
    name past the control's ("gradient boosting on enrolment data and first-semester results"
    beside "gradient boosting on enrolment data" adds "first-semester results"). Empty when the
    two names do not nest."""
    from logos_writing.steps.common import glossary

    spec = frame.evidence.pkg.protocol.specification
    first = next((a for a in spec.analyses if a.analysis_class == "confirmatory"), None)
    m = re.match(r"\s*([\w-]+)\s+vs\.?\s+([\w-]+)", first.comparison or "") if first else None
    if not m:
        return ""
    terms = glossary(frame.evidence.pkg)["terms"]
    target, control = terms.get(m[1], ""), terms.get(m[2], "")
    if not (target and control and target.startswith(control)):
        return ""
    words = target[len(control) :].strip(" ,.").split()
    while words and words[0].lower() in style.FUNCTION_WORDS:
        words.pop(0)
    return " ".join(words)


def title_factor_problems(title: str, frame: Frame) -> list[str]:
    """A title names what the study's primary comparison adds, the thing studied (an outside
    review of v144: its title kept the contact capacity and dropped the first-semester results
    that v142's named)."""
    added = primary_addition(frame)
    if not added or style.stems(added) <= style.stems(title):
        return []
    return [f"title: name what the primary comparison adds, “{added}”"]


def model_title_problems(title: str, frame: Frame) -> list[str]:
    """A predictive study's title says that a prediction model is studied: the first item of the
    reporting checklist for prediction models."""
    if frame.evidence.pkg.protocol.specification.claim_kind != "predictive":
        return []
    if MODEL_TITLE.search(title):
        return []
    return ["title: say that a prediction model is studied (a prediction, a risk or a model)"]


def _keyword_faults(
    keywords: list[str], title: str, body: list[str], frame: Frame
) -> list[tuple[str, str]]:
    """Each keyword that cannot stand, with why."""
    sentences = [style.stems(x) for text in body for x in style.split_sentences(style.plain(text))]
    known = {t.lower() for t in [*frame.terms, *frame.key_terms] if t}
    out = []
    for k in keywords:
        words = style.stems(k)
        if k.lower() not in known and not (words and any(words <= x for x in sentences)):
            out.append(
                (
                    k,
                    f"keywords: “{k}” is not a phrase the paper uses; take each keyword from the "
                    "body or the glossary",
                )
            )
        if k.strip().rstrip(".").lower() == title.strip().rstrip(".").lower():
            out.append(
                (k, f"keywords: “{k}” is the title; a keyword adds what a search should find")
            )
    # A keyword whose words another keyword holds finds nothing the other does not.
    for i, k in enumerate(keywords):
        words = style.stems(k)
        wider = next(
            (
                o
                for j, o in enumerate(keywords)
                if j != i
                and words
                and words <= style.stems(o)
                and (words != style.stems(o) or j < i)
            ),
            None,
        )
        if wider:
            out.append((k, f"keywords: “{k}” is held in “{wider}”; give another keyword or none"))
    return out


def keyword_problems(keywords: list[str], title: str, body: list[str], frame: Frame) -> list[str]:
    """A keyword is how a reader finds the paper, so it names what the paper is about in the
    paper's own words: each is a glossary term or a key term, or its words stand together in one
    sentence of the body; and none is the title itself, which a search already reads."""
    return [why for _, why in _keyword_faults(keywords, title, body, frame)]


#: The fewest keywords a paper gives (``Front.keywords``).
FEWEST_KEYWORDS = 3


def keywords_that_stand(
    keywords: list[str], title: str, body: list[str], frame: Frame
) -> list[str]:
    """The keywords without those ``keyword_problems`` refuses, while enough remain: one the
    paper does not use is left out, never a reason to write the title and abstract again (COIL
    run 7: "insurance prediction", the only fault of a front of six)."""
    kept = list(keywords)
    while len(kept) > FEWEST_KEYWORDS and (faults := _keyword_faults(kept, title, body, frame)):
        kept.remove(faults[0][0])
    return kept


def front_problems(front: Front, frame: Frame, *, final: bool = False) -> list[str]:
    problems = frame.text_problems("abstract", front.abstract)
    problems += frame.text_problems("title", front.title)
    problems += [f"title: {p}" for p in style.title_problems(front.title, set(frame.abbreviations))]
    problems += model_title_problems(front.title, frame)
    problems += title_factor_problems(front.title, frame)
    problems += [f"abstract: {p}" for p in style.abstract_problems(front.abstract)]
    problems += abstract_verdict_problems(front.abstract, frame)
    problems += abstract_opening_problems(front.abstract, frame)
    problems += abstract_deferred_problems(front.abstract, frame)
    problems += abstract_balance_problems(front.abstract, frame)
    problems += abstract_id_problems(front.abstract, frame)
    problems += key_term_front_problems(front, frame)
    first = style.split_sentences(front.abstract)[:1]
    problems += back_reference_problems([("abstract.s1", Sentence(text=x)) for x in first], frame)
    problems += said_once_problems(
        "abstract",
        [
            (f"abstract.s{n}", Sentence(text=x))
            for n, x in enumerate(style.split_sentences(front.abstract), start=1)
        ],
        frame,
    )
    if not final:
        problems += abstract_length_problems(front.abstract, frame)
    return problems


def abstract_length_problems(text: str, frame: Frame) -> list[str]:
    """An abstract outside the profile's word range, and by how much to change it: to the middle
    of the range, since a later change of one sentence adds words to it."""
    low, high = frame.profile.abstract_words
    n = style.words(text)
    if low <= n <= high:
        return []
    middle = (low + high) // 2
    change = f"cut about {n - middle}" if n > high else f"add about {middle - n}"
    return [
        f"abstract: {n} words; write {low}-{high}: {change}, so that it still fits when a "
        "sentence of it is changed"
    ]


def abstract_side_problems(text: str, frame: Frame) -> list[str]:
    """``abstract_length_problems`` by the side of the range alone, without the count: what a
    change of one sentence is held to, so that only one that takes the abstract out of the range
    is refused."""
    low, high = frame.profile.abstract_words
    n = style.words(text)
    side = "under" if text and n < low else "over" if n > high else ""
    return [f"the abstract is {side} the profile's {low}-{high} words"] if side else []


#: An abbreviation introduced in brackets after its long form: "area under the curve (AUC)".
DEFINED_ABBREV = re.compile(r"[a-z]\w*[,]?\s+\(([A-Z][A-Za-z0-9]*(?:-[A-Z0-9]+)*)\)")
#: The F-scores are named, not abbreviated: "F1 score", "macro-averaged F1", "macro-F1" are the
#: measure's own name in machine learning, with no long form to define.
SCORE_NAME = re.compile(
    r"\bF\d+(?=[- ]?scores?\b)|(?:(?<=\bmacro-)|(?<=\bmicro-)|(?<=averaged )|(?<=weighted ))F\d+\b"
)


def own_table_numbers() -> set[str]:
    """The numbers of the supplementary tables the paper itself gives ("S1" … "S7"), as the
    modules that write those tables name them: labels of the paper's own exhibits, which a
    sentence that points to one uses, never abbreviations to define."""
    from logos_writing.limit_weighing import ASIDE_TABLE
    from logos_writing.verbalize import SUPPLEMENTARY

    return {*SUPPLEMENTARY, ASIDE_TABLE.rsplit(" ", 1)[-1]}


def defined_before(section_id: str, frame: Frame) -> set[str]:
    """The abbreviations and study ids a section may use without defining them: those the
    sections code writes define, when the reader has passed them, and the numbers of the
    paper's own tables. The writer of the section is given them, and the check reads the same
    set."""
    order = [s.section_id for s in frame.profile.sections]
    after = {
        sid
        for sid in ("data", "methods")
        if sid in order and section_id in order and order.index(sid) < order.index(section_id)
    }
    defined: set[str] = own_table_numbers()
    if after:
        spec = frame.evidence.pkg.protocol.specification
        ids = internal_ids(frame) | set(frame.abbreviations)
        ids |= {t.treatment_id for t in spec.treatments}
        for text in frame.core:
            bare = style.plain(text)
            defined |= set(DEFINED_ABBREV.findall(bare))
            defined |= {t for t in style.ABBREV.findall(bare) if t in ids}
    return defined


def data_names(frame: Frame) -> set[str]:
    """The capitalised words of the data sets' own names, which are proper names."""
    data = frame.evidence.pkg.provenance.data
    return {a for d in data for a in style.ABBREV.findall(d.name)}


def abbreviation_problems(
    section_id: str, sentences: list[tuple[str, Sentence]], frame: Frame
) -> list[str]:
    """Each abbreviation and study id is defined at its first use in the body, as "long form
    (ABBR)", unless a section the reader has already passed defined it: the sections code writes
    define theirs, so a section after them may use those. The class labels are names, and so is
    the data set's own ("COIL 2000"): nothing longer stands for it (``abstract_id_problems``)."""
    defined = defined_before(section_id, frame) | data_names(frame)
    out = []
    for where, s in sentences:
        if frame.trusted(s):
            continue
        bare = SCORE_NAME.sub(" ", PLACEHOLDER_TEXT.sub(" ", style.plain(s.text)))
        here = set(DEFINED_ABBREV.findall(bare))
        # A hypothesis's label in brackets in the sentence that states it is its definition, one
        # bracket naming each hypothesis the sentence states ("… (H1, H2)").
        statements = getattr(frame, "statements", None) or {}
        here |= {
            x for x in s.statements if getattr(statements.get(x), "type", None) == "hypothesis"
        } & {w for group in re.findall(r"\(([^()]*)\)", bare) for w in re.findall(r"\w+", group)}
        for token in style.ABBREV.findall(bare):
            if len(token) < 2 or token in defined or token in frame.class_labels:
                continue
            defined.add(token)
            if token not in here:
                out.append(
                    f"{where}: “{token}” is not defined before this use; write its long form "
                    f"with it in brackets (“long form ({token})”), or the long form alone"
                )
    return out


def key_term_variant_problems(where: str, text: str, frame: Frame) -> list[str]:
    """A key term is locked word for word: a variant reads as another thing."""
    return [
        f"{where}: “{variant}” is a variant of the key term “{term}”; write “{term}”"
        for variant, term in craft.term_variants(text, frame.key_terms)
    ]


def key_term_front_problems(front: Front, frame: Frame) -> list[str]:
    """A reader finds a paper by its key terms: the title and the abstract's first sentence each
    carry at least one (The Craft of Research, Quick Tips "Titles" and "Abstracts")."""
    out = []
    terms = [t for t in frame.key_terms if t]
    if terms and not any(craft.has_term(front.title, t) for t in terms):
        out.append(f"title: carry at least one key term ({', '.join(terms)})")
    out += key_term_variant_problems("title", front.title, frame)
    return out + abstract_key_term_problems(front.abstract, frame)


def abstract_openers(frame: Frame) -> list[str]:
    """The key terms an abstract's first sentence may name. A measure is no way to open an
    abstract (``abstract_opening_problems``): where the study has other key terms, those are the
    ones. Told only the first, a measure, the writer was held to one rule by the other (COIL run
    fef1934e). Who writes the abstract is given these names, and it is checked for one of them."""
    terms = [t for t in frame.key_terms if t]
    measures = {
        x.lower()
        for m in frame.evidence.pkg.protocol.specification.metrics
        for x in (m.name, m.metric_id.replace("_", " "))
        if x
    }
    return [t for t in terms if t.lower() not in measures] or terms


def setting_of(frame: Frame) -> str:
    """The situation the study serves (who decides what, and when), in its approved words: the
    one background statement that cites no source, a fact of the study's own case. An abstract
    opens on it. Without it the writer made up a need of its own ("analysts need accurate
    probabilities"), which the verifier refused in the front as written and in each of its two
    fixes (COIL run 7)."""
    own = (
        s
        for s in frame.statements.values()
        if s.type == "background" and not s.sources and s.statement_id != REASONS_BACKGROUND
    )
    st = next((s for s in own if s.status != "blocked"), None)
    return (st.approved_text or st.text) if st else ""


def opens_the_abstract(frame: Frame) -> dict[str, Any]:
    """What whoever writes the abstract is told of its first sentence."""
    setting = setting_of(frame)
    return {
        **({"setting": setting} if setting else {}),
        **({"first_sentence_names": names} if (names := abstract_openers(frame)) else {}),
    }


def abstract_key_term_problems(abstract: str, frame: Frame) -> list[str]:
    """``key_term_front_problems`` of an abstract, whoever writes it."""
    out = []
    terms = [t for t in frame.key_terms if t]
    first = (style.split_sentences(abstract) or [""])[0]
    if terms and not any(craft.has_term(first, t) for t in terms):
        out.append(
            "abstract: the first sentence carries at least one key term "
            f"({', '.join(abstract_openers(frame))}), as the thing the problem is about and not "
            "in a clause added to hold it"
        )
    return out + key_term_variant_problems("abstract", abstract, frame)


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
        found = frame.sentence_problems(sid, s)
        if free_paragraph(sid.rpartition(".s")[0]):
            # As ``free_read``: the reader who judged each free sentence decided it (I16: six
            # critical issues at review for sentences two looks had passed).
            found = [p for p in found if READ_AS_FOUND not in p]
        problems += found
    problems += [unmet_words(o) for o in unmet_obligations(paper, frame)]
    missing = [
        s.section_id
        for s in frame.profile.sections
        if s.required and paper.section(s.section_id) is None
    ]
    if missing:
        problems.append(f"required sections missing: {missing}")
    problems += abstract_verdict_problems(paper.abstract, frame)
    problems += paper_said_once_problems(paper, frame)
    problems += scale_problems(paper.texts(), code_scales(paper, frame))
    problems += exhibit_claim_problems(paper, frame)
    problems += balance_problems(paper, frame)
    return problems


def _exploratory_keys(frame: Frame) -> set[str]:
    """The ledger keys of the analyses added after the protocol was locked."""
    ids = {a.analysis_id for a in frame.evidence.pkg.results.added_analyses}
    return {k for k in frame.ledger if any(k == i or k.startswith((f"{i}.", f"{i}-")) for i in ids)}


def exploratory_keys(evidence: Evidence, secondary: bool = False) -> set[str]:
    """The ledger keys of every exploratory analysis: those added after the lock and the
    sensitivity analyses the protocol marks exploratory. A secondary analysis locked with the
    plan is planned, never said to be exploratory; ``secondary`` counts it too, for a reader that
    asks which results decide no hypothesis."""
    pkg = evidence.pkg
    ids = {
        a.analysis_id
        for a in pkg.analyses()
        if a.analysis_class == "exploratory" and (secondary or not a.secondary)
    }
    ids |= {a.analysis_id for a in pkg.results.added_analyses}
    starts = tuple(f"{i}{sep}" for i in ids for sep in ".-")
    return {k for k in evidence.ledger if k in ids or k.startswith(starts)}


def class_word_problems(text: str, statements: Iterable[str], frame: Frame) -> list[str]:
    """A sentence that calls what it reports exploratory reports an exploratory analysis: a
    robustness check or a planned comparison the locked plan made is never said to be one (v142's
    Discussion: "In exploratory analyses accounting for course-level and split-level dependence"
    said of the planned course-level check). The class of an analysis is the record's, as its
    estimate is: the words keep it."""
    if not re.search(r"\bexploratory\b", style.plain(TOKEN.sub(" ", text)), re.I):
        return []
    keys = {k for sid in statements if sid in frame.statements for k in frame.statements[sid].keys}
    keys |= {k for k, _ in token_keys(text) if not k.startswith(("tab:", "fig:"))}
    keys = {k for k in keys if k in frame.ledger}
    explored = exploratory_keys(frame.evidence)
    if not keys or keys & explored:
        return []
    return [
        f"it calls what it reports exploratory, but {', '.join(sorted(keys))} "
        f"{'is' if len(keys) == 1 else 'are'} from the analyses the locked plan made (planned or "
        "robustness): say it as the plan's check, or leave “exploratory” to what was explored"
    ]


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
    groups = required_groups(frame.evidence.judgements, frame.evidence.pkg)
    required = {h for group in groups for h in group}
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
    required = required_groups(frame.evidence.judgements, frame.evidence.pkg)
    for section_id in ("results", "discussion"):
        section = paper.section(section_id)
        first = section.paragraphs[0].sentences[:1] if section and section.paragraphs else []
        if first and {k for k, _ in token_keys(first[0].text)} & added:
            out.append(f"{section_id}: an exploratory result never opens the section")
    carried = {
        section_id: {
            x
            for p in (
                paper.section(section_id)
                or WrittenSection(section_id=section_id, heading="", paragraphs=[])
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
    for group in required:
        h, told = group[0], [f for x in group if (f := findings.get(x))]
        if told and verdicts.get(h) != "supported" and not set(told) & carried["discussion"]:
            out.append(
                f"discussion: interpret {h}, which was {verdicts.get(h)}, in a sentence carrying "
                f"{told[0]}; a verdict alone is not a discussion of it"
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


def recalling(frame: Frame) -> tuple[str, ...]:
    """The sections that discuss the results rather than report them, as the venue's profile
    marks them: each prints no value another section reports. The Discussion restates the main
    finding."""
    return tuple(s.section_id for s in frame.profile.sections if s.recalls_results)


def reading_little(frame: Frame) -> tuple[str, ...]:
    """The sections whose writers read only the values their own statements carry: those that
    discuss the results, and the Introduction and Related work, which report none of them (the
    Introduction's own rule names a result in words)."""
    return (*recalling(frame), "introduction", "related_work")


def printable(
    section_id: str,
    statements: Iterable[str],
    obligations: Iterable[str],
    frame: Frame,
    sections: tuple[str, ...] | None = None,
) -> set[str] | None:
    """The values a section that discusses the results may print: the main point's (in the
    Discussion), and those of its statements and obligations that code does not print itself,
    with every value the record asks this section to print (``values_to_print``), whichever
    statement or paragraph carries it. None: the section may print any value.

    What one check asks a section to print no other may refuse: read from the statements alone,
    the check of the whole paper refused the constant's score the record asked the Limitations
    for, and its writer was sent back 27 times (COIL run fef1934e: nine minutes, and the paper
    ended with the fault open)."""
    if section_id not in (recalling(frame) if sections is None else sections):
        return None
    out: set[str] = set()
    message = frame.story.message if frame.story else None
    if section_id == "discussion" and message in frame.statements:
        st = frame.statements[message]
        # The main point's values are those of the findings it is drawn from too: a conclusion
        # said in words prints none of its own, and its paragraph argues from them.
        rested, _ = rested_on(frame.statements, [message])
        out |= {_result(k) for k in rested} | {_result(k) for k, _ in token_keys(st.text)}
    ids = set(obligations)
    own: set[str] = set()
    for sid in statements:
        st = frame.statements.get(sid)
        if st is not None:
            # A claim's values are those of the findings it is drawn from too.
            rested, _ = rested_on(frame.statements, [sid])
            own |= {_result(k) for k in rested}
            ids |= set(st.obligations)
    for o in ids:
        ob = frame.obligations.get(o)
        own |= {_result(k) for group in (ob.requires if ob else []) for k in group}
    for o in obligations_to_print(section_id, frame):
        own |= {_result(k) for group in o.requires for k in group}
    return out | (own - frame.code_printed)


def obligation_brief(o: Obligation, frame: Frame) -> dict[str, Any]:
    """An obligation as the planner meets it: the groups whose keys a paragraph uses, and the
    groups whose values code prints in a table or in its own sentences, met by naming the
    result in words without printing a value again."""
    printed = [g for g in o.requires if {_result(k) for k in g} & frame.code_printed]
    return {
        **o.as_json(),
        "requires": [g for g in o.requires if g not in printed],
        "named_only": printed,
    }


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
            "what it means without printing it again: name the result in words, by what it "
            "compares or checks"
            + (
                f", and a sentence that shows it as evidence plans the "
                f"{'table' if homes[0].startswith('tab:') else 'figure'} that holds it "
                f"({{{{{homes[0]}}}}} in its keys) instead of the value"
                if homes
                else ", and give the sentence the role topic, summary or qualification"
            )
        )
    return out


def coverage_gaps(paper: Paper, frame: Frame) -> list[str]:
    """Every result of the record has a place in the paper, and is not said twice word for word.

    A place is a sentence that prints it or a table or figure that shows it: a reader finds each
    result once, where it belongs, and a summing-up section recalls it by name rather than
    repeating it. What has no place, and each sentence that stands word for word in two
    sections, is told to the authors."""
    pkg = frame.evidence.pkg
    wanted = {
        c.comparison_id
        for c in pkg.results.comparisons
        if c.role == "primary" and c.comparison_id in frame.ledger
    }
    printed: set[str] = set()
    seen: dict[str, str] = {}
    repeated: list[str] = []
    for section in paper.sections:
        for p in section.paragraphs:
            for n, s in enumerate(p.sentences, start=1):
                printed |= {_result(k) for k, _ in token_keys(s.text)}
                said = re.sub(r"\s+", " ", s.text).strip().lower()
                where = f"{p.paragraph_id}.s{n}"
                first = seen.setdefault(said, where)
                if len(said.split()) > 6 and first.split("-")[0] != section.section_id:
                    repeated.append(
                        f"{where} repeats {first} word for word: say it once, where it belongs, "
                        "and name it elsewhere"
                    )
    shown = {_result(k) for keys in frame.shown.values() for k in keys}
    missing = sorted(wanted - printed - shown)
    return [
        *(
            f"{k} has no place in the paper: report it in the Results or show it in a table"
            for k in missing
        ),
        *repeated,
    ]


def said_once_problems(
    section_id: str, sentences: list[tuple[str, Sentence]], frame: Frame
) -> list[str]:
    """Each result is said in full once, then named: a section prints it at most once (the
    Results where it is reported, a summing-up section where it is recalled), and the
    Introduction names it without its value. An estimate and its interval are one result."""
    first: dict[str, str] = {}
    out = []
    allowed = printable(section_id, [x for _, s in sentences for x in s.statements], (), frame)
    # A verdict code's own sentence states is said there, wherever in the section it stands.
    by_code = {
        key: where
        for where, s in reversed(sentences)
        if frame.trusted(s)
        for key in stated_verdicts(s.text, frame.ledger)
    }
    for where, s in sentences:
        if frame.trusted(s):
            # What code prints is said: a writer's sentence that prints it again is the repeat.
            for key, _ in token_keys(s.text):
                if key in frame.ledger and frame.ledger[key].kind in VALUE_KINDS:
                    first.setdefault(re.sub(r"\.(ci|lo|hi)$", "", key), where)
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
            if key in by_code:
                out.append(
                    f"{where}: the verdict of {key.removesuffix('.verdict')} is stated at "
                    f"{by_code[key]}, code's sentence of the result; leave it to that sentence"
                )
            elif first.setdefault(key, where) != where:
                out.append(
                    f"{where}: the verdict of {key.removesuffix('.verdict')} was stated already at "
                    f"{first[key]}; state a verdict once in a section"
                )
    return list(dict.fromkeys(out))


def print_once(section_id: str, paragraphs: list[ParagraphContract], frame: Frame) -> None:
    """The plan of a section with each result left to the first paragraph that prints it, in
    place: a later paragraph's sentence keeps naming the result and stops printing it, which is
    what ``contract_said_once_problems`` asks of the planner. A finding and the check of it
    carry the same value (v144: F1 and N-A1-split in two paragraphs of the Results), so the
    planner was sent back for it seven times. A section that only names results is left to
    that rule."""
    if section_id in NAMED_ONLY:
        return
    owner: dict[str, str] = {}
    for p in paragraphs:
        for plan in p.sentences:
            kept = []
            for key in plan.keys:
                entry = frame.ledger.get(key)
                base = re.sub(r"\.(ci|lo|hi)$", "", key)
                if (
                    entry is not None
                    and entry.kind in VALUE_KINDS
                    and owner.setdefault(base, p.paragraph_id) != p.paragraph_id
                ):
                    continue
                kept.append(key)
            plan.keys = kept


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
                        "plan each verdict in one sentence of a section (a sentence that states "
                        "several hypotheses of one verdict together plans all their verdicts, "
                        "and a sentence for one of them alone plans none)"
                    )
    # A source sentence is the evidence of one sentence of a section, counting the sentences the
    # statements it carries rest on, and what a comparison with prior studies reports of it; a
    # later sentence refers back to it.
    reported: dict[str, str] = {}
    for p in paragraphs:
        for n, plan in enumerate(p.sentences, start=1):
            if plan.role not in ("evidence", "comparison"):
                continue
            where = f"{p.paragraph_id}.s{n}"
            # The statements a sentence carries bring the source sentences they rest on.
            by: dict[str, str] = {}
            for sid in plan.statements:
                if sid in frame.statements:
                    for x in frame.statements[sid].spans:
                        by.setdefault(x, sid)
            for span in dict.fromkeys([*plan.spans, *by]):
                if reported.setdefault(span, where) != where:
                    how = (
                        f"; it comes with {by[span]}, which rests on it: carry {by[span]} in a "
                        "sentence that refers back (role topic or qualification), not as evidence"
                        if span in by and span not in plan.spans
                        else ""
                    )
                    out.append(
                        f"paragraph {p.paragraph_id}: {where} reports {span}, which "
                        f"{reported[span]} reports already; plan each source sentence as the "
                        f"evidence of one sentence of a section, then refer back to it{how}"
                    )
    return list(dict.fromkeys(out))


def grouped_verdict_problems(paragraphs: list[ParagraphContract], frame: Frame) -> list[str]:
    """Hypotheses of one verdict are planned together once: one sentence carries their
    statements and plans all their verdict keys (it prints the verdict they share: "H3, H5 and
    H6 were {{H3.verdict}}"), and a sentence for one of them alone plans no verdict, only its
    reason. Sentences that each plan one hypothesis's verdict, the same verdict, and no result of
    their own, read as a list of one shape, as the written text is checked."""
    out = []
    for p in paragraphs:
        alone: dict[str, list[int]] = {}
        for n, plan in enumerate(p.sentences, start=1):
            verdicts = {k for k in plan.keys if k.endswith(".verdict") and k in frame.ledger}
            values = [
                k
                for k in plan.keys
                if not k.endswith(".verdict")
                and k in frame.ledger
                and frame.ledger[k].kind in VALUE_KINDS
            ]
            # A sentence that reports its own result with its verdict is not one of a list.
            if len(verdicts) == 1 and not values:
                value = verdict_word(frame.ledger[next(iter(verdicts))].value)
                alone.setdefault(value, []).append(n)
        for value, at in alone.items():
            if len(at) < 2:
                continue
            where = ", ".join(f"s{n}" for n in at)
            out.append(
                f"paragraph {p.paragraph_id}: {where} each plan one hypothesis's verdict, all "
                f"{value}; plan them together once, in one sentence that carries their statements "
                "and all their verdict keys, and let each sentence for one of them plan no "
                "verdict, only its reason"
            )
    return out


def point_not_last_problems(
    sentences: list[tuple[str, str, list[str]]], story: StoryNeeds | None
) -> list[str]:
    """The Conclusion says the main point once, last: a sentence before the last that carries it
    says it twice, and the last one could only say it again. Held for the plan and for the text,
    so a rewrite of the written Conclusion cannot open on the point as well. ``sentences``:
    where each stands, its role and its statements, in order."""
    if story is None or not story.message:
        return []
    return [
        f"{where}: the Conclusion says the main point once, in its last sentence; this sentence "
        f"(role {role}) carries {story.message} too: open on the claims with their verdicts "
        "instead"
        for where, role, statements in sentences[:-1]
        if story.message in statements
    ]


def written_plan_problems(
    section_id: str, sentences: list[tuple[str, Sentence]], frame: Frame
) -> list[str]:
    """The rules a paragraph's plan is held to, held to the paragraph as written: a rewrite made
    after the plan was checked (a whole-paper reading, a verifier's fix) can merge, move or add
    sentences, and the text must keep what the plan kept. ``sentences``: each sentence of the
    section with its id, in order."""
    from logos_writing import patterns

    by_paragraph: dict[str, list[Sentence]] = {}
    for where, s in sentences:
        by_paragraph.setdefault(where.rsplit(".s", 1)[0], []).append(s)
    types = {k: v.type for k, v in frame.statements.items()}
    claims = {k for k, t in types.items() if t in ("conclusion", "implication")}
    comparisons = {k for k, t in types.items() if t == "comparison"}
    hypothesis_of = {k: v.hypothesis_id for k, v in frame.statements.items() if v.hypothesis_id}
    pkg = frame.evidence.pkg
    components = {x.comparison_id for x in pkg.results.comparisons if x.role == "component"}
    deferred = {j.hypothesis_id for j in frame.evidence.judgements if j.verdict == "deferred"}
    checks = {
        f"LIM-{x.check_id}": x.assumption.strip().lower()
        for x in pkg.results.checks
        if x.status == "violated"
    }
    out: list[str] = []
    for pid, said in by_paragraph.items():
        statements = [list(s.statements) for s in said]
        out += patterns.claimed_twice_problems(pid, [(s.role, s.statements) for s in said], claims)
        out += patterns.hypothesis_twice_problems(pid, statements, hypothesis_of)
        out += patterns.compared_twice_problems(
            pid, [(s.statements, cite_keys(s.text)) for s in said], comparisons
        )
        out += patterns.discussed_values_problems(
            section_id,
            pid,
            [[k for k, _ in token_keys(s.text)] for s in said],
            components,
            deferred,
        )
        out += patterns.one_assumption_problems(pid, statements, checks)
        out += patterns.deferred_again_problems(pid, statements, frame.deferred_limits)
        out += patterns.same_objection_problems(pid, statements)
    if section_id == "conclusion":
        out += point_not_last_problems(
            [(where, s.role, s.statements) for where, s in sentences], frame.story
        )
    return out


#: How much of a Limitations paragraph's closing may be the words of its opening: more, and the
#: closing says the limit again instead of what it leaves of the claim.
CLOSING_FROM_OPENING = 0.4


def closing_again_problems(paragraphs: list[DraftParagraph], frame: Frame) -> list[str]:
    """A Limitations paragraph closes on what of the claim the limit leaves, in words of its own:
    a closing made mostly of the opening's words says the limit again ("limited to retained
    records from one institution" then "applies only to retained records … at this
    institution")."""
    message = frame.story.message if frame.story is not None else None

    def said(text: str) -> set[str]:
        return craft.content_words(re.sub(r"[^\w\s-]", " ", TOKEN.sub(" ", text)))

    out = []
    for p in paragraphs:
        if len(p.sentences) < 2 or not message or message not in p.sentences[-1].statements:
            continue
        closing = said(p.sentences[-1].text)
        shared = closing & said(p.sentences[0].text)
        if closing and len(shared) / len(closing) >= CLOSING_FROM_OPENING:
            out.append(
                f"{p.paragraph_id}.s{len(p.sentences)}: the closing says again the opening's words "
                f"({', '.join(sorted(shared))}); say what the limit leaves of the claim in words "
                "of its own: what the claim can and cannot be read as now"
            )
    return out


def twice_word_for_word_problems(sentences: list[tuple[str, Sentence]]) -> list[str]:
    """No sentence stands twice word for word, whoever wrote it: two copies of code's own
    sentence are as much a repeat as two of the writer's."""
    first: dict[str, str] = {}
    out = []
    for where, s in sentences:
        key = " ".join(s.text.split()).lower()
        if key in first:
            out.append(f"{where}: says word for word what {first[key]} says; say it once")
        else:
            first[key] = where
    return out


def story_contract_problems(
    section_id: str,
    paragraphs: list[ParagraphContract],
    story: StoryNeeds,
    types: dict[str, str] | None = None,
) -> list[str]:
    """The Introduction poses the problem and ends on the main point (context, condition,
    consequence, response); the Conclusion states the point, then the research it leaves open,
    and ends on what the study learned (16.3, 16.4, 16.8). ``types``: each statement's type."""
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
    if story.message:
        # A sentence planned with the role point is held to say the main point when it is written,
        # in every section: planned for another statement, it can never be written right (an
        # objection's answer given the role point in the Discussion was rebuilt three times and
        # failed the same rule each time).
        out += [
            f"paragraph {pid}: the role point is the paper's main point {story.message}; plan "
            f"this sentence, which carries {', '.join(plan.statements) or 'no statement'}, with "
            "the role of what it does here (topic, evidence, qualification, summary)"
            for pid, plan in plans
            if plan.role == "point" and story.message not in plan.statements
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
        # The claims with their verdicts, the research it leaves open, and last what the study
        # learned for the question it asked: the main point, said once, in the words of that
        # question, which the paper ends on, never a limit or a question left open (The Craft of
        # Research, 16.8; Schimel, 9.2.3, 9.3). That research is a specific question the
        # results raise, carried by its statement, never a bare call for more work (Schimel,
        # 9.1.1). The
        # implication is the Discussion's, said once with the conditions of its use: the
        # Conclusion says it in no sentence.
        out += point_not_last_problems(
            [(f"paragraph {pid}", plan.role, plan.statements) for pid, plan in plans], story
        )
        further = first("further_research")
        if story.further and further is None:
            out.append(
                f"plan a sentence with the role further_research, carrying one of {story.further}"
            )
        elif further is not None and not set(story.further) & set(plans[further][1].statements):
            out.append(f"the further_research sentence carries {story.further}")
        if further is not None and plans and further == len(plans) - 1:
            out.append(
                "the Conclusion gives the claims with their verdicts, then the research it leaves "
                "open, and ends on what the study learned, in that order"
            )
        out += [
            f"paragraph {pid}: the Conclusion has no {plan.role} sentence: the implication is "
            "the Discussion's, said once with the conditions of its use; end the Conclusion on "
            "what the study learned for its question"
            for pid, plan in plans
            if plan.role == "significance"
        ]
        out += [
            f"paragraph {pid}: the Conclusion carries no implication ({', '.join(said)}): the "
            "Discussion says it once, with the conditions of its use; end on what the study "
            "learned for the question it asked (role summary, carrying the main point)"
            for pid, plan in plans
            if (said := [x for x in plan.statements if (types or {}).get(x) == "implication"])
        ]
        last = plans[-1][1] if plans else None
        if story.message and (
            last is None or last.role != "summary" or story.message not in last.statements
        ):
            out.append(
                "the Conclusion's last sentence says what the study learned for the question it "
                f"opened with: role summary, carrying {story.message} (and the question), in "
                "words of the question; the paper ends on what was learned, never on a limit, a "
                "question left open or the implication again"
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
    shown_next: bool = False,
) -> list[str]:
    """A consequence names who cannot do what in the words of its premise, and no one the
    premise does not name. The Introduction's main point holds two of the paper's key terms; the
    Conclusion's is more specific, with a result's mark (16.6, 16.8.1): in the point, or in the
    evidence sentence right after it (``shown_next``), since a result is printed once in a
    section and the point then names it in words. The Introduction states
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
        condition = MISSING.search(TOKEN.sub(" ", s.text))
        # The decision is the consequence's own words that the question does not hold: the
        # condition may name what is compared, never who decides what again.
        held = [x for x in (story.condition, story.message) if x]
        asked = own_words(
            " ".join((statements or {})[x].text if x in (statements or {}) else x for x in held)
            + f" {MODALS}"
        )
        said = own_words(condition[1]) & (words - asked) if condition and words else set()
        if len(said) >= RESTATED_CONDITION:
            out.append(
                f"{where}: the condition after “Without” says again what the clause after it "
                f"says ({', '.join(sorted(said))}), so the sentence says one thing twice: name "
                "there what is not yet known, in the question's words (what is compared, on what "
                "measure, for whom), and leave who cannot do what to the clause after it"
            )
        remote = [m for m in REMOTE.findall(s.text) if m.lower() not in story.consequence.lower()]
        if remote:
            out.append(
                f"{where}: “{remote[0]}” is not in the consequence span; name only who it names"
            )
    if (
        where.startswith("conclusion")
        and story.message
        and story.message in s.statements
        and (act := CALL_TO_ACT.search(TOKEN.sub(" ", s.text)))
    ):
        out.append(
            f"{where}: the Conclusion ends on what was learned, the main point in the words of "
            f"the question, never on what someone “{act[0]}” do: what the result lets a reader "
            "do is the implication, said once, at the end of the Discussion"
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
    if (
        s.role == "point"
        and where.startswith("conclusion")
        and not TOKEN.search(s.text)
        and not shown_next
    ):
        out.append(
            f"{where}: the Conclusion's main point is more specific than the Introduction's: give "
            "the main result with its mark, in the point or in the evidence sentence right after it"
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
            f"{where}: state the point itself (“adding the inputs lowered the error …”), never "
            "that it is the point"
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
        # A question left open is a hypothesis the Methods introduced by its label: the reader
        # knows it by that label, so the sentence names it ("… (H5)").
        if (
            s.role == "further_research"
            and st is not None
            and st.type == "hypothesis"
            and HYPOTHESIS_LABEL.fullmatch(sid)
            and not re.search(rf"(?<![\w-]){re.escape(sid)}(?![\w-])", TOKEN.sub(" ", s.text))
        ):
            out.append(
                f"{where}: name the open question {sid} by its label, as the Methods introduced "
                f"it (“… ({sid})”)"
            )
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


#: Words that point at what a text names without saying anything of it ("these splits" are the
#: splits): two limits that differ only in them say the same limit.
POINTING = "these those its their our"


def adds_nothing(text: str, said: str) -> bool:
    """Whether ``text`` says nothing ``said`` does not: it has content words, and ``said`` holds
    every one of them (a limit said again in other function words)."""
    words = own_words(text) - own_words(POINTING)
    return bool(words) and words <= own_words(said)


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


#: Words that say a value is a measure without saying which, or that the study reported it.
MEASURE_WORDS = "metric measure measured score reported"


def measure_only_problems(where: str, text: str, frame: Frame) -> list[str]:
    """A qualifier that only names the measure ("for the mean absolute error") limits nothing: the
    claim names its measure already. The scope a qualifier gives is a condition the claim holds
    under, said after the claim, never the measure said again before it."""
    words = own_words(text)
    spec = frame.evidence.pkg.protocol.specification
    names = own_words(" ".join(f"{m.name} {m.metric_id.replace('_', ' ')}" for m in spec.metrics))
    if not words or not words & names or words - names - own_words(MEASURE_WORDS):
        return []
    return [
        f"{where}: “{text.strip()}” only names the measure, which the claim names already: a "
        "qualifier is a condition the claim holds under (“within the evaluated splits”, "
        "“assuming …”); leave the measure to the claim"
    ]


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
#: A call to act: what a sentence tells someone to do ("the team should assess …").
CALL_TO_ACT = re.compile(r"\b(?:should|must|ought to|needs? to|recommend\w*)\b", re.I)
#: The condition of a consequence: what is missing, from "Without" to its clause's end.
MISSING = re.compile(r"\bwithout\b([^,;]+)", re.I)
#: How many of the consequence's own words make its condition say the consequence again
#: ("Without knowing whether the list can support that decision, the team cannot decide whether
#: it can rely on the list").
RESTATED_CONDITION = 2
MODALS = "can could should may might must will would"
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
#: What stands right before a verdict mark in a sentence that says whose verdict it is.
VERDICT_VERB = re.compile(r"\b(?:was|were|is|are|remained|remains)\s*$", re.I)


def bare_verdict(text: str) -> bool:
    """A verdict mark with no verb before it says nothing of any hypothesis ("…; not shown")."""

    def said(before: str) -> bool:
        # The verb, or the verb and one word that qualifies it ("H2 and H4 were both …").
        return bool(
            VERDICT_VERB.search(before)
            or VERDICT_VERB.search(re.sub(r"\s*\b[a-z]+\s*$", " ", before))
        )

    return any(
        m[1].endswith(".verdict") and not said(text[: m.start()]) for m in TOKEN.finditer(text)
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
    """Each result said once in a section, and no more than two of a section's sentences opening
    alike, in the paper as it stands after every edit."""
    out = []
    for sec in paper.sections:
        sentences = [
            (f"{q.paragraph_id}.s{i}", x)
            for q in sec.paragraphs
            for i, x in enumerate(q.sentences, start=1)
        ]
        out += said_once_problems(sec.section_id, sentences, frame)
        out += same_opening_problems(sentences, frame)
    return out


def exhibit_claim_problems(paper: Paper, frame: Frame | None = None) -> list[str]:
    """Evidence never speaks for itself: the first sentence that names a figure or table says
    what the reader should see in it. It carries a statement, or a sentence before it in the same
    paragraph does. The Data and the Methods, which say the record and carry no statement, say it
    by a value the exhibit shows ("They differ in size, from 997 to 48,839 rows (Table 1)")."""
    from logos_writing.verbalize import CODE_SECTIONS

    exhibits = frame.shown if frame is not None else {}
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
                    told = sec.section_id in CODE_SECTIONS and any(
                        k in exhibits.get(key, ()) for k, _ in token_keys(s.text)
                    )
                    if not (claimed or told):
                        out.append(
                            f"{p.paragraph_id}.s{i}: {{{{{key}}}}} is first named without a "
                            "claim; say what the reader should see in it, in a sentence that "
                            "carries a statement, at or before the pointer"
                        )
    return out


def unify_scales(paper: Paper, frame: Frame) -> Paper:
    """One scale per value: a value printed as a percentage in one place and as a fraction in
    another reads as two values. Code picks the scale, as it prints the value: the one a
    code-written sentence uses, which nothing changes and the check holds the rest to
    (``scale_problems``), else the scale of the tables, else the first in reading order. Model
    text takes that scale; code-written sentences are never touched."""
    in_tables = {k for t, keys in frame.shown.items() if t.startswith("tab:") for k in keys}
    uses: dict[str, list[tuple[bool, bool]]] = {}  # key -> (as a percentage, written by code)
    texts = [(paper.title, False), (paper.abstract, False)]
    texts += [(s.text, frame.trusted(s)) for _, s in paper.sentences()]
    for text, by_code in texts:
        for key, form in token_keys(text):
            if not key.startswith(("fig:", "tab:")):
                uses.setdefault(key, []).append((form == "pct", by_code))
    # A value of a metric is one quantity with the metric's means: when the tables print those
    # as fractions, every value of the metric prints as a fraction too.
    metric_of = {
        d.descriptive_id: d.metric_id
        for d in frame.evidence.pkg.results.descriptives
        if d.metric_id
    }
    tabled = {metric_of[k] for k in in_tables if k in metric_of}
    target: dict[str, bool] = {}
    for key, seen in uses.items():
        own = next((pct for pct, by_code in seen if by_code), None)
        if own is None and metric_of.get(key) in tabled and any(pct for pct, _ in seen):
            target[key] = False
            continue
        if len({pct for pct, _ in seen}) < 2:
            continue
        entry = frame.ledger.get(key)
        if own is not None:
            target[key] = own
        elif key in in_tables or entry is None or entry.kind != "share":
            target[key] = False
        else:
            target[key] = seen[0][0]
    if not target:
        return paper

    def rescale(text: str) -> str:
        def one(m: re.Match) -> str:
            key, form = m[1], m[2]
            # an interval takes the scale of its value
            pct = target.get(key, target.get(_result(key)))
            if pct is None or (form == "pct") == pct:
                return m[0]
            return f"{{{{{key}|pct}}}}" if pct else f"{{{{{key}}}}}"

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
#: The unit a method resamples, the article before it left out ("over the courses of each test
#: set" resamples courses).
UNIT_OF = re.compile(r"\b(?:over|by) (?:the )?(?:test )?([a-z]+)", re.I)


def _unit(word: str) -> str:
    w = word.lower()
    return w[:-1] if w.endswith("s") and not w.endswith("ss") and len(w) > 3 else w


def resample_unit_problems(text: str, frame: Frame) -> list[str]:
    """An interval is said to be resampled by the unit its comparison resampled: the main
    interval of a result that resampled students is not "course-resampled" when another
    comparison holds the course-level one. Each value is read with the unit said nearest to it:
    "the student-level estimate was {{A1}}; the course-level one was {{A1-course}}" and "its
    student-level interval is {{A1.ci}}, while its course-level interval is {{A1-course.ci}}"
    say both rightly."""
    out: list[str] = []
    for clause in re.split(r"(?<=[.!?])\s+|;", text):
        out += _resample_unit_problems(clause, frame)
    return list(dict.fromkeys(out))


def _resample_unit_problems(text: str, frame: Frame) -> list[str]:
    pkg = frame.evidence.pkg
    units = {_unit(u.name) for u in pkg.protocol.specification.units}
    spoken = [
        (m.start(), u)
        for m in UNIT_SAID.finditer(text)
        if (u := _unit(next(g for g in m.groups() if g))) in units
    ]
    if not spoken:
        return []
    comps = {c.comparison_id: c for c in pkg.results.comparisons}
    marks = [(m.start(), m[1].split(".")[0]) for m in TOKEN.finditer(text)]

    def unit_of(c) -> str | None:
        m = UNIT_OF.search(c.method or "")
        return _unit(m[1]) if m else None

    def said_for(at: int) -> str | None:
        """The unit said for the value at ``at``: the nearest said before it ("the
        course-level interval {{A1-course.ci}}"), else the next one after it with no value
        between ("{{A1.ci}} is student-level")."""
        before = [u for pos, u in spoken if pos < at]
        if before:
            return before[-1]
        after = next(((pos, u) for pos, u in spoken if pos > at), None)
        if after and not any(at < pos < after[0] for pos, _ in marks):
            return after[1]
        return None

    out = []
    for at, key in marks:
        c = comps.get(key)
        has = unit_of(c) if c else None
        unit = said_for(at)
        if has is None or unit is None or unit == has:
            continue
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


# ---------- a section written free inside its plan (spec 15, 5.6) ----------
#: The stage's own words for an implication said without the condition its use rests on.
UNTESTED_USE = untested_use_problems("", {TIME_SPLIT: None})[0]


def conditions_said(paragraph: DraftParagraph) -> set[str]:
    """The statements of a paragraph whose condition a sentence of it states: the sentence that
    states it answers for every other sentence of the paragraph that carries the same
    statement, as an author says a condition once where the implication is said."""
    return {
        x
        for s in paragraph.sentences
        if LATER_CONDITION.search(strip_marks(s.text))
        for x in s.statements
    }


def said_on_condition(problems: list[str], paragraph: DraftParagraph, n: int) -> list[str]:
    """``problems`` of sentence ``n`` of ``paragraph`` (from 1) without a missing condition
    another sentence of the paragraph states for a statement they share."""
    s = paragraph.sentences[n - 1]
    others = DraftParagraph(
        paragraph_id=paragraph.paragraph_id,
        sentences=[x for i, x in enumerate(paragraph.sentences, start=1) if i != n] or [s],
    )
    if not set(s.statements) & conditions_said(others) or len(paragraph.sentences) < 2:
        return problems
    return [p for p in problems if not p.endswith(UNTESTED_USE)]


def free_sections(paper: Paper) -> set[str]:
    """The sections of ``paper`` written free: every paragraph is the writer's own."""
    return {
        s.section_id
        for s in paper.sections
        if s.paragraphs and all(free_paragraph(p.paragraph_id) for p in s.paragraphs)
    }


def _names(label: str, text: str) -> bool:
    return re.search(rf"(?<![A-Za-z0-9]){re.escape(label)}(?![A-Za-z0-9])", text) is not None


def free_shape_problems(paper: Paper, section_id: str, frame: Frame) -> list[str]:
    """What a plan keeps that a section written free must keep without one: a paragraph
    develops its point (one sentence does not); a verdict is said in one sentence of a section,
    and later sentences rely on it; a hypothesis is named by its label only where the paper has
    given the label (the reader met it before, or the sentence gives it in brackets)."""
    sec = paper.section(section_id)
    if sec is None:
        return []
    paragraphs = sec.paragraphs
    out = [
        f"paragraph {p.paragraph_id}: one sentence does not develop a point; say it in the "
        "paragraph whose point it serves"
        for p in paragraphs
        if len(p.sentences) < 2 and len(paragraphs) > 1
    ]
    said: dict[str, str] = {}
    for p in paragraphs:
        for n, s in enumerate(p.sentences, start=1):
            where = f"{p.paragraph_id}.s{n}"
            for key in dict.fromkeys(k for k, _ in token_keys(s.text) if k.endswith(".verdict")):
                if said.setdefault(key, where) != where:
                    out.append(
                        f"{where}: {key} is said already at {said[key]}; a verdict is said in one "
                        "sentence of a section, and a later sentence relies on it"
                    )
    labels = sorted({x.hypothesis_id for x in frame.statements.values() if x.hypothesis_id})
    order = [s.section_id for s in paper.sections]
    met = " ".join(
        strip_marks(p.text) for s in paper.sections[: order.index(section_id)] for p in s.paragraphs
    )
    given = {x for x in labels if _names(x, met)}
    for p in paragraphs:
        for n, s in enumerate(p.sentences, start=1):
            bare = strip_marks(s.text)
            given |= {x for x in labels if f"({x})" in bare}
            out += [
                f"{p.paragraph_id}.s{n}: “{label}” is a label the reader has not met here; say "
                "the hypothesis in the words of the field"
                for label in labels
                if label not in given and _names(label, bare)
            ]
    return out


#: A study's mark in a sentence.
_CITED = re.compile(r"\[@[^\]]*\]")


def free_cite_problems(paragraphs: list[DraftParagraph], frame: Frame) -> list[str]:
    """What a plan's citations ask, read off sentences the writer divided: a study a sentence
    names is cited there by its mark, and a statement that rests on studies is said by a
    sentence that cites one of them."""
    out = []
    cited_for: dict[str, set[str]] = {}
    for p in paragraphs:
        for n, s in enumerate(p.sentences, start=1):
            keys = set(cite_keys(s.text))
            for x in s.statements:
                cited_for.setdefault(x, set()).update(keys)
            bare = strip_marks(_CITED.sub(" ", s.text))
            for source in frame.sources:
                family = source.authors[0].split(",")[0].strip() if source.authors else ""
                if (
                    family
                    and source.key not in keys
                    and re.search(rf"\b{re.escape(family)}\b", bare)
                ):
                    out.append(
                        f"{p.paragraph_id}.s{n}: names {family} without the study's mark: a study "
                        f"a sentence names is cited there by its mark [@{source.key}]"
                    )
    for x, keys in cited_for.items():
        rests = set(frame.statements[x].sources) if x in frame.statements else set()
        if rests and not rests & keys:
            out.append(
                f"no sentence that says {x} cites a study it rests on ({sorted(rests)}): cite by "
                "mark where the statement is said"
            )
    return out
