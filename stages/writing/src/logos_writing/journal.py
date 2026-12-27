"""The target journal, and the writing contract the frozen claims are written under.

A **journal profile** holds what the writing stage needs of a journal: sections and their
lengths, the abstract, the citation style and the LaTeX class. Only a generic profile exists;
the journal stages (choosing a journal and measuring its published papers) will supply profiles
of this shape, with the habits of the journal beside its rules.

The **writing contract** turns the profile into rules for these claims: where each statement type
goes, how each part of an argument is written, the moves of each section and the sentence rules.
The section moves and sentence rules follow Gastel and Day, *How to Write and Publish a Scientific
Paper* (9th ed., 2022); a journal's own rules override them.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any, Literal

from pydantic import BaseModel, Field

from logos_writing.argument import rested_on


class SlotTemplate(BaseModel):
    """One part of a section's frame, as data: the move a paragraph there makes and the
    statements it takes. The paper's skeleton is these templates filled from the run."""

    name: str
    moves: list[str]  # the paragraph makes one of these
    #: The statement types it takes; "main_point" is the story's main point, "intended_use" the
    #: standard statements of the model's use (``BOUNDS_USE``).
    takes: list[str]
    #: "one": one slot; "hypothesis": one slot for each tested hypothesis, in the plan's order;
    #: "statement": one slot for each statement it takes.
    each: Literal["one", "hypothesis", "statement"] = "one"
    #: Notes only with (True) or without (False) analyses of their own; None for any.
    analysed: bool | None = None
    #: Notes of exploratory analyses only (True) or of planned ones only (False); None for any.
    exploratory: bool | None = None
    #: Left out when the reader already knows the problem (The Craft of Research, 16.6).
    unless_known: bool = False
    #: Statement types that open the slot's paragraph when they back the claim it argues for,
    #: the claim then closing it (11.5, 12.1.4).
    opens_with: list[str] = Field(default_factory=list)
    #: All its statements in one paragraph of their own.
    together: bool = False
    #: The section's first paragraph.
    first: bool = False
    #: Where the convention comes from.
    source: str


class SectionSpec(BaseModel):
    section_id: str = Field(pattern=r"^[a-z][a-z_]*$")
    heading: str
    required: bool
    words: tuple[int, int]
    guidance: str
    moves: list[str]  # the moves a section makes, in order
    tense: str  # the tense rule of the section
    #: The section's frame, in order; empty when the profile fixes none.
    slots: list[SlotTemplate] = Field(default_factory=list)
    #: The section is one paragraph.
    single_paragraph: bool = False
    #: The section says what the results mean and does not report them: it names a result in
    #: words and prints no value another section reports (Gastel and Day, ch. 13: "you
    #: discuss—you do not recapitulate—the results"). A Conclusion says what the findings show.
    recalls_results: bool = False
    #: The most sentences of a role the section holds; what goes beyond is said where its own
    #: section says it.
    most: dict[str, int] = Field(default_factory=dict)
    #: Where the section's moves come from, when a source names them.
    moves_source: str = ""


class SubmissionRequirement(BaseModel):
    """One thing a journal asks of a submission, in the journal stage's own words."""

    req_id: str
    text: str
    #: "code": a gate checks it; "editor": the desk's editor answers it with evidence.
    check: Literal["code", "editor"]
    #: Whether rewriting can meet it (a structured abstract can; a fee paid cannot).
    fixable_by_writing: bool


class JournalProfile(BaseModel):
    profile_id: str
    name: str
    article_type: str
    #: How the paper tells its story (Schimel, 4.2, 7.3): straight OCAR, whose Introduction
    #: ends on its challenge; telegraphed OCAR, whose full Introduction then gives a brief
    #: overview of the conclusions ("In this paper we show ..."), for readers who screen papers
    #: quickly yet want to see the argument develop; or a general journal's LDR, which leads with
    #: the answer.
    structure: Literal["OCAR", "telegraphed OCAR", "LDR"] = "telegraphed OCAR"
    abstract_words: tuple[int, int]
    abstract_form: Literal["paragraph", "structured"] = "paragraph"
    #: How the journal writes counts, when it fixes a style; None leaves it to the settings.
    numbers: Literal["cse", "default"] | None = None
    #: How the journal names intervals and capitalises headings, when it fixes them.
    interval_label: Literal["interval", "CI"] | None = None
    heading_case: Literal["sentence", "title"] | None = None
    #: What the journal says of its readers: the fields of the story's reader it fixes.
    reader: dict[str, Any] = Field(default_factory=dict)
    sections: list[SectionSpec]
    citation_style: Literal["author_year", "numeric"]
    #: The most sources one bracket cites; more is a pile of citations the reader cannot tell
    #: apart (four unless the journal says otherwise).
    cites_per_bracket: int = 4
    #: The length in words at which the journal sets a quotation as a block: 40 in APA style
    #: unless the journal says otherwise; a sentence quotes fewer.
    quote_words: int = 40
    documentclass: str
    class_options: list[str]
    #: What the journal's papers usually do; empty until a journal profile is measured.
    habits: dict[str, str] = Field(default_factory=dict)
    #: What the journal stages read of the journal: its aims and scope, the article types it
    #: takes, what a submission must hold and the criteria its editors publish. None or empty
    #: until a journal is chosen; the desk then checks no journal fit.
    aims_scope: str | None = None
    article_types: list[str] = Field(default_factory=list)
    submission_requirements: list[SubmissionRequirement] = Field(default_factory=list)
    editorial_criteria: list[str] = Field(default_factory=list)
    source_url: str | None = None
    #: Whether the profile fixes the structure (its rule then wins over the researcher's
    #: choice). None: a journal's measured profile fixes it and the generic one does not; a
    #: profile built from the Writing Bank sets False, since the bank states no structure.
    structure_fixed: bool | None = None
    #: Whether the Introduction holds the paper's only review of prior work, its section of
    #: related work taken in (``with_review_in_introduction``).
    review_in_introduction: bool = False
    #: What the frame tells the researcher about where the profile comes from, when it is not
    #: the generic one (the bank release and how much of it is still a draft: logos spec 11,
    #: WB-104).
    note: str | None = None
    #: Where each format field comes from, by field: the bank with its source, or the settings
    #: when the journal does not say (WB-306). Empty for the generic profile.
    sources: dict[str, str] = Field(default_factory=dict)

    def section(self, section_id: str) -> SectionSpec | None:
        return next((s for s in self.sections if s.section_id == section_id), None)

    @property
    def point_position(self) -> Literal["point", "launch"]:
        """Where the Introduction resolves its problem (The Craft of Research, 16.4): with the
        main point, as telegraphed OCAR and LDR do; or, in straight OCAR, with a launching point
        that frames the challenge, the point then said in the Conclusion."""
        return "launch" if self.structure == "OCAR" else "point"

    @property
    def total_words(self) -> tuple[int, int]:
        body = [s for s in self.sections if s.required]
        return sum(s.words[0] for s in body), sum(s.words[1] for s in self.sections)


BOOTH = "Booth et al., The Craft of Research (4th ed.)"
GASTEL = "Gastel and Day, How to Write and Publish a Scientific Paper (9th ed., 2022)"
#: Written for health prediction models; borrowed here for its reporting order.
TRIPOD = "TRIPOD+AI (Collins et al., BMJ 2024;385:e078378)"
SWALES = "Swales, Genre Analysis: English in Academic and Research Settings (1990)"
#: The study's own locked plan, as the evidence package carries it.
PROTOCOL = "the locked protocol"

#: The generic frame is no journal's measured habit. Each slot names where it comes from: The
#: Craft of Research for the Introduction and the Conclusion, Gastel and Day for the Results and
#: the Discussion, the TRIPOD+AI items they match, and the study's locked protocol for what the
#: plan itself fixes. A measured journal profile replaces it.
GENERIC = JournalProfile(
    profile_id="generic",
    name="Generic empirical research article",
    article_type="research article",
    abstract_words=(150, 250),
    sections=[
        SectionSpec(
            section_id="introduction",
            heading="Introduction",
            required=True,
            words=(450, 900),
            guidance="A funnel from broad to narrow: the problem and why it matters, a selective "
            "review that ends in the gap, the question and objective in one recognisable "
            "sentence, the approach in brief, and the contributions.",
            moves=["territory", "niche", "occupy", "approach", "contributions"],
            moves_source=f"{SWALES}, the Create a Research Space model: establishing a territory, "
            "establishing a niche, occupying the niche",
            tense="Present for established knowledge; past for what this study did.",
            # The profile's own reading of "the approach in brief": one method sentence, the rest
            # in Data and Methods; no summary, since the Introduction ends on its main point.
            most={"method": 1, "summary": 0},
            slots=[
                SlotTemplate(
                    name="context",
                    moves=["territory"],
                    takes=["background"],
                    unless_known=True,
                    source=f"{BOOTH}, 16.2 (context), 16.6 (omitted when the problem is well "
                    f"known); {TRIPOD}, item 3a (background)",
                ),
                SlotTemplate(
                    name="condition",
                    moves=["niche"],
                    takes=["gap"],
                    source=f"{BOOTH}, 16.3 (condition and consequence)",
                ),
                SlotTemplate(
                    name="response",
                    moves=["occupy", "approach"],
                    takes=["question", "objective", "hypothesis"],
                    source=f"{BOOTH}, 16.4 (response); {TRIPOD}, item 4 (objectives)",
                ),
            ],
        ),
        SectionSpec(
            section_id="related_work",
            heading="Related work",
            required=False,
            words=(250, 700),
            guidance="Prior work grouped by theme; each group says what the sources show and how "
            "this study differs. Aim a criticism at the work, never the people: “the analysis "
            "did not examine”, never “the authors failed to”.",
            moves=["theme", "comparison"],
            tense="Present for what a source shows; past for the attribution verb.",
        ),
        SectionSpec(
            section_id="data",
            heading="Data",
            required=True,
            words=(250, 600),
            guidance="Source and licence, the population and why the sample stands for it, the "
            "outcome and its distribution, exclusions and missing values, and the inputs known at "
            "the decision point.",
            moves=["source", "population", "outcome", "exclusions", "inputs"],
            tense="Past.",
        ),
        SectionSpec(
            section_id="methods",
            heading="Methods",
            required=True,
            words=(400, 900),
            guidance="Enough detail for a competent reader to repeat the study: design, models "
            "and baselines, splits and tuning, metrics and why they fit, the planned analyses "
            "with their decision rules, when the plan was locked, every deviation, and the "
            "software. No results here.",
            moves=[
                "design",
                "models",
                "evaluation",
                "analysis",
                "lock_and_deviations",
                "reproducibility",
            ],
            tense="Past; the passive voice is acceptable here.",
        ),
        SectionSpec(
            section_id="results",
            heading="Results",
            required=True,
            words=(400, 1000),
            guidance="The findings in the order of the hypotheses: each with its estimate, "
            "interval and verdict, an inconclusive one as fully as a supported one; then "
            "robustness; then exploratory analyses, marked. Do not repeat in words what a table "
            "shows: name the point and put the exhibit in brackets. No interpretation.",
            moves=["overview", "hypotheses", "robustness", "exploratory"],
            tense="Past; present only for what a table or figure shows.",
            slots=[
                SlotTemplate(
                    name="overview",
                    moves=["overview"],
                    takes=["note"],
                    analysed=False,
                    source=f"{GASTEL}, ch. 12, Content of the Results (an overall description, "
                    f"then the data); {TRIPOD}, items 20 and 23a (participants; performance with "
                    "intervals)",
                ),
                SlotTemplate(
                    name="hypothesis",
                    moves=["hypotheses"],
                    takes=["finding"],
                    each="hypothesis",
                    together=True,
                    source=f"{PROTOCOL}: every planned hypothesis with its verdict, in the plan's "
                    f"order; {GASTEL}, ch. 12 (follow the field's order for results)",
                ),
                SlotTemplate(
                    name="robustness",
                    moves=["robustness"],
                    takes=["note"],
                    analysed=True,
                    exploratory=False,
                    source=f"{PROTOCOL}: a robustness check the protocol plans for an analysis "
                    "is reported after the planned results and before the exploratory ones",
                ),
                SlotTemplate(
                    name="exploratory",
                    moves=["exploratory"],
                    takes=["note"],
                    analysed=True,
                    exploratory=True,
                    source=f"{PROTOCOL}: an analysis added after the lock is reported as "
                    "exploratory, after and apart from the planned ones",
                ),
            ],
        ),
        SectionSpec(
            section_id="discussion",
            heading="Discussion",
            required=True,
            recalls_results=True,
            words=(300, 800),
            guidance="An inverted funnel: answer the question the Introduction asked, compare with "
            "prior work and why it differs, the implications, the strengths, open questions, and "
            "a closing paragraph on why the work matters. Discuss; do not restate the results.",
            moves=[
                "answer",
                "comparison",
                "implications",
                "strengths",
                "open_questions",
                "so_what",
            ],
            tense="Past for this study's results; present for published knowledge and for the "
            "generalisations drawn.",
            slots=[
                SlotTemplate(
                    name="answer",
                    moves=["answer"],
                    takes=["main_point", "warrant"],
                    first=True,
                    source=f"{GASTEL}, ch. 13, Components of the Discussion (the discussion "
                    "says what the findings say about the questions, first the main findings); "
                    f"{TRIPOD}, item 25 (interpretation); {BOOTH}, 11.5 (knowing when to state "
                    "a warrant), when no reason's paragraph can open on it",
                ),
                SlotTemplate(
                    name="reason",
                    moves=["answer"],
                    takes=["finding"],
                    each="hypothesis",
                    together=True,
                    opens_with=["warrant"],
                    source=f"{BOOTH}, 13.3.1 (each reason supporting the main claim is the point "
                    "of a section of its own); 12.1.4 and 11.5 (a warrant stated before its "
                    "reason and claim)",
                ),
                SlotTemplate(
                    name="conclusion",
                    moves=["answer"],
                    takes=["conclusion"],
                    each="statement",
                    together=True,
                    opens_with=["warrant"],
                    source=f"{GASTEL}, ch. 13, Components of the Discussion (the discussion "
                    "says what the findings say about the questions, the main findings first); "
                    f"{BOOTH}, 12.1.4 (a warrant stated before its claim)",
                ),
                SlotTemplate(
                    name="acknowledgment",
                    moves=["strengths", "open_questions"],
                    takes=["acknowledgment"],
                    each="statement",
                    together=True,
                    source=f"{BOOTH}, 10.3 (deciding what to acknowledge); 10.4 (responses as "
                    "subordinate arguments)",
                ),
                SlotTemplate(
                    name="implications",
                    moves=["implications", "so_what"],
                    takes=["implication", "intended_use"],
                    together=True,
                    source=f"{GASTEL}, ch. 13, Components of the Discussion (implications and "
                    f"applications); {TRIPOD}, items 27a-27c (usability and next steps)",
                ),
            ],
        ),
        SectionSpec(
            section_id="limitations",
            heading="Limitations",
            required=True,
            recalls_results=True,
            words=(150, 500),
            # The hypotheses the protocol put off are no limit of the Limitations: the Methods say
            # why each waited, the Conclusion asks each again (a "deferred" move here asked the
            # planner for a paragraph no statement could fill once they left the section).
            guidance="Each limit and its bearing on the conclusions: scope, data, design and "
            "analysis, and the conditions the evidence holds under.",
            moves=["scope", "data", "design", "conditions"],
            tense="Present for what limits the conclusions; past for what was done.",
        ),
        SectionSpec(
            section_id="conclusion",
            heading="Conclusion",
            required=True,
            recalls_results=True,
            words=(100, 300),
            guidance="One paragraph a reader can take alone: what was done, what was found, what "
            "it means, and the next step.",
            moves=["summary", "next_step"],
            tense="Past for what was done and found; present for what it means.",
            # One paragraph is this profile's own choice; the order inside it (main point, new
            # significance, more research) is The Craft of Research, 16.8.
            single_paragraph=True,
        ),
    ],
    citation_style="author_year",
    documentclass="article",
    class_options=["11pt", "a4paper"],
)

#: What the frame tells the researcher of it.
REVIEW_NOTE = (
    "This paper joins several studies: its Introduction holds the review of prior work, and "
    "there is no section of related work."
)


def with_review_in_introduction(profile: JournalProfile) -> JournalProfile:
    """The profile with its prior work reviewed in the Introduction alone: the Introduction keeps
    its own moves (its niche says what prior studies report before the gap), takes the guidance
    and the words of the section it takes in, and that section goes. The venue's own order and
    every other section stay as they are."""
    intro, related = profile.section("introduction"), profile.section("related_work")
    if intro is None or related is None:
        return profile
    joined = intro.model_copy(
        update={
            "words": (
                intro.words[0] + (related.words[0] if related.required else 0),
                intro.words[1] + related.words[1],
            ),
            "guidance": f"{intro.guidance} It is the paper's only review of prior work: "
            f"{related.guidance}",
        }
    )
    return profile.model_copy(
        update={
            "sections": [joined if s is intro else s for s in profile.sections if s is not related],
            "review_in_introduction": True,
            "note": " ".join(x for x in (profile.note, REVIEW_NOTE) if x),
        }
    )


PROFILES = {GENERIC.profile_id: GENERIC}

#: Where each statement type is carried, first by its home section.
PLACEMENT = {
    "gap": ["introduction"],
    "question": ["introduction"],
    "objective": ["introduction"],
    "background": ["introduction", "related_work"],
    "hypothesis": ["introduction", "methods"],
    "assumption": ["methods"],
    "finding": ["results"],
    "note": ["results"],
    "conclusion": ["discussion", "conclusion"],
    "implication": ["discussion"],
    "comparison": ["discussion"],
    "limitation": ["limitations"],
    "acknowledgment": ["discussion", "limitations"],
    "warrant": ["discussion"],
}

#: The standard statements of a predictive model's intended use (who decides, what it is not for)
#: and of what a wrong flag costs: they bound the implication, so the Discussion says them with
#: it. The groups not examined stay a limitation.
BOUNDS_USE = ("LIB-use-1", "LIB-use-2", "LIB-harm-1")


def use_bounds(statements: Mapping[str, Any]) -> tuple[str, ...]:
    """The statements that bound an implication's use, so the Discussion says them with it: for
    a model that ranks people, the standard statements of its use and of a wrong flag's cost;
    for every model, the record's flags on the results the implication rests on (a weather input
    observed where only a forecast is known; flags raised after a student had stopped
    attending), which bound its use the same way. A ranking's standard statements never stand
    in for what the record found about this ranking."""
    library = tuple(x for x in BOUNDS_USE if x in statements)
    # What the implication rests on, down the argument: its conclusions, and the findings each
    # conclusion is drawn from, since a conclusion said in words prints no value of its own.
    rested, _ = rested_on(
        statements,
        [c for st in statements.values() if st.type == "implication" for c in st.links_from],
    )
    flags = tuple(
        sid
        for sid, st in statements.items()
        if st.type == "limitation"
        and any(o.startswith("flag-") for o in st.obligations)
        and set(st.keys) & rested
        and sid not in stated_as_limit(statements)
    )
    return library + flags


def stated_as_limit(statements: Mapping[str, Any]) -> set[str]:
    """The flags whose limit a condition of the evidence, or a question put off for it, says
    again: the Limitations state that threat, so the flag is said there with it, once, and the
    implication keeps only its own condition. A flag that carries the condition says both."""
    from logos_writing.blueprint import same_limit

    limits = {sid: st for sid, st in statements.items() if st.type == "limitation"}
    flags = {
        sid: st for sid, st in limits.items() if any(o.startswith("flag-") for o in st.obligations)
    }
    others = [
        st.text
        for st in limits.values()
        if getattr(st, "text", "")
        and (
            any(o.startswith("condition-") for o in st.obligations)
            or getattr(st, "hypothesis_id", None)
        )
    ]
    return {
        sid
        for sid, st in flags.items()
        if any(o.startswith("condition-") for o in st.obligations)
        or (getattr(st, "text", "") and any(same_limit(st.text, o) for o in others))
    }


def settled_deviations(pkg) -> set[str]:
    """The limitation statements of the deviations whose rerun as planned left every verdict as
    it was: such a deviation changes no claim, so it is no limit of one. The Methods say it once,
    with what was done about it, and the abstract may name it; the Limitations do not."""
    return {
        f"LIM-{d.deviation_id}"
        for d in pkg.protocol.deviations
        if (d.check is not None and d.check.results and d.check.verdicts_unchanged)
        or verdict_free(pkg, d)
    }


def deviation_analyses(pkg, dev) -> set[str]:
    """The analyses a deviation is about, by the ids its account of what went wrong, what ran
    and what was done names (its plan may name the analysis the affected one is taken from)."""
    ids = {a.analysis_id for a in pkg.analyses()}
    told = " ".join(x or "" for x in (dev.description, dev.ran, dev.remediation))
    return {a for a in ids if re.search(rf"(?<![\w-]){re.escape(a)}(?![\w-])", told)}


def verdict_free(pkg, dev) -> bool:
    """The deviation touches only analyses that decide no hypothesis (exploratory ones): whatever
    it changed, no verdict rests on it, so it changes none."""
    named = deviation_analyses(pkg, dev)
    if not named:
        return False
    by_id = {a.analysis_id: a for a in pkg.analyses()}
    return all(
        by_id[a].analysis_class != "confirmatory" and not by_id[a].hypothesis_ids for a in named
    )


#: The background that says why the study expected what its hypotheses state: read where they
#: are, before any result.
REASONS_BACKGROUND = "BG-reasons"


def homes_of(
    statement_id: str,
    statement_type: str,
    implied: bool,
    bounds: Iterable[str] = BOUNDS_USE,
    settled: Iterable[str] = (),
) -> list[str]:
    """Where a statement is carried, first by its home section. ``implied``: whether the paper
    states an implication; without one, the statements of the model's use are limits.
    ``bounds``: the statements that bound the implication's use (``use_bounds``); ``settled``:
    the limitations of the deviations that changed no verdict (``settled_deviations``), which
    the Methods carry."""
    if implied and statement_id in bounds:
        return ["discussion", "limitations"]
    if statement_id in settled:
        return ["methods"]
    if statement_id == REASONS_BACKGROUND:
        return ["introduction"]
    return PLACEMENT[statement_type]


#: Where a section's content goes when the journal has no such section.
STANDS_IN = {"conclusion": "discussion"}


def home(section_id: str, present: Iterable[str]) -> str:
    """The section that carries what belongs in ``section_id``, among the sections ``present``:
    the section itself, the one that stands in for it, or else Results."""
    here = set(present)
    if section_id in here:
        return section_id
    stand_in = STANDS_IN.get(section_id)
    return stand_in if stand_in in here else "results"


SENTENCE_RULES = [
    "Write to communicate, not to impress: subject, verb, object; short familiar words.",
    "One name per thing: use the glossary term every time, never a synonym for variety.",
    "Define an abbreviation at its first use in the body, as “long form (ABBR)”; use it "
    "only for a term that recurs; never in the title.",
    "A topic sentence opens each paragraph and states its point.",
    "Active voice and “we” where the authors acted; the passive is fine in Methods.",
    "No sentence opens with a numeral or a value.",
    "Name an exhibit in brackets after the finding: “X rose (Table 1)”.",
    "Every number with its interval; never “significant” without a test.",
    "Hedges match the evidence: no stronger, no weaker.",
    "No wordy phrases: “to”, not “in order to”; “before”, not “prior "
    "to”; drop “it should be noted that”.",
]

ARGUMENT_MAP = {
    "qualifier": "the hedge of the claim's strength, in the sentence that states it",
    "rebuttal": "the Limitations section, and a caveat beside the claim",
    "warrant": "the Methods section, as the reason the measure answers the question",
    "backing": "the citation of the source or the check that backs the warrant",
    "data": "the values, each with its interval",
}


def writing_contract(profile: JournalProfile) -> dict:
    """The contract every later step writes under. Rules of the journal win over its habits;
    with no measured habits there is no conflict to settle."""
    sections = [s.section_id for s in profile.sections]
    conflicts = [
        {"rule": k, "habit": v, "wins": "rule"}
        for k, v in profile.habits.items()
        if k in ("abstract_form",) and v != profile.abstract_form
    ]
    return {
        "profile": profile.profile_id,
        "journal": profile.name,
        "article_type": profile.article_type,
        "rules": {
            "sections": [s.model_dump(mode="json") for s in profile.sections],
            "abstract": {"words": list(profile.abstract_words), "form": profile.abstract_form},
            "citation_style": profile.citation_style,
            "words": list(profile.total_words),
        },
        "habits": profile.habits,
        "conflicts": conflicts,
        "placement": {t: [s for s in homes if s in sections] for t, homes in PLACEMENT.items()},
        "argument_map": ARGUMENT_MAP,
        "sentence_rules": SENTENCE_RULES,
    }
