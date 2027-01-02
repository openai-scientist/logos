"""The seven phases of the question Workspace, on the phase engine every kind shares.

CONTEXT, QUESTION, LITERATURE, SYNTHESIS, HYPOTHESIS, CRITIQUE, HANDOFF: each is worth something to
the study and owes the outputs that carry that worth. Each exit condition checks one output, read
by code from the study record. Only a condition that keeps an integrity rule holds a phase
(``MINIMUM``); every other one left open goes to the handoff as a limitation. ``TOOLS`` names the
agent tools shown beside each phase's work.
The Research Canvas joins the outputs across phases; it is not a phase.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from logos_data.objects import PhaseSummary, Run
from logos_data.phase_plan import (
    Criterion,
    Exit,
    Output,
    Phase,
    PhasePlan,
    Roles,
    Row,
    check,
    failed,
    not_applicable,
    passed,
    unknown,
)
from logos_data.product import sha256
from logos_data.reads import current as latest
from logos_data.record import StudyRecord
from logos_data.review import (
    ENDED,
    PERSON,
    Point,
    answerable,
    as_it_stands,
    standing,
)
from logos_data.review import open_blockers as unmet_findings
from logos_data.statements import known_of, size
from logos_question import ethics, framing, rules, studies, synthesis
from logos_question.cards import current as current_cards
from logos_question.data_view import DataView, evidence_ids, leads, meaning
from logos_question.families import NEEDS_HYPOTHESIS, outcomes
from logos_question.feasibility import feasibility, feasible, issues_for
from logos_question.objects import (
    Appraisal,
    BlindReview,
    CausalSketch,
    Challenge,
    ChallengeCheck,
    Critique,
    Decision,
    EvidenceComparison,
    EvidenceFinding,
    ExtractionLimit,
    Gap,
    Handed,
    Hypothesis,
    HypothesisCandidate,
    Intake,
    Objection,
    Protocol,
    Purpose,
    Question,
    Resolution,
    ScreeningDecision,
    SearchRun,
    SourceCard,
    Stopped,
    StudyGroup,
    Survey,
)

PLAN = PhasePlan(
    name="question",
    phases=(
        Phase(
            "context",
            "Context: understand the problem",
            "Know which decision the answer changes, what the data and the documents are about and "
            "what the study may touch: a question asked without it answers nothing anyone needs.",
            Roles(
                code=(
                    "reads the pinned data, the documents and the decisions into the context map, "
                    "and names each source it could not read"
                ),
                agent="reads the sources and states the problem in plain words",
                researcher="says what the answer is for and what each answer would change",
            ),
            (
                Output(
                    "problem",
                    "Problem Statement",
                    "what the answer is for, and what each answer leads to",
                ),
                Output(
                    "research_context",
                    "Research Context",
                    "the domain, whether the study touches sensitive data, and its ethics",
                ),
                Output(
                    "context_map",
                    "Context Map",
                    "every source the study rests on, each read, restricted or with its gap named",
                ),
            ),
            (
                Exit(
                    "goal",
                    "problem",
                    "it is known what the answer is for",
                    "Say what the answer is for: if it comes out A, what will you do; if B, what "
                    "will you do differently.",
                ),
                Exit(
                    "intake",
                    "context_map",
                    "every project document chosen in the Research Intake is in the context map",
                    "Say in the Research Intake which documents to read first.",
                ),
                Exit(
                    "pinned",
                    "context_map",
                    "the study reads the data Workspace version it pinned, and only that one",
                    "Pin the version of the data Workspace the study rests on.",
                    integrity=True,
                ),
                Exit(
                    "extracted",
                    "context_map",
                    "every document's extraction is known, with each page it could not read",
                    "Open the context: a document that could not be read says why; give it "
                    "again as text if it matters.",
                ),
                Exit(
                    "mapped",
                    "context_map",
                    "no source in the context map is stale or in conflict",
                    "Open the context: choose to move to the newer version of a stale source or "
                    "keep the one pinned.",
                ),
                Exit(
                    "domain",
                    "research_context",
                    "what the data is about is known",
                    "Say what the data is about (for example banking, health, materials).",
                ),
                Exit(
                    "sensitive",
                    "research_context",
                    "it is said whether the study touches sensitive data",
                    "Say whether the data holds sensitive information or concerns a vulnerable "
                    "group.",
                ),
                Exit(
                    "ethics",
                    "research_context",
                    "the ethics checklist is answered, when the study touches sensitive data",
                    "Read the assistant's answers to the ethics checklist and correct any.",
                ),
            ),
        ),  # fmt: skip
        Phase(
            "question",
            "Question: define the questions",
            "Open the directions the data, the documents and the problem give, each a question "
            "that says what it rests on and how far its answer may claim. None is chosen here, "
            "and none needs an outcome: describing or exploring is a question too.",
            Roles(
                code=(
                    "sets each question's claim ceiling from its type and the data, and refuses a "
                    "question that names columns the data lacks"
                ),
                agent="opens questions in different directions, each with what it rests on",
                researcher="keeps, edits or adds questions",
            ),
            (
                Output("questions", "Research Questions", "the open questions, each stated whole"),
                Output(
                    "grounds",
                    "Grounds",
                    "what each question rests on, and what of the data handoff opens none yet",
                ),
                Output(
                    "ceiling",
                    "Claim Ceiling",
                    "how far each answer may claim, set by code from its type and the data",
                ),
            ),
            (
                Exit(
                    "stated",
                    "questions",
                    "every question says why it matters, who or what it is about, the columns its "
                    "type needs and what answer settles it",
                    "Say for each question why it matters, who it is about and what answer would "
                    "settle it.",
                ),
                Exit(
                    "grounded",
                    "grounds",
                    "every question says what opened it: items of the data handoff, an analysis, "
                    "a document or a paper",
                    "Give each question the ids it rests on.",
                ),
                Exit(
                    "within_ceiling",
                    "ceiling",
                    "no question claims more than its ceiling",
                    "Ask no more than the data allows: lower the claim or change the question.",
                    integrity=True,
                ),
            ),
        ),  # fmt: skip
        Phase(
            "literature",
            "Literature: survey what is known",
            "Know what others found on each direction, for and against, so the study adds to it "
            "instead of repeating it, and every study it leans on can be checked at its words.",
            Roles(
                code=(
                    "searches the open sources, checks every quote word for word and counts what "
                    "was found, read, kept and set aside"
                ),
                agent="reads the papers that could change a direction and notes what each shows",
                researcher="names papers to read, and gives the text of one that is not open",
            ),
            (
                Output("collection", "Literature Collection", "the studies searched"),
                Output(
                    "screening",
                    "Screening Records",
                    "why each paper read was kept or set aside, and how many were found, not read",
                ),
                Output(
                    "cards",
                    "Evidence Cards",
                    "each kept study with its quote checked and its quality appraised",
                ),
                Output(
                    "map",
                    "Literature Map",
                    "how the studies were found and kept (PRISMA) and what each grounds",
                    derived=True,
                ),
            ),
            (
                Exit(
                    "focal",
                    "collection",
                    "every paper chosen in the Research Intake has a card, or the search says why "
                    "it was not found",
                    "A paper you chose and nobody found needs its text pasted.",
                ),
                Exit(
                    "scope",
                    "collection",
                    "every search names the sources it searched and the ones it could not reach",
                    "Let the agent search: each search records its sources and failures.",
                ),
                Exit(
                    "answered",
                    "cards",
                    "the kept studies say which study is closest, how large the difference was and "
                    "what explains the outcome, or the review says how each was looked for",
                    "Let the agent look further, or say what it could not find.",
                ),
                Exit(
                    "screened",
                    "screening",
                    "every paper read is kept or set aside with its reason; the others "
                    "are counted as found, not read",
                    "Let the agent note each paper it reads.",
                ),
                Exit(
                    "quotes",
                    "cards",
                    "every study kept has its quote checked word for word",
                    "Give each kept study a passage copied word for word from its text or "
                    "abstract, or set it aside.",
                    integrity=True,
                ),
            ),
        ),  # fmt: skip
        Phase(
            "synthesis",
            "Synthesis: put the evidence together",
            "Set what the data shows, your own analyses and the papers side by side for each open "
            "question, so the researcher chooses the main one knowing what each would teach.",
            Roles(
                code="checks every gap rests on kept cards and draws the evidence matrix",
                agent="says what stays unanswered and revises the questions with what was learnt",
                researcher="chooses the main question",
            ),
            (
                Output(
                    "main_question",
                    "Main Question",
                    "the question chosen among the open ones, and why the others were not",
                ),
                Output(
                    "matrix",
                    "Evidence Matrix",
                    "which kept studies ground which gap and which hypothesis",
                    derived=True,
                ),
                Output(
                    "gaps",
                    "Research Gaps",
                    "what the studies have not answered, each grounded on the cards it cites",
                ),
                Output(
                    "relationships",
                    "Conceptual Relationships",
                    "how the factors of an effect question affect each other (a causal graph)",
                ),
            ),
            (
                Exit(
                    "question_chosen",
                    "main_question",
                    "the researcher chose the main question",
                    "Compare the open questions on what the data, the analyses and the papers "
                    "show for each, then choose one; the others go on with the handoff.",
                ),
                Exit(
                    "evidence",
                    "matrix",
                    "what the kept studies found is set side by side",
                    "Let the agent note what each kept study found on the questions.",
                ),
                Exit(
                    "appraised",
                    "matrix",
                    "every kept study has its design, risk of bias and fit to this data appraised",
                    "Look over the quality rating of each kept study and fix it if needed.",
                ),
                Exit(
                    "gaps",
                    "gaps",
                    "what stays unanswered is named with where it was searched, or the review "
                    "says why it can claim no gap",
                    "Name what the studies have not answered yet.",
                ),
                Exit(
                    "grounded",
                    "gaps",
                    "every gap rests on the cards it cites, each kept with a checked quote",
                    "A gap rests on studies you kept; cite them, or drop the gap.",
                    integrity=True,
                ),
                Exit(
                    "related",
                    "relationships",
                    "an effect question has its causal graph",
                    "For a cause-and-effect question, draw how the factors affect each other.",
                ),
            ),
        ),  # fmt: skip
        Phase(
            "hypothesis",
            "Hypothesis: state what is expected",
            "Say what the study expects so that a result can prove it wrong, beside the other "
            "explanations the evidence supports: the test then tells them apart.",
            Roles(
                code=(
                    "labels each hypothesis as stated before or after looking, from the look "
                    "ledger, and writes its refutation from the prediction"
                ),
                agent="proposes the hypotheses and names what else could explain the answer",
                researcher="reads them; never has to accept one",
            ),
            (
                Output("records", "Hypothesis Records", "the leading answer and its rivals"),
                Output(
                    "framework",
                    "Conceptual Framework",
                    "the threats and rival explanations of the question",
                ),
                Output(
                    "falsification",
                    "Falsification Criteria",
                    "for each hypothesis, the test and the result that would refute it",
                ),
            ),
            (
                Exit(
                    "standing",
                    "records",
                    "a question that compares, relates or predicts holds a hypothesis",
                    "Such a question needs an expected answer a result can refute.",
                ),
                Exit(
                    "grounded",
                    "records",
                    "every hypothesis rests on a kept, checked study or on what the data showed",
                    "Cite the kept study or the analysis the hypothesis comes from.",
                ),
                Exit(
                    "look",
                    "records",
                    "every hypothesis is labelled a priori or post hoc as the look ledger "
                    "records it",
                    "Nothing to choose: code labels it from what was looked at.",
                    integrity=True,
                ),
                Exit(
                    "within_ceiling",
                    "records",
                    "no hypothesis claims more than its question's ceiling",
                    "Lower the claim of the hypothesis or of its question.",
                    integrity=True,
                ),
                Exit(
                    "threats",
                    "framework",
                    "a question of an association, comparison or effect names what else could "
                    "explain its answer",
                    "Name what else could produce the same result: a confounder, how the "
                    "sample was chosen, or the effect running the other way.",
                ),
                Exit(
                    "stated",
                    "falsification",
                    "every hypothesis hands design its mechanism, columns, direction, test and "
                    "what would refute it",
                    "Let the agent complete each hypothesis with how it is tested.",
                ),
                Exit(
                    "magnitude",
                    "falsification",
                    "every hypothesis that predicts a direction says how large an effect matters",
                    "Say what size of effect would change your decision.",
                ),
            ),
        ),  # fmt: skip
        Phase(
            "critique",
            "Critique: review and finish",
            "Read the work once more, repair what is wrong, and know what experiment design would "
            "receive. A study that ends here is read by a reviewer who did not make it; one that "
            "goes on is reviewed at its plan and at its conclusion.",
            Roles(
                code=(
                    "checks each question can be answered on the data, and says when a question "
                    "or hypothesis changed after the review"
                ),
                agent=(
                    "repairs what the review shows wrong; the critic, on another model, only "
                    "reads and objects"
                ),
                researcher="reads the review, and chooses the main question or stops",
            ),
            (
                Output(
                    "critique",
                    "Independent Critique",
                    "a critic on another model read the record and noted its objections",
                ),
                Output(
                    "readiness",
                    "Readiness Assessment",
                    "whether each question can be answered on the data",
                ),
                Output(
                    "brief",
                    "Research Brief",
                    "the main question the researcher chose, or why the study stops here",
                ),
                Output(
                    "package",
                    "Design Handoff Package",
                    "the document experiment design would receive",
                ),
            ),
            (
                Exit(
                    "critique",
                    "critique",
                    "a critic on another model, reading only the record, reviewed the questions "
                    "and hypotheses as they stand, where the study ends here",
                    "If your study ends with this question, ask for the independent review.",
                ),
                Exit(
                    "resolved",
                    "critique",
                    "every objection that could change the answer is repaired, answered with a "
                    "reason, or carried as a limitation",
                    "Read how each objection of high severity was answered.",
                ),
                Exit(
                    "feasible",
                    "readiness",
                    "the question can be answered on the data: its columns, their time order "
                    "and, for a hypothesis stated after looking, unseen rows",
                    "Open the feasibility list to see what is missing, then change the question "
                    "or say what data is needed.",
                ),
                Exit(
                    "chosen",
                    "brief",
                    "the researcher chose the main question",
                    "Choose one main question. What the data leaves in doubt goes on with it as a "
                    "limitation. If it holds no column that any question needs, finish the Run as "
                    "stopped: its page says why, and that is a valid result too.",
                ),
                Exit(
                    "package",
                    "package",
                    "the Design Handoff Package builds, valid against its schema, with "
                    "its provenance",
                    "Choose the main question; then the package is built by code.",
                    integrity=True,
                ),
                Exit(
                    "ready",
                    "package",
                    "experiment design can take the study over",
                    "Repair what experiment design would refuse in the package.",
                ),
            ),
        ),  # fmt: skip
        Phase(
            "handoff",
            "Handoff: hand on to design",
            "Hand the study on to experiment design: the main question with its hypotheses, or "
            "the stop with its reason, and every limit found.",
            Roles(
                code=(
                    "builds the package, refuses a claim on an unfound quote or a column known "
                    "only after the outcome, and carries every open objection as a limitation"
                ),
                agent="asks the researcher to hand on, saying what is handed and its limits",
                researcher="approves handing on, or sends the study back to a phase",
            ),
            (
                Output(
                    "handed",
                    "Published handoff",
                    "the package published for experiment design, with its limitations",
                ),
            ),
            (
                Exit(
                    "published",
                    "handed",
                    "the researcher approved handing on and the package is published",
                    "Read the card question_request_handoff shows, then approve it or say what to "
                    "change.",
                    integrity=True,
                ),
            ),
        ),  # fmt: skip
    ),
)
#: The conditions that hold a phase (``Exit.minimum``): each keeps an integrity rule.
MINIMUM: dict[str, tuple[str, ...]] = {
    "context": ("pinned",),
    "question": ("within_ceiling",),
    "literature": ("quotes",),
    "synthesis": ("grounded",),
    "hypothesis": ("look", "within_ceiling"),
    "critique": ("critique", "package"),
    "handoff": ("published",),
}
#: Tools displayed with each phase's work; none is refused in another phase.
TOOLS: dict[str, tuple[str, ...]] = {
    "context": ("question_write_purpose", "question_settle"),
    "question": ("question_propose", "question_run_code",
                 "question_propose_hypothesis_candidates"),
    "literature": ("question_survey", "question_search_literature", "question_read_papers",
                   "question_note_papers"),
    "synthesis": ("question_synthesize", "question_propose", "question_request_challenge",
                  "question_request_choose"),
    "hypothesis": ("question_run_code", "question_propose_hypothesis"),
    "critique": ("read_review_feedback", "question_propose_hypothesis", "question_run_code",
                 "question_request_change"),
    "handoff": ("question_request_handoff",),
}  # fmt: skip
PLAN = replace(
    PLAN,
    guidance=(
        "How far to go: a request for one thing (a paper, a reading of a column) is answered and "
        "the turn ends; a request for the study is worked through to the handoff without waiting "
        "to be told to go on. The phases order the work, they do not fence it: read, look, compute "
        "and go back wherever that would change the question, the rivals or the size you expect, "
        "and move on (propose_phase_change) when more work there would not. A condition still open "
        "goes to the handoff as a limitation; only the integrity conditions hold a phase. "
        "This is the most open of the Workspaces: follow what the evidence opens, and settle late. "
        "The data handoff, where there is one, is the ground and not the answer: go on from it "
        "with your own analysis of the rows. The platform surveys the literature from your first "
        "question on (question_survey). From both, draft wide, a line an idea, then make the ideas "
        "differ more: take what would explain, contradict or bound each one worth following, and "
        "read on where it is thin. Let what you "
        "read change the drafts and the questions, go back to the rows with it, and open a new "
        "direction where a paper and the data disagree; without data, the gaps and disagreements "
        "of the papers open them. Put the choice of the main question to the researcher after "
        "that reading, not before; a question they brought is theirs from the start, and the "
        "same reading looks for what is behind its answer. "
        "The researcher chooses the main question; it alone takes hypotheses, because the rows "
        "held out are read once, and the other questions go on with the handoff. Draft the answer "
        "the evidence leads to and the other explanations it supports: they differ in what "
        "explains the result, not in which side wins, and an explanation that could hold beside "
        "the leading one is worth stating too. The goal is the researcher's: where the evidence "
        "covers only part of it, say so on the card and keep the goal as they gave it. "
        "What a review shows wrong, the question's own words included, is repaired in the study; "
        "a limitation is for what takes new rows or something only a person knows."
    ),
    phases=tuple(
        replace(
            phase,
            tools=TOOLS[phase.key],
            exits=tuple(
                replace(e, minimum=e.key in MINIMUM[phase.key]) for e in phase.exits
            ),
        )
        for phase in PLAN.phases
    ),
)
FIRST = PLAN.first
#: The stops where a person decides, as ``Decision.stop`` reads them.
GOAL, DOMAIN, ETHICS = framing.GOAL, "domain", "ethics"
GAP, THEORY, RIVALS = "gap", "theory", "rivals"
#: The stop where the researcher gives the smallest effect that matters to their decision, on a
#: hypothesis (or its question); "the design stage sets it" is an answer too.
SESOI = "sesoi"


#: The stop where the researcher says whether the study touches sensitive data or a vulnerable
#: group: ``choice`` "yes" or "no".
SENSITIVE = "sensitive"
#: The families whose answer another explanation can stand behind.
THREATENED = frozenset({"compare", "associate", "effect"})
#: The families framed by PICO(T): a population, a group or exposure, an outcome.
FRAMED = frozenset({"compare", "associate", "predict", "effect"})


def current_questions(record: StudyRecord) -> list[Question]:
    """The latest version of each question, without those taken back."""
    gone = rules.withdrawn(list(record.items(Decision)))  # type: ignore[arg-type]
    return [q for q in latest(list(record.items(Question))) if q.id not in gone]  # type: ignore[arg-type,attr-defined]


def current_hypotheses(record: StudyRecord) -> list[Hypothesis]:
    """The latest hypotheses, following question revisions that preserve research meaning."""
    questions = list(record.items(Question))
    by_id = {q.id: q for q in questions}
    corrected = rules.corrected(list(record.items(Decision)))
    newer = {
        prior: q.id for q in questions for prior in q.based_on if prior in by_id
        and (prior in corrected or all(
            getattr(q, field) == getattr(by_id[prior], field) for field in rules.MEANING))
    }  # fmt: skip

    def now(question_id: str) -> str:
        seen = set()
        while question_id in newer and question_id not in seen:
            seen.add(question_id)
            question_id = newer[question_id]
        return question_id

    withdrawn = {
        d.subject for d in record.items(Decision) if d.stop == framing.HYPOTHESIS_WITHDRAWN
    }
    return [
        h.model_copy(update={"question": now(h.question)})  # type: ignore[attr-defined]
        for h in latest(list(record.items(Hypothesis)))
        if h.id not in withdrawn
    ]


def _stopped(decisions: list[Decision], stop: str) -> bool:
    return any(d.stop == stop for d in decisions)


def sensitive_of(record: StudyRecord) -> bool | None:
    """Whether the study touches sensitive data, as last settled; None when it is not yet. What
    nobody confirmed, and an answer that settles nothing, count as yes."""
    said = [d for d in record.items(Decision) if d.stop == SENSITIVE]  # type: ignore[attr-defined]
    if not said:
        return None
    last = said[-1]
    return not last.known or meaning(last) != "no"  # type: ignore[arg-type,attr-defined]


def _attempts(record: StudyRecord) -> list[Critique]:
    return [c for c in record.items(Critique) if not c.early]  # type: ignore[attr-defined,misc]


def critique_of(record: StudyRecord) -> Critique | None:
    """The latest critique of the whole work that ended, else the last attempt; None when none ran.
    An attempt that failed since never hides the findings of the one before."""
    found = _attempts(record)
    ended = [c for c in found if c.state in ENDED]  # type: ignore[attr-defined]
    return next(reversed(ended or found), None)  # type: ignore[return-value]


def subjects(record: StudyRecord, *, include_stop: bool = False) -> list[str]:
    """The ids a critique reads: the latest questions and hypotheses."""
    items = latest(list(record.items(Question))) + latest(list(record.items(Hypothesis)))
    if purposes := list(record.items(Purpose)):
        items.append(purposes[-1])
    if include_stop and (stop := stopped_of(record)):
        return sorted([*(i.id for i in items), stop.id])
    return sorted(i.id for i in items)  # type: ignore[attr-defined]


#: What a person's choice of the main question changes on a question (a new version of it): not
#: what the reviewer read, so a choice made after the review leaves it current.
_CHOICE = frozenset({"id", "version", "based_on", "main", "chosen_by", "source"})


def research_content(record: StudyRecord, *, include_stop: bool = False) -> list[str]:
    """The digests of what the reviewer reads of the questions and hypotheses: their content
    without the choice of the main one (``_CHOICE``); a hypothesis names its question by that
    question's digest, so it stays the same when only the choice changed."""
    questions = latest(list(record.items(Question)))
    digest = {q.id: sha256(q.model_dump(mode="json", exclude=_CHOICE)) for q in questions}
    hypotheses = [
        sha256({**h.model_dump(mode="json", exclude=_CHOICE | {"question"}),
                "question": digest.get(h.question, h.question)})
        for h in current_hypotheses(record)
    ]  # fmt: skip
    stop = [stop.id] if include_stop and (stop := stopped_of(record)) else []
    return sorted([*digest.values(), *hypotheses, *stop])


def _basis_facts(record: StudyRecord) -> dict[str, Any] | None:
    """The data as the study read it. Rows kept aside that another Workspace opened since change
    nothing the question says: what they may still confirm is judged where it is confirmed."""
    facts = getattr(record, "facts", None)
    if not facts or "opened" not in (facts.get("seal") or {}):
        return facts
    return {**facts, "seal": {k: v for k, v in facts["seal"].items() if k != "opened"}}


def review_basis(record: StudyRecord, *, include_stop: bool = False) -> str:
    """The research as it stands: the work, the evidence and the framing decisions."""
    kinds = (
        Appraisal,
        CausalSketch,
        EvidenceComparison,
        EvidenceFinding,
        ExtractionLimit,
        Gap,
        HypothesisCandidate,
        Intake,
        Protocol,
        Purpose,
        ScreeningDecision,
        SearchRun,
        SourceCard,
        StudyGroup,
        Survey,
    )
    evidence = sorted({item.id for kind in kinds for item in record.items(kind)})
    review_stops = {
        "goal",
        "domain",
        "sensitive",
        "ethics",
        "rivals",
        "row_order",
        "timing",
        "attribute",
        "values",
        studies.LITERATURE_SCOPE,
    }
    framing_decisions = sorted(
        {item.id for item in record.items(Decision) if item.stop in review_stops}
    )
    return sha256(
        {
            "subjects": research_content(record, include_stop=include_stop),
            "evidence": evidence,
            "framing_decisions": framing_decisions,
            "data_facts": _basis_facts(record),
            # what an older study was told is among its decisions
            **({"known": told} if (told := {
                f"{aspect} of {subject}": x.now.value
                for (subject, aspect), x in known_of(record).items() if x.now.id != x.now.source
            }) else {}),
        }
    )


def publication_basis(record: StudyRecord) -> str:
    """The research result plus decisions that can affect delivery and its limitations."""
    kinds = (Critique, Decision, PhaseSummary, Resolution, Stopped)
    decisions = sorted({item.id for kind in kinds for item in record.items(kind)})
    return sha256({"research": review_basis(record), "decisions": decisions})


def critique_state(record: StudyRecord) -> str | None:
    """How the review of the study stands (``logos_data.review.standing``): the work changed once
    a question or a hypothesis handed on says something the review did not read. New evidence, a
    choice or a decision beside them asks for no other reading."""
    found = critique_of(record)
    if found is None:
        return None
    return standing([c.state for c in _attempts(record)], bool(_unread(record, found)))


def _words(record: StudyRecord, item: Any) -> str:
    """The digest of what a question or a hypothesis says: its content without the choice of the
    main question (``_CHOICE``), a hypothesis with its question's."""
    content = item.model_dump(mode="json", exclude=_CHOICE | {"question"})
    if isinstance(item, Hypothesis):
        asked = _stated(record).get(item.question)
        content["question"] = _words(record, asked) if asked is not None else item.question
    return sha256(content)


def _unread(record: StudyRecord, critique: Critique) -> list[str]:
    """What is handed (the main question and its hypotheses; before the choice, every question; a
    stop) whose words are not among those ``critique`` read."""
    read = {_words(record, i) for k, i in _stated(record).items() if k in critique.on}
    open_ = current_questions(record)
    asked = [q for q in open_ if q.main and q.chosen_by] or open_
    held = {q.id for q in asked}
    now = [*asked, *(h for h in current_hypotheses(record) if h.question in held)]
    stop = stopped_of(record)
    return [
        *(i.id for i in now if i.id not in critique.on and _words(record, i) not in read),
        *([stop.id] if stop and stop.id not in critique.on else []),
    ]


def stopped_of(record: StudyRecord) -> Stopped | None:
    """The researcher's stop, while no main question is chosen: a choice replaces it."""
    main = [q for q in latest(list(record.items(Question))) if q.main and q.chosen_by]  # type: ignore[attr-defined]
    stops = list(record.items(Stopped))
    return None if main or not stops else stops[-1]  # type: ignore[return-value]


def handed_of(record: StudyRecord) -> Handed | None:
    """The handoff of the current main question (or of the current stop), None when it was not
    handed or changed since."""
    main = [q for q in latest(list(record.items(Question))) if q.main and q.chosen_by]  # type: ignore[attr-defined]
    stop = stopped_of(record)
    subject = main[0].id if main else (stop.id if stop else None)
    found = [h for h in record.items(Handed) if subject and h.question == subject]  # type: ignore[attr-defined]
    if not found:
        return None
    snapshot = found[-1]
    if snapshot.basis_sha256 is not None and snapshot.basis_sha256 != publication_basis(record):
        return None
    return snapshot  # type: ignore[return-value]


#: What the context map holds, as the Context Assembly Engine reads it: ``counts`` (items by
#: status), ``items`` (each with ``id``, ``source``, ``status``, ``reason``, ``size``, ``gaps``
#: and ``provenance``) and the manifest's ``digest``.
Context = Mapping[str, Any]


def intake_of(record: StudyRecord) -> Intake | None:
    """The latest Research Intake, None when the researcher gave none."""
    found = list(record.items(Intake))
    return found[-1] if found else None  # type: ignore[return-value]


def open_blockers(record: StudyRecord) -> list[dict]:
    """A point that stops the handoff does until its reviewer closes it or it is answered, however
    the last reading ended; the first reading alone stops nothing."""
    return [] if critique_of(record) is None else unmet_findings(review_points(record))


#: What a question, a hypothesis or a draft claims, and what would refute it.
_CLAIMS: dict[type, tuple[str, ...]] = {
    Question: rules.MEANING,
    Hypothesis: ("statement", "form", "prediction", "refuted_if", "columns", "sesoi", "test"),
    HypothesisCandidate: ("statement", "mechanism", "distinguishes", "columns"),
}


def _claims_else(record: StudyRecord, item_id: str) -> bool:
    """Whether an item was taken back, or its latest version claims something else."""
    gone = {d.subject for d in record.items(Decision)
            if d.stop in (rules.QUESTION_WITHDRAWN, framing.HYPOTHESIS_WITHDRAWN)}  # fmt: skip
    for kind, fields in _CLAIMS.items():
        held = {i.id: i for i in record.items(kind)}
        if item_id in held:
            line = [i for i in held.values() if item_id in _line(i.id, held)]
            return bool({i.id for i in line} & gone) or any(
                getattr(line[-1], f) != getattr(held[item_id], f) for f in fields
            )
    return False


def _challenged(record: StudyRecord) -> tuple[Critique, list[Resolution]] | None:
    """An older record's ``Challenge`` as the first reading of the review, with the answers it got
    (decisions of the stop ``challenge``); ``checks`` is what is known of them since. It asked for
    no answer (minor), and one nobody answered was over once what it is on claimed something
    else."""
    done = [c for c in record.items(Challenge) if c.state == "done"]  # type: ignore[attr-defined]
    if not done:
        return None
    made = done[-1]
    answers = [
        Resolution(critique=made.id, objection=int(d.subject.rsplit("#", 1)[1]),
                   outcome="fixed" if d.choice == "accepted" else "disagree",
                   why=d.reason or d.choice, by=d.by)
        for d in record.items(Decision)
        if d.stop == "challenge" and d.subject.startswith(f"{made.id}#")
    ]  # fmt: skip
    said = {a.objection: a for a in answers}
    read = [c for c in record.items(ChallengeCheck) if c.challenge == made.id][-1:]
    verdicts = {v.index: v for c in read for v in c.verdicts if c.state == "done"}
    checks = {
        str(n): {"closed": False, "why": "the recheck gave no verdict on it"}
        | ({"closed": v.resolved, "why": v.reason} if (v := verdicts.get(n)) else {})
        | {"answer": said[n].outcome, "reason": said[n].why}
        for c in read if c.state == "done" for n in map(int, c.answers) if n in said
    } | {
        str(n): {"closed": True, "why": "what it was on was taken back or claims something else"}
        for n, p in enumerate(made.points) if n not in said and _claims_else(record, p.on)
    }  # fmt: skip
    return Critique(
        id=made.id, state="done", early=True, model=made.model, on=made.on, checks=checks,
        objections=[
            Objection(subject=p.on, text=" ".join(filter(None, [p.text, p.change])),
                      severity="low", evidence=p.evidence, blocking=False)
            for p in made.points
        ],
    ), answers  # fmt: skip


def readings(record: StudyRecord) -> list[Critique]:
    """The readings the review is made of, oldest first: those done among the last that ended and
    each it went on from. A point is known by its number over all of them."""
    known: dict[str | None, Critique] = {}
    if (old := _challenged(record)) is not None:
        known[old[0].id] = old[0]
    known |= {c.id: c for c in record.items(Critique) if c.state in ENDED}  # type: ignore[attr-defined,misc]
    out: list[Critique] = []
    at = next(reversed(known), None)
    while at in known:
        out.insert(0, known[at])
        at = known[at].goes_on
    if old is not None and old[0] not in out:
        out.insert(0, old[0])
    return [r for r in out if r.state == "done"]


def _numbered(record: StudyRecord) -> dict[tuple[str, int], int]:
    """The number of each objection in the whole review, by its reading and its place there."""
    every = [(r.id, n) for r in readings(record) for n in range(len(r.objections))]
    return {at: i for i, at in enumerate(every)}


def _answers(record: StudyRecord) -> list[tuple[int, int, Resolution | None]]:
    """Each answer in order, in the words of now: the reading it came after (its place in
    ``readings``), the number of its point, and it. An older record's ``limitation``, or
    ``confirmed`` with what it needs, is a limit; confirmed with nothing said of its repair is
    none."""
    numbers, places = _numbered(record), {r.id: n for n, r in enumerate(readings(record))}
    old = _challenged(record)
    out: list[tuple[int, int, Resolution | None]] = [
        (0, numbers[r.critique, r.objection], r) for r in (old[1] if old else [])
    ]
    at = 0
    for r in record.items():
        at = places.get(r.id, at)
        if isinstance(r, Resolution) and (n := numbers.get((r.critique, r.objection))) is not None:
            if r.outcome in ("limitation", "confirmed"):
                bare = r.outcome == "confirmed" and not r.needs
                r = r.model_copy(update={"outcome": "limit", "why": r.needs or r.why})
                out.append((at, n, None if bare else r))
            else:
                out.append((at, n, r))
    return out


def resolutions(record: StudyRecord) -> dict[int, Resolution]:
    """The latest answer to each objection of the review, by its number."""
    latest_ = {n: r for _, n, r in _answers(record)}
    return {n: r for n, r in latest_.items() if r is not None}


def review_points(record: StudyRecord) -> list[Point]:
    """The points of the review that stand on the record (``logos_data.review.as_it_stands``)."""
    old, answers = _challenged(record), _answers(record)
    first = [
        Point(
            id=index,
            text=o.text,
            important=o.severity == "high",
            where=o.subject,
            harm=o.harm,
            evidence=[o.subject, *(e for e in o.evidence if e != o.subject)],
            clear_when=o.clear_when,
            rule=o.rule if o.blocking else None,
        )
        for index, o in enumerate(o for r in readings(record) for o in r.objections)
        if o.status == "open"
    ]  # fmt: skip

    def said(r: Resolution | None) -> dict[str, Any]:
        if r is None:
            return {"answer": None, "reason": ""}
        by = "the assistant" if r.by.startswith("agent") else PERSON
        return {"answer": r.outcome, "reason": r.why, "by": by}

    rounds: list[tuple[dict, list]] = []
    for place, r in enumerate(readings(record)):
        after = [(n, said(a)) for at, n, a in answers if at == place]
        # what an older challenge's reviewer said came after the answers to it
        rounds += [({}, after), (r.checks, [])] if old and r == old[0] else [(r.checks, after)]
    return as_it_stands(first, rounds)


def review_rows(record: StudyRecord) -> list[dict[str, Any]]:
    """Every objection of the review, those code set aside too, with its answer and how it stands:
    what the screens, the results and the handoff show."""
    answers, stands = resolutions(record), {p.id: p for p in review_points(record)}
    rows = []
    for i, o in enumerate(o for r in readings(record) for o in r.objections):
        p = stands.get(i)
        rows.append({
            **o.model_dump(mode="json"),
            "number": i,
            "severity": o.severity,
            # as the reviewer puts it now
            **({k: getattr(p, k) for k in ("text", "harm", "rule", "clear_when")} if p else {}),
            "blocking": p is not None and p.level == "blocks" and not p.closed,
            "asks": p is not None and p.asks,
            "stands": p.stands if p else None,
            "answer": answers[i].model_dump(include={"outcome", "why", "by", "evidence"})
            if i in answers and p is not None and p.answer else None,
        })  # fmt: skip
    return rows


def resolve(
    record: StudyRecord,
    *,
    objection: int,
    outcome: str,
    why: str,
    by: str,
    evidence: list[str] | None = None,
) -> Resolution:
    """The answer to the objection numbered ``objection`` over the whole review."""
    answerable(review_points(record), objection, outcome, by_agent=by.startswith("agent"))
    if not why.strip():
        raise ValueError("say why: an objection is answered with a reason")
    reading, place = list(_numbered(record))[objection]
    made = Resolution(
        critique=reading,
        objection=place,
        outcome=outcome,  # type: ignore[arg-type]
        why=why.strip(),
        by=by,
        evidence=evidence or [],
        based_on=[reading],
    )
    return record.append(made)  # type: ignore[return-value]


def repairs(record: StudyRecord) -> dict[int, Resolution]:
    """The repairs shown (``fixed``, with evidence) since the last review of the whole work."""
    found = critique_of(record)
    since = {i.id for i in _after(record, found.id)} if found is not None else set()
    return {n: r for n, r in resolutions(record).items()
            if r.outcome == "fixed" and r.evidence and r.id in since}  # fmt: skip


def unreviewed(record: StudyRecord) -> list[str]:
    """The main question and its hypotheses that the latest review did not read: each is read
    when the review read its words, or it is a revision of something read, cited as the repair of
    an objection (a ``fixed`` answer with it as evidence). With no review done everything handed
    counts as unread."""
    found = critique_of(record)
    main = [q for q in latest(list(record.items(Question))) if q.main and q.chosen_by]
    if not main:
        return []
    if found is None or found.state != "done":
        return [main[0].id, *(h.id for h in current_hypotheses(record)
                              if h.question == main[0].id)]  # fmt: skip
    cited = {e for r in repairs(record).values() for e in r.evidence}
    read, by_id = set(found.on), _stated(record)
    return [i for i in _unread(record, found)
            if not ((line := _line(i, by_id)) & read and line & cited)]  # fmt: skip


def _stated(record: StudyRecord) -> dict[str, Any]:
    return {i.id: i for kind in (Question, Hypothesis) for i in record.items(kind)}


def _line(item_id: str, by_id: Mapping[str, Any]) -> set[str]:
    """``item_id`` and every version it revises."""
    seen, todo = set(), [item_id]
    while todo:
        node = todo.pop()
        if node not in seen and node in by_id:
            seen.add(node)
            todo.extend(by_id[node].based_on)
    return seen


def _after(record: StudyRecord, item_id: str) -> list[Any]:
    """What the record holds after ``item_id``."""
    items = list(record.items())
    at = next((i for i, item in enumerate(items) if item.id == item_id), len(items))
    return items[at + 1 :]


def made_since(record: StudyRecord, critique: Critique) -> set[str]:
    """What the study recorded after ``critique`` (a revision, a run, a decision), the review's own
    objects left out: what can show an objection repaired."""
    own = (Resolution, Critique, BlindReview)
    return {i.id for i in _after(record, critique.id) if not isinstance(i, own)}


def review_left(record: StudyRecord) -> list[int | str]:
    """The points of the review that still ask for an answer, by number."""
    return [] if critique_of(record) is None else [
        p.id for p in review_points(record) if p.asks
    ]  # fmt: skip


def evidence_matrix(record: StudyRecord) -> dict[str, list[str]]:
    """Which kept cards ground each gap and each hypothesis, by its id: the matrix of evidence."""
    kept = {c.id for c in current_cards(record) if c.included}
    matrix = {g.id: [c for c in g.based_on if c in kept] for g in record.items(Gap)}  # type: ignore[attr-defined]
    for h in current_hypotheses(record):
        grounds = [] if h.chain is None else h.chain.theory_grounds
        matrix[h.id] = [c for c in grounds if c in kept]
    return matrix


def _work(text: str, tool: str | None = None, ids: list[str] | None = None) -> dict[str, Any]:
    return {"text": text, "tool": tool, "ids": ids or []}


def _norm(text: str) -> str:
    return " ".join(text.casefold().split())


def _scope_of(criterion: Criterion) -> list[str]:
    return [
        str(v) for value in criterion.evidence.values() if isinstance(value, list) for v in value
    ]


def _context(
    record: StudyRecord, data: DataView | None, context: Context | None
) -> dict[str, Criterion]:
    """C1.2, C1.3, C1.4 and C1.6, read from the context manifest and the Research Intake."""
    if context is None:
        missing = unknown("the context map is not assembled yet")
        return {"intake": missing, "pinned": missing, "extracted": missing, "mapped": missing}
    items = list(context.get("items", []))
    documents = [i for i in items if i["source"] == "project_document"]
    intake = intake_of(record)
    if selection := context.get("question_intake"):
        requested = {d["sha256"] for d in selection.get("documents", [])}
        available = {
            d.get("provenance", {}).get("sha256") for d in documents if d["status"] != "unavailable"
        }
        chosen = check(
            requested <= available,
            "the selected documents are in the map",
            "a selected document is unavailable",
            documents=sorted(requested - available),
        )
    elif intake is None:
        chosen = not_applicable(
            "no Research Intake: the researcher chose no document to read first"
        )
    elif not intake.documents:
        chosen = not_applicable("the Research Intake names no document")
    else:
        have = {i.get("provenance", {}).get("sha256") for i in documents}
        absent = [d for d in intake.documents if d not in have]
        chosen = check(
            not absent,
            f"the {len(intake.documents)} documents chosen are in the map",
            "documents chosen in the Intake are not in the map",
            documents=absent,
        )
    inputs = [i["id"] for i in items if i["source"] == "dsw_input"]
    if context.get("pin_status") == "fail":
        pinned = failed(context.get("pin_reason") or "no verified data publication is pinned")
    elif selection and selection.get("mode") == "literature_only":
        pinned = not_applicable("this Run uses its selected documents and permitted literature")
    elif not inputs:
        pinned = not_applicable(
            "no data Workspace is linked"
            if data is None or data.version is None
            else "no data input is pinned: the stage reads the project's one data Workspace as it "
            "stands, until the researcher pins a version through a link"
        )
    elif data is None or data.version is None:
        pinned = failed("a data Workspace is pinned but the stage reads no version of it",
                        inputs=inputs)  # fmt: skip
    else:
        pinned = passed(f"reads {', '.join(inputs)} as pinned", inputs=inputs)
    if not documents:
        extracted = not_applicable("the project has no document")
    else:
        silent = [i["id"] for i in documents if not i.get("size") and not i.get("reason")]
        extracted = check(not silent, f"{len(documents)} documents, each read or with why not",
                          "documents with no extraction state", documents=silent)  # fmt: skip
    stale = [i["id"] for i in items if i["status"] in ("stale", "conflicting")]
    mapped = check(not stale, f"{len(items)} sources in the map, none stale",
                   f"{len(stale)} sources are stale or conflicting", sources=stale)  # fmt: skip
    return {"intake": chosen, "pinned": pinned, "extracted": extracted, "mapped": mapped}


def _context_row(
    record: StudyRecord,
    data: DataView | None,
    decisions: list[Decision],
    questions: list[Question],
    sensitive: bool | None,
    context: Context | None,
) -> Row:
    purpose = framing.purpose(record)
    if purpose is not None:
        goal = passed("the purpose is written" + (
            "; answers A and B lead to the same action, so the question carries no information"
            if purpose.same_action else ""))  # fmt: skip
    elif _stopped(decisions, GOAL):
        goal = passed("the researcher answered what the answer is for")
    else:
        goal = failed("nobody said yet what the answer is for")
    if data is None or data.version is None:
        domain = not_applicable("no data version is read: the documents carry the context")
    elif data.domain_known:
        domain = passed("the data stage confirmed the domain")
    else:
        domain = check(_stopped(decisions, DOMAIN), "the domain is settled",
                       "the domain of the data is not confirmed")  # fmt: skip
    answered = ethics.answers(record)
    unanswered = [k for k in ethics.KEYS if k not in answered]
    if sensitive is None:
        is_sensitive = failed("nobody said whether the study is sensitive")
        checklist = unknown("whether the study touches sensitive data is not said yet")
    else:
        is_sensitive = passed("sensitive" if sensitive else "not sensitive")
        checklist = (
            check(not unanswered, "all five items are answered",
                  f"{len(unanswered)} of five items unanswered", items=unanswered)
            if sensitive else not_applicable("the study touches no sensitive data")
        )  # fmt: skip
    mapped = _context(record, data, context)
    work = []
    if goal.state == "fail":
        work.append(_work("record what the answer is for from what the researcher already wrote; "
                          "ask only for what they did not say",
                          "question_write_purpose"))  # fmt: skip
    if unsaid := [k for k, c in (("domain", domain), ("sensitive", is_sensitive))
                  if c.state == "fail"]:  # fmt: skip
        work.append(_work("settle from the documents and the columns", "question_settle", unsaid))
    if checklist.state == "fail":
        work.append(_work("answer the ethics checklist from what the sources say; the researcher "
                          "reads it with the handoff", "question_settle", unanswered))  # fmt: skip
    if mapped["mapped"].state == "fail":
        work.append(
            _work(
                "tell the researcher which sources are stale and ask whether to move to "
                "the newer version",
                "read_input",
                _scope_of(mapped["mapped"]),
            )
        )
    if mapped["intake"].state == "fail":
        work.append(_work("tell the researcher which chosen documents are missing",
                          "read_input", _scope_of(mapped["intake"])))  # fmt: skip
    if mapped["extracted"].state == "fail":
        work.append(_work("read the documents with no extraction state", "read_input",
                          _scope_of(mapped["extracted"])))  # fmt: skip
    intake = intake_of(record)
    return Row(
        {"goal": goal, "intake": mapped["intake"], "pinned": mapped["pinned"],
         "extracted": mapped["extracted"],
         "mapped": mapped["mapped"],
         "domain": domain, "sensitive": is_sensitive, "ethics": checklist},
        True,
        {
            "decisions": len(decisions),
            "purpose": None if purpose is None else purpose.model_dump(),
            "intake": None if intake is None else intake.model_dump(),
            "warnings": framing.warnings(record),
            "sensitive": sensitive,
            "ethics": ethics.checklist(record, questions, data),
            "context": None if context is None else dict(context.get("counts", {})),
        },
        work=work,
    )  # fmt: skip


def _question_row(record: StudyRecord, data: DataView | None, questions: list[Question]) -> Row:
    from logos_question.data_view import unopened_parts, unused_leads

    found = leads(record)
    # what the package still holds that opens nothing: said for the agent and the reader to see,
    # never a debt to write off one by one
    opened = {
        "leads": len(found),
        "leads_unused": unused_leads(record),
        "package_parts_unopened": unopened_parts(record),
    }
    if not questions:
        none_yet = not_applicable("no question is proposed yet")
        return Row(
            {"stated": failed("no question is proposed yet"), "grounded": none_yet,
             "within_ceiling": none_yet},
            False, {"questions": 0, **opened},
            work=[_work("open the questions the data, the documents and the problem give, each "
                        "with what it rests on", "question_propose")],
        )  # fmt: skip
    purpose = framing.purpose(record)
    missing: dict[str, list[str]] = {}
    for q in questions:
        lacks = {
            "why it matters": not purpose and not q.why_it_matters.strip(),
            "who or what it is about": q.family in FRAMED
            and not (q.population.strip() or q.unit.strip()),
            "the columns its type needs": bool(rules.type_problems(q, data)),
            "what answer settles it": not q.done_when.strip(),
        }
        if left := [what for what, lacking in lacks.items() if lacking]:
            missing[q.id] = left
    above = [q.id for q in questions if rules.ceiling_problems(q, data)]
    bare = [q.id for q in questions if q.source == "agent" and not q.refs]
    said = "; ".join(f"{k}: {', '.join(v)}" for k, v in missing.items())
    work = []
    if missing:
        work.append(_work(f"say in the next version (replaces) what is missing: {said}",
                          "question_propose", list(missing)))  # fmt: skip
    if bare and found:
        work.append(_work("say what opened each question (refs)", "question_propose", bare))
    open_time = sorted({
        item["key"].removeprefix("time:")
        for q in questions if data is not None
        for item in feasibility(q, [], data)
        if item["key"].startswith("time:") and item["met"] is None
    })  # fmt: skip
    if open_time:
        work.append(_work("settle whether each predictor is known before the outcome",
                          "question_settle", open_time))  # fmt: skip
    if above:
        work.append(_work("lower the claim or change the question", "question_propose", above))
    return Row(
        {
            "stated": check(not missing, f"{len(questions)} questions, each stated whole",
                            f"not said yet: {said}", questions=list(missing)),
            "grounded": check(not bare, "every question says what opened it",
                              "some questions do not say what opened them", questions=bare)
            if found else not_applicable(
                "the data handoff holds no lead (no data, or nothing its tests kept)"
            ),
            "within_ceiling": check(not above, "every question stays within its ceiling",
                                    "some questions claim more than their ceiling",
                                    questions=above),
        },
        True, {"questions": len(questions), **opened}, work=work,
    )  # fmt: skip


def _literature_row(record: StudyRecord) -> Row:
    cards = current_cards(record)
    kept = [c for c in cards if c.included]
    runs: list[SearchRun] = list(record.items(SearchRun))  # type: ignore[arg-type]
    intake = intake_of(record)
    unchecked = [c.id for c in kept if not c.quote_checked]
    if intake is None or not intake.papers:
        focal = not_applicable("the researcher chose no paper to read first")
    else:
        seen = {_norm(c.doi or "") for c in cards} | {_norm(c.title) for c in cards}
        lost = [p for p in intake.papers if _norm(p) not in seen]
        focal = check(not lost, f"the {len(intake.papers)} papers chosen each have a card",
                      "papers chosen in the Intake have no card yet", papers=lost)  # fmt: skip
    if runs:
        unnamed = [r.id for r in runs if not r.sources and not r.errors]
        scope = check(not unnamed, f"{len(runs)} searches, each naming its sources",
                      "some searches do not name the sources searched",
                      searches=unnamed)  # fmt: skip
    elif cards:
        scope = not_applicable("every card is a study a person read: nothing was searched")
    else:
        scope = unknown("no search is recorded yet")
    flow, undecided = studies.prisma(record), studies.undecided(record)
    left = flow["not_screened"]
    scoped = studies.scoped(record)
    if not cards and scoped:
        screened = not_applicable("the review records its assessed scope and limitations")
    elif not flow["screened"]:
        screened = failed("no paper is read and decided yet")
    else:
        screened = check(not undecided, f"{flow['screened']} papers read and decided, {left} "
                         "found, not read", "papers read in full are neither kept nor set aside",
                         papers=undecided)  # fmt: skip
    work = []
    if focal.state == "fail":
        work.append(_work("look up the papers the researcher chose", "question_search_literature",
                          _scope_of(focal)))  # fmt: skip
    if owed := studies.owed(record):
        what = "; ".join(studies.NEEDS[n] for n in owed)
        work.append(_work(f"read what the survey found: {what}", "question_survey")
                    if studies.survey_of(record) is None else
                    _work("find in earlier studies, or say with question_synthesize (not_found) "
                          f"how you looked: {what}", "question_search_literature"))  # fmt: skip
    if undecided:
        work.append(_work("note what each paper you read shows", "question_note_papers",
                          undecided))  # fmt: skip
    if unchecked:
        work.append(_work("give the passage word for word", "question_note_papers", unchecked))
    return Row(
        {"focal": focal, "scope": scope, "screened": screened,
         "answered": check(not owed, "what the study needs of earlier work is found, or said to be "
                           "not found", "not looked for to the end: "
                           + "; ".join(studies.NEEDS[n] for n in owed)),
         "quotes": check(not unchecked, f"{len(kept)} kept studies, every quote checked",
                         "some kept studies have no checked quote", cards=unchecked)
         if kept else not_applicable("no study is kept yet")},
        bool(cards) or bool(runs),
        {"screened": len(cards), "kept": len(kept), "prisma": flow,
         "unappraised": studies.unappraised(record)},
        work=work,
    )  # fmt: skip


def _synthesis_row(record: StudyRecord, questions: list[Question]) -> Row:
    from logos_question.literature import work as review_work

    kept = [c for c in current_cards(record) if c.included]
    unappraised = studies.unappraised(record)
    every_gap = synthesis.gaps(record)
    ungrounded = [g.id for g in every_gap if synthesis.gap_issues(record, g)]
    scoped = studies.scoped(record)
    causal = [q for q in questions if q.family == "effect"]
    sketches = {q.id: framing.sketch(record, q.id) for q in causal}
    unsketched = [k for k, v in sketches.items() if v is None]
    protocol = studies.protocol(record)
    coverage = (
        review_work.progress(record, limit=1)["coverage"] if protocol and protocol.staged else {}
    )
    scopeless = [g.id for g in every_gap if not g.scope.strip()]
    main = next((q for q in questions if q.main and q.chosen_by), None)
    found = {
        "question_chosen": check(main is not None, "the main question is chosen",
                                 "no main question is chosen yet"),
        "evidence": passed(f"{coverage['findings']} findings taken from the kept studies")
        if coverage.get("state") == "grounded"
        else failed("what the kept studies found is not all noted"),
        "appraised": check(not unappraised, "every kept study is appraised",
                           "some kept studies are not appraised", cards=unappraised)
        if kept else not_applicable("no study is kept yet"),
        "gaps": check(not scopeless, f"{len(every_gap)} gaps, each with where it was searched",
                      "some gaps do not say where they were searched", gaps=scopeless)
        if every_gap else check(scoped is not None, "the review says why it claims no gap",
                                "nothing says yet what stays unanswered"),
        "grounded": check(not ungrounded, "every gap rests on kept cards with checked quotes",
                          "some gaps rest on no kept card", gaps=ungrounded)
        if every_gap else not_applicable("no gap is named yet"),
        "related": check(not unsketched, "every effect question has its causal graph",
                         "some effect questions have no causal graph", questions=unsketched)
        if causal else not_applicable("no effect question"),
    }  # fmt: skip
    work = []
    if unappraised:
        work.append(_work("appraise design, risk of bias and fit", "question_note_papers",
                          unappraised))  # fmt: skip
    if ungrounded or scopeless or (kept and not every_gap and scoped is None):
        work.append(_work("say what the closest study leaves open that this one adds, on its card "
                          "and with the scope searched, or say that this study repeats or applies "
                          "what is known",
                          "question_synthesize", [*ungrounded, *scopeless]))  # fmt: skip
    if news := {g.id: said for g in every_gap if (said := synthesis.gap_news(record, g))}:
        work.append(_work("look whether what was kept since changes a gap: "
                          + "; ".join(f"{k} {v}" for k, v in news.items()),
                          "question_synthesize", list(news)))  # fmt: skip
    if main is None:
        _, untaken = synthesis.papers_of_questions(record, questions)
        if untaken:
            work.append(_work("kept studies no open question takes in: open or revise a question "
                              "where one disagrees with the rows or asks what they can answer",
                              "question_propose", untaken))  # fmt: skip
        ids = [q.id for q in questions]
        read = any(c.early for c in record.items(Critique)) or any(record.items(Challenge))
        if questions and not read:
            work.append(_work("have the open questions challenged while they are easy to change",
                              "question_request_challenge", ids))  # fmt: skip
        work.append(_work("ask the researcher to choose the main question",
                          "question_request_choose", ids))  # fmt: skip
    if unsketched:
        work.append(_work("draft the causal graph", "question_propose", unsketched))
    return Row(
        found,
        bool(every_gap) or main is not None or scoped is not None,
        {
            "gaps": len(every_gap) - len(ungrounded),
            "matrix": evidence_matrix(record),
            "evidence_by_study": synthesis.matrix(record),
            "evidence_coverage": coverage,
            "sketches": {k: None if v is None else v.model_dump() for k, v in sketches.items()},
            "unsourced": {k: framing.unsourced(v) for k, v in sketches.items()},
        },
        work=work,
    )


def _hypothesis_row(
    record: StudyRecord,
    data: DataView | None,
    decisions: list[Decision],
    questions: list[Question],
    applies: bool,
) -> Row:
    known = {q.id for q in questions}
    hypotheses = [h for h in current_hypotheses(record) if h.question in known]
    citable = {c.id for c in current_cards(record) if c.included and c.quote_checked}
    above = {q.id for q in questions if rules.ceiling_problems(q, data)}
    empty = [q.id for q in questions if rules.set_problems(q, hypotheses)]
    threatened = [q for q in questions if q.family in THREATENED]
    unthreatened = [q.id for q in threatened if not (q.threats or q.rivals)]
    found: dict[str, Criterion] = {
        "standing": check(not empty, "every question that needs a hypothesis holds one",
                          "some questions hold no hypothesis", questions=empty)
        if questions else unknown("no question is proposed yet"),
        "threats": check(not unthreatened, "every question at risk names its threats",
                         "some questions name no threat", questions=unthreatened)
        if threatened else not_applicable("no association, comparison or effect question"),
    }  # fmt: skip
    missing: dict[str, list[str]] = {}
    groundless: list[str] = []
    sizeless: list[str] = []
    if hypotheses:
        scope = getattr(record, "question_intake", None) or {}
        planned = scope.get("mode") == "literature_only" and (data is None or data.version is None)
        ground = citable | evidence_ids(record).keys()
        groundless = [h.id for h in hypotheses if not (on := rules.rests_on(h)) or {*on} - ground]
        mislabelled = [h.id for h in hypotheses if not rules.labelled(h, data)]
        over = [h.id for h in hypotheses if h.question in above]
        # the size agreed with the researcher, or left to the design stage by them
        asked = {d.subject for d in decisions if d.stop == SESOI and (d.known or d.size)}
        by_id = {q.id: q for q in questions}
        for h in hypotheses:
            way = rules.direction_of(h)
            told_apart = h.rival and h.rival_prediction.strip()
            asked_of = by_id.get(h.question)
            on = {**(asked_of.targets if asked_of else {}), **h.columns}
            no_size = h.sesoi is None and size(known_of(record), outcomes(on)) is None
            lacks = {
                "its mechanism": h.chain is None,
                "its columns": not h.columns and not planned,
                # a structure (groups, a shape) has no direction
                "a direction": h.form != "structure" and way is None and not told_apart,
                "its test": h.test is None,
                "what would refute it": not h.refuted_if.strip()
                or (no_size and (h.form == "equivalence" or way in ("< size", "> -size"))),
            }
            if left := [what for what, lacking in lacks.items() if lacking]:
                missing[h.id] = left
            if (h.form != "structure" and way is not None and no_size
                    and not {h.id, h.question} & asked):  # fmt: skip
                sizeless.append(h.id)
        said = "; ".join(f"{k}: {', '.join(v)}" for k, v in missing.items())
        found |= {
            "grounded": check(not groundless, "every hypothesis rests on a kept, checked study "
                              "or on what the data showed",
                              "some hypotheses rest on nothing, or on what neither this data "
                              "version nor a kept, checked study holds", hypotheses=groundless),
            "look": check(not mislabelled, "every hypothesis is labelled as the look ledger "
                          "records", "some hypotheses are labelled against the look ledger",
                          hypotheses=mislabelled),
            "within_ceiling": check(not over, "every hypothesis stays within its question's "
                                    "ceiling", "some hypotheses sit on a question above its "
                                    "ceiling", hypotheses=over),
            "stated": check(not missing, f"{len(hypotheses)} hypotheses, each refutable and with "
                            "its test", f"not said yet: {said}", hypotheses=list(missing)),
            "magnitude": check(not sizeless, "every directed hypothesis has the size that "
                               "matters, or the researcher left it to the design stage",
                               "some hypotheses predict a direction with no size that matters",
                               hypotheses=sizeless),
        }  # fmt: skip
    else:
        found |= dict.fromkeys(
            ("grounded", "look", "within_ceiling", "stated", "magnitude"),
            not_applicable("no hypothesis is stated"),
        )
    work = []
    if (questions and data is not None and data.version is not None
            and any(q.family in FRAMED for q in questions)
            and not any(r.reads_outcome for r in record.items(Run))):  # fmt: skip
        work.append(_work("compute on the exploration rows the quantity the question asks about, "
                          "its size and uncertainty: the hypotheses rest on it",
                          "question_run_code"))  # fmt: skip
    if empty:
        before = studies.known_before(record)
        work.append(_work("state the answer the evidence leads to" + (
                          ". Say where it goes with or against what earlier studies found (put "
                          "their size in this outcome's own unit), and cite them: "
                          + " | ".join(before) if before else ""),
                          "question_propose_hypothesis", empty))  # fmt: skip
    if unthreatened:
        work.append(_work("name what else could explain the answer (threats, rivals)",
                          "question_propose", unthreatened))  # fmt: skip
    if sizeless:
        work.append(_work("give the size that would change the decision (sesoi): the one agreed "
                          "for the study, else ask it, else set it from the literature or what is "
                          "at stake and say so in its source", "question_propose_hypothesis",
                          sizeless))  # fmt: skip
    if weak := sorted({*groundless, *missing}):
        work.append(_work("complete each in its next version (replaces)",
                          "question_propose_hypothesis", weak))  # fmt: skip
    return Row(
        found,
        bool(hypotheses) or any(q.threats or q.rivals for q in threatened),
        {
            "hypotheses": len(hypotheses),
            "a_priori": sum(1 for h in hypotheses if h.look == "before"),
            "post_hoc": sum(1 for h in hypotheses if h.look == "after"),
        },
        applicable=applies,
        why_not="no question of the Workspace holds a hypothesis: describe, explore, structure "
        "and monitor questions go on without one",
        work=work,
    )


def _critique_row(
    record: StudyRecord,
    data: DataView | None,
    questions: list[Question],
    critique: str | None,
    checks: dict[str, Any],
    infeasible: list[str],
) -> Row:
    hypotheses = current_hypotheses(record)
    untyped = [q.id for q in questions if rules.type_problems(q, data)]
    above = [q.id for q in questions if rules.ceiling_problems(q, data)]
    main = [q for q in questions if q.main and q.chosen_by]
    stopped = stopped_of(record)
    found = critique_of(record)
    if critique is None:
        critiqued = not_applicable(
            "not reviewed independently here, which the handoff says: the plan and the conclusion "
            "of the study are reviewed later"
        )
    elif critique == "stale":
        unread = unreviewed(record)
        critiqued = (
            passed("the critique ran, and what changed since repairs what it found")
            if repairs(record) and not unread
            else not_applicable(
                f"changed since the critique, a limitation: {', '.join(unread)} (cite it as the "
                "repair of the objection it answers with answer_review)"
            )
        )
    elif critique == "failed":
        why = found.reason if found else "the independent review failed"
        critiqued = not_applicable(f"not reviewed independently: {why}")
    elif critique == "not_independent":
        critiqued = passed("no independent model is set: carried to the handoff as a limitation")
    elif critique == "unavailable":
        critiqued = passed("no review of it could be had: carried to the handoff as a limitation")
    else:
        assert found is not None
        critiqued = passed(f"the critique ran on {found.model or 'another model'}")
    reviewed = found is not None and found.state == "done" or bool(review_left(record))
    if not reviewed:
        resolved = not_applicable("no independent critique ran: there is no objection to answer")
    else:
        unanswered = review_left(record)
        resolved = check(
            not unanswered,
            "every objection that matters is answered, and what the study can repair is repaired",
            f"{len(unanswered)} objections are not answered",
            objections=[f"#{i}" for i in unanswered],
        )
    chosen = check(len(main) == 1, "the main question is chosen", "no main question is chosen")
    if chosen.state != "pass":
        package = unknown("nothing to hand on yet: no main question is chosen")
    else:
        from logos_question import handoff  # the handoff reads this module

        try:
            handoff.handoff(record, data=data)
            package = passed("the package builds and is valid against its schema")
        except handoff.HandoffRefused as error:
            package = failed(f"the package does not build: {error}")
    refused: list[str] = []
    if chosen.state != "pass":
        ready = unknown("no main question is chosen yet")
    else:
        refused = handoff.not_ready(record, data)
        ready = check(
            not refused,
            "experiment design can take the package over",
            "experiment design would refuse the package: " + "; ".join(refused),
        )
    work = []
    if resolved.state == "fail":
        work.append(_work("repair in the study what each objection shows wrong, the question's "
                          "own words included, or say why it does not hold; limit is for what "
                          "takes new rows or something only a person knows",
                          "answer_review", _scope_of(resolved)))  # fmt: skip
    if refused:
        work.append(_work("repair what experiment design would refuse: " + "; ".join(refused),
                          "question_propose_hypothesis"))  # fmt: skip
    has_data = data is not None and data.version is not None
    if infeasible and has_data:
        work.append(_work("change the question so the data can answer it, and record what the "
                          "data stage must still give (question_settle)",
                          "question_propose", infeasible))  # fmt: skip
    if chosen.state == "fail" and questions:
        work.append(_work("ask the researcher to choose the main question",
                          "question_request_choose"))  # fmt: skip
    return Row(
        {
            "critique": critiqued,
            "resolved": resolved,
            "feasible": not_applicable(
                "this Run can finish as a brief; feasibility needs a data version"
            )
            if questions and not has_data else check(not infeasible and not untyped and not above,
                              "every question can be answered on the data",
                              "some questions cannot be answered on the data yet",
                              questions=sorted({*infeasible, *untyped, *above}))
            if questions else unknown("no question is proposed yet"),
            "chosen": chosen,
            "package": package,
            "ready": ready,
        },
        found is not None or bool(main) or stopped is not None,
        {
            "critique": critique,
            "feasibility": checks,
            "data_issues": {q.id: issues_for(q, hypotheses, data) for q in questions},
            "objections": review_rows(record),
            "chosen": len(main),
            "stopped": stopped is not None,
            # handing on is an action of its own (the handoff), not an exit condition
            "handed": handed_of(record) is not None,
        },
        work=work,
    )  # fmt: skip


def _handoff_row(record: StudyRecord) -> Row:
    """Whether the researcher handed the study on: a handoff published on the current research."""
    handed = handed_of(record)
    published = check(
        handed is not None,
        "the package is published for experiment design",
        "the package is not handed on yet",
    )
    work = (
        []
        if handed is not None
        else [
            _work(
                "ask the researcher to hand on, saying what is handed and its limits",
                "question_request_handoff",
            )
        ]  # fmt: skip
    )
    return Row({"published": published}, handed is not None, {"handed": handed is not None},
               work=work)  # fmt: skip


def _rows(
    record: StudyRecord,
    data: DataView | None,
    *,
    sensitive: bool | None,
    critique: str | None,
    context: Context | None,
) -> dict[str, Row]:
    """What the record says of each phase: the state of each criterion with why and the ids it
    rests on, whether the phase started, its counts, whether it applies (HYPOTHESIS does not when
    no question holds hypotheses) and the work the record shows is left in it. What only a
    benchmark or an expert can judge stays ``unknown``, naming how it is measured."""
    questions = current_questions(record)
    hypotheses = current_hypotheses(record)
    decisions: list[Decision] = list(record.items(Decision))  # type: ignore[arg-type]
    chosen = next((q for q in questions if q.main and q.chosen_by), None)
    focus = [chosen] if chosen else questions
    checks = {q.id: feasibility(q, hypotheses, data) for q in focus}
    infeasible = [k for k, items in checks.items() if not feasible(items)]
    applies = not focus or any(
        q.family in NEEDS_HYPOTHESIS or any(h.question == q.id for h in hypotheses) for q in focus
    )
    return {
        "context": _context_row(record, data, decisions, questions, sensitive, context),
        "question": _question_row(record, data, questions),
        "literature": _literature_row(record),
        "synthesis": _synthesis_row(record, focus),
        "hypothesis": _hypothesis_row(record, data, decisions, focus, applies),
        "critique": _critique_row(record, data, focus, critique, checks, infeasible),
        "handoff": _handoff_row(record),
    }


def rows(
    record: StudyRecord, data: DataView | None, context: Context | None = None
) -> dict[str, Row]:
    """The state of each phase's exit conditions, read from the record (the researcher's answers,
    the independent critique, the handoff) and, for the context map, from the Context Assembly
    Engine's manifest (``context``): what the platform's phase service reads."""
    return _rows(
        record, data, sensitive=sensitive_of(record), critique=critique_state(record),
        context=context,
    )  # fmt: skip


def progress(
    record: StudyRecord, data: DataView | None, context: Context | None = None
) -> list[dict[str, Any]]:
    """The phases as the platform shows them (``PhasePlan.progress``)."""
    return PLAN.progress(rows(record, data, context), PLAN.current(record))
