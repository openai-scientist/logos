"""The seven phases of the question Workspace, on the phase engine every kind shares.

Each phase is worth something to the study and owes the outputs that carry that worth:

1. CONTEXT, understand the problem: Problem Statement, Research Context, Context Map.
2. QUESTION, define the questions: Research Questions, Question Type, Completion Criteria,
   Claim Ceiling. No outcome and no hypothesis is required.
3. LITERATURE, survey what is known: Literature Collection, Screening Records, Evidence Cards,
   Literature Map (PRISMA when the review calls for it).
4. SYNTHESIS, put the evidence together: Evidence Matrix, Research Gaps grounded on the cards,
   Theory Candidates, Conceptual Relationships.
5. HYPOTHESIS, state what is expected: 0..N Hypothesis Records (effect, performance, structure,
   equivalence; a priori or post hoc), Conceptual Framework, Falsification Criteria. None is
   forced: the phase does not apply when no question holds a hypothesis.
6. CRITIQUE, review and repair: Independent Critique, Readiness Assessment, Research Brief, Design
   Handoff Package. The review finds limits and additions; what stays open is a limitation.
7. HANDOFF, hand on: the researcher approves handing the package on (the agent asks on a card,
   as the data Workspace asks to publish); the package then goes to design through a Link.

The phases are best done in order: each marks its minimum (``MINIMUM``), the conditions it cannot be
left forward without, and the agent tools that do its work (``TOOLS``), refused in the others.
Each exit condition checks one output, read by code from the study record; the stops where a
person decides (``Decision.stop``) are exit conditions, so no phase passes on an agent's word.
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
from logos_data.review import COMPLETE, ENDED, ReviewFinding
from logos_data.review import open_blockers as unmet_findings
from logos_question import ethics, framing, hypothesis_candidates, review, rules, synthesis
from logos_question.cards import current as current_cards
from logos_question.data_view import LEAD, DataView, evidence_ids, leads, says_no
from logos_question.families import FORMS, HYPOTHESES
from logos_question.feasibility import feasibility, feasible, issues_for
from logos_question.objects import (
    Appraisal,
    CausalSketch,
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
    Protocol,
    Purpose,
    Question,
    Resolution,
    ScreeningDecision,
    SearchRun,
    SourceCard,
    Stopped,
    StudyGroup,
)

PLAN = PhasePlan(
    name="question",
    phases=(
        Phase(
            "context",
            "Context: understand the problem",
            "Know what problem the study serves and which decision its answer changes, what the "
            "data and the documents are about and what the study may touch, before any question "
            "is asked: a question asked without it answers nothing anyone needs.",
            Roles(
                code=(
                    "reads the data Workspace as pinned, the documents page by page and the "
                    "decisions on the record into the context map, and names each source it could "
                    "not read"
                ),
                agent=(
                    "reads the sources the researcher chose first, states the problem in plain "
                    "words and asks what the answer is for"
                ),
                researcher=(
                    "says what the answer is for and what A and B would change, confirms the "
                    "domain, says whether the study is sensitive and answers the ethics checklist"
                ),
            ),
            (
                Output(
                    "problem",
                    "Problem Statement",
                    "what the answer is for, and what answer A and answer B each lead to",
                ),
                Output(
                    "research_context",
                    "Research Context",
                    "the domain, whether the study touches sensitive data, and its ethics",
                ),
                Output(
                    "context_map",
                    "Context Map",
                    "every source the study rests on (documents, pinned data, decisions), "
                    "each read, restricted or with its gap named; none stale",
                ),
            ),
            (
                Exit(
                    "goal",
                    "problem",
                    "the researcher said what the answer is for and what answer A and B lead to",
                    "Say what the answer is for: if it comes out A, what will you do; if B, what "
                    "will you do differently. If A and B lead to the same action, the question "
                    "is not worth asking yet.",
                ),
                Exit(
                    "intake",
                    "context_map",
                    "every project document the researcher chose in the Research Intake is in "
                    "the context map, by its sha256",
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
                    "every document's extraction is known: its pages, and each page it could "
                    "not read with why",
                    "Open the context: a document that could not be read says why; give it "
                    "again as text if it matters.",
                ),
                Exit(
                    "mapped",
                    "context_map",
                    "no source in the context map is stale or in conflict without the "
                    "researcher's decision",
                    "Open the context: a source marked stale has a newer version; choose to "
                    "move to it or keep the one pinned, and settle any conflict.",
                ),
                Exit(
                    "domain",
                    "research_context",
                    "the domain is known, confirmed by a person, or there is no data",
                    "Confirm what the data is about (for example banking, health, materials), "
                    "so the search finds the right studies.",
                ),
                Exit(
                    "sensitive",
                    "research_context",
                    "the researcher said whether the study touches sensitive data",
                    "Say whether the data holds sensitive information or concerns a vulnerable "
                    "group. If you are not sure, say you do not know.",
                ),
                Exit(
                    "ethics",
                    "research_context",
                    "the five questions of the ethics checklist are answered, when the study "
                    "touches sensitive data",
                    "Answer the five short ethics questions; a sentence or two each is enough.",
                ),
            ),
        ),  # fmt: skip
        Phase(
            "question",
            "Question: define the questions",
            "Open the directions the data handoff, your own analysis of its rows and the problem "
            "give, each a question that says what it rests on, its type and how far its answer "
            "may claim. None is chosen here: the literature and the synthesis come first. No "
            "outcome and no hypothesis is required: describing or exploring is a question too.",
            Roles(
                code=(
                    "sets each question's claim ceiling from its type and the data, and refuses a "
                    "question that names columns the data lacks"
                ),
                agent=(
                    "reads the whole data handoff, analyses the rows itself and opens questions "
                    "in different directions, each with what it rests on"
                ),
                researcher=(
                    "keeps, edits or adds questions; no outcome and no hypothesis is required"
                ),
            ),
            (
                Output("questions", "Research Questions", "the candidate questions"),
                Output(
                    "grounds",
                    "Grounds",
                    "what each question rests on, and what of the data handoff opens none yet",
                ),
                Output(
                    "type", "Question Type", "each question's type and the columns its type needs"
                ),
                Output("completion", "Completion Criteria", "when each question is answered"),
                Output(
                    "ceiling",
                    "Claim Ceiling",
                    "how far each answer may claim, set by code from its type and the data",
                ),
            ),
            (
                Exit(
                    "candidates",
                    "questions",
                    "the candidate questions are proposed, each saying why it matters or under "
                    "a written purpose",
                    "Let the agent propose a few candidate questions that go in different "
                    "directions, or add your own; say why each matters.",
                ),
                Exit(
                    "grounded",
                    "grounds",
                    "every question says what opened it: items of the data handoff, your own "
                    "analyses, a document or a paper",
                    "Give each question the ids it rests on (refs).",
                ),
                Exit(
                    "examined",
                    "grounds",
                    "the data handoff is input, not the answer: every column it ties "
                    "to the outcome that no subgroup search took in was searched in this "
                    "study, or noted why not",
                    "Search the columns the data stage left out with question_analyse_data on the "
                    "exploration rows, or say why not.",
                ),
                Exit(
                    "framed",
                    "type",
                    "a comparison, association, prediction or effect question names its "
                    "population (PICO)",
                    "Say who or what the question is about: the population, the setting.",
                ),
                Exit(
                    "typed",
                    "type",
                    "every question names the columns its type needs, in the data version",
                    "Each question names which column is the outcome and which are the "
                    "factors, or the columns it describes.",
                ),
                Exit(
                    "done_when",
                    "completion",
                    "every question says when it is answered",
                    "Say for each question what answer would settle it: a number, a "
                    "comparison, a pattern found or not.",
                ),
                Exit(
                    "within_ceiling",
                    "ceiling",
                    "no question claims more than its ceiling",
                    "Ask no more than the data allows: observational data cannot show cause "
                    "and effect; lower the claim or change the question.",
                    integrity=True,
                ),
            ),
        ),  # fmt: skip
        Phase(
            "literature",
            "Literature: survey what is known",
            "Find what is already known, the papers the researcher chose first and then the "
            "public literature, chosen by criteria written before reading, each kept study with "
            "a quote checked word for word and its quality appraised.",
            Roles(
                code=(
                    "searches the open sources, checks every quote word for word against the text "
                    "it came from and counts the PRISMA flow"
                ),
                agent=(
                    "writes the criteria, looks up the researcher's papers first, then searches, "
                    "screens and appraises each study"
                ),
                researcher=(
                    "confirms the criteria and each appraisal, and pastes a full text when an "
                    "abstract does not hold the quote"
                ),
            ),
            (
                Output("collection", "Literature Collection", "the studies searched and screened"),
                Output(
                    "screening",
                    "Screening Records",
                    "the criteria written before screening, and why each study was kept or "
                    "left out",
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
                    "every paper the researcher chose in the Research Intake has a card, or the "
                    "search says why it was not found",
                    "Look up the papers you chose first; a paper not found needs its text pasted.",
                ),
                Exit(
                    "scope",
                    "collection",
                    "every search names the sources it searched and the ones it could not reach",
                    "Let the agent search: each search records its sources and failures.",
                ),
                Exit(
                    "protocol",
                    "screening",
                    "the search strategy is written: the criteria before any screening, and "
                    "every search with its queries",
                    "Write down how studies are chosen before reading any, so you do not keep "
                    "only those that agree with you. You can start from the agent's criteria.",
                ),
                Exit(
                    "screened",
                    "screening",
                    "every study found is screened: kept, passed on or set aside by a line of "
                    "the criteria, with its reason",
                    "Let the agent search and screen studies against the criteria.",
                ),
                Exit(
                    "assessment",
                    "screening",
                    "eligible reports are assessed at the depth promised in the protocol",
                    "Record title and abstract decisions in order. Try full text for eligible "
                    "reports and record a reason when the text is unavailable.",
                ),
                Exit(
                    "quotes",
                    "cards",
                    "every study kept has its quote checked word for word",
                    "Give each kept study a quote copied word for word from its full text or "
                    "abstract. If a paper is important and inaccessible, record that limitation "
                    "and accept a copy the researcher adds within the approved source scope.",
                    integrity=True,
                ),
            ),
        ),  # fmt: skip
        Phase(
            "synthesis",
            "Synthesis: put the evidence together",
            "Set what the data handoff shows, your own analyses and the papers side by side for "
            "each open question; add, revise or take back questions with what they teach "
            "together; then the researcher chooses the main one, with the gap it fills and the "
            "theory that explains its expected answer.",
            Roles(
                code="checks every gap rests on kept cards and draws the evidence matrix",
                agent=(
                    "names the gaps and their grounds, proposes a theory and drafts the causal "
                    "graph of an effect question"
                ),
                researcher="chooses the main question, the gap it fills and the theory",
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
                    "theory",
                    "Theory Candidates",
                    "the theory that explains the expected answer, when a question needs one",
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
                    "the researcher chose the main question among the open ones, and it says "
                    "when it is answered",
                    "Compare the open questions on what the data, your analyses and the papers "
                    "show for each, then choose one; the others go on with the handoff.",
                ),
                Exit(
                    "evidence",
                    "matrix",
                    "there is checked evidence to compare, or a scoped report explains what "
                    "prevented extraction",
                    "Use the review work to extract findings from readable eligible papers. "
                    "Record the assessed limits if sources could not support a synthesis.",
                ),
                Exit(
                    "appraised",
                    "matrix",
                    "every kept study has its design, risk of bias and fit to this data "
                    "appraised, confirmed by a person",
                    "Look over the quality rating the agent filled in for each kept study, fix "
                    "it if needed, then confirm.",
                ),
                Exit(
                    "gaps",
                    "gaps",
                    "the gaps are named, each of a kind",
                    "Name what the studies have not answered yet (a gap), each resting on the "
                    "studies you kept.",
                ),
                Exit(
                    "grounded",
                    "gaps",
                    "every gap rests on the cards it cites, each kept with a checked quote",
                    "A gap rests on studies you kept; cite them, or drop the gap.",
                    integrity=True,
                ),
                Exit(
                    "novelty",
                    "gaps",
                    "every gap says where and up to when it was searched, so it claims no more "
                    "than that",
                    "Say for each gap which sources were searched and up to when.",
                ),
                Exit(
                    "gap_chosen",
                    "gaps",
                    "the gap worth the study is chosen",
                    "The agent chooses the gap and says why; name another if you prefer.",
                ),
                Exit(
                    "theory",
                    "theory",
                    "a theory is chosen, with its mechanism, when a question needs hypotheses",
                    "The agent chooses the theory that explains why the result is expected and "
                    "says why; name another if you prefer.",
                ),
                Exit(
                    "related",
                    "relationships",
                    "every effect question draws its causal graph",
                    "For a cause-and-effect question, draw how the factors affect each other; "
                    "the agent can draft it.",
                ),
            ),
        ),  # fmt: skip
        Phase(
            "hypothesis",
            "Hypothesis: state what is expected",
            "State what the study expects so that a result can prove it wrong: each hypothesis "
            "of one of four forms (effect, performance, structure, equivalence), labelled a "
            "priori or post hoc from the look ledger, with the rivals that could explain the "
            "same result. Every study hands design at least one: this is the only way on.",
            Roles(
                code=(
                    "labels each hypothesis a priori or post hoc from the look ledger, writes its "
                    "refutation from the prediction and counts what each type allows"
                ),
                agent="proposes hypotheses from the theory, names the threats and the rivals",
                researcher="reviews the rivals and the graph; never has to accept a hypothesis",
            ),
            (
                Output(
                    "records",
                    "Hypothesis Records",
                    "the main hypothesis and each rival the evidence supports (up to 4 a question)",
                ),
                Output(
                    "framework",
                    "Conceptual Framework",
                    "the threats and rival explanations of each question, and who settled them",
                ),
                Output(
                    "falsification",
                    "Falsification Criteria",
                    "for each hypothesis, its form and the result that would refute it",
                ),
            ),
            (
                Exit(
                    "standing",
                    "records",
                    "every hypothesis belongs to a question, and every question holds the "
                    "number its type allows",
                    "Each question needs the number of hypotheses its kind allows: one main "
                    "hypothesis, maybe rivals.",
                    # the handoff refuses a question short of its number, and a hypothesis added
                    # after the final review needs another review round: no reason waives it here
                    integrity=True,
                ),
                Exit(
                    "grounded",
                    "records",
                    "every hypothesis rests on a theory with a kept, checked study",
                    "Cite the kept study the theory comes from.",
                ),
                Exit(
                    "mechanism",
                    "records",
                    "every hypothesis says the mechanism that leads from the theory to it",
                    "Say how the theory leads to the expected result.",
                ),
                Exit(
                    "measured",
                    "records",
                    "every hypothesis names the columns that measure it",
                    "Name the columns each hypothesis is tested on.",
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
                    "every question of an association, comparison or effect names its threats "
                    "and rival explanations",
                    "Name what else could produce the same result: a confounder, how the "
                    "sample was chosen, or the effect running the other way.",
                ),
                Exit(
                    "reviewed",
                    "framework",
                    "the rivals and the causal graph are settled, by a person or by the agent",
                    "Look over the other explanations and the graph; add or correct any.",
                ),
                Exit(
                    "prediction",
                    "falsification",
                    "every hypothesis predicts a direction, or a rival says how its prediction "
                    "differs",
                    "Say which way the result should go.",
                ),
                Exit(
                    "falsifiable",
                    "falsification",
                    "every hypothesis has a valid form and the result that refutes it; an "
                    "equivalence names its smallest difference that matters first",
                    "Each hypothesis says what result would prove it wrong; the agent can "
                    "draft it.",
                ),
                Exit(
                    "magnitude",
                    "falsification",
                    "every hypothesis that predicts a direction says how large an "
                    "effect matters, as the researcher gave it, or the researcher was asked and "
                    "left it to the design stage",
                    "Say what size of effect would change your decision.",
                ),
                Exit(
                    "tested",
                    "falsification",
                    "every hypothesis hands design its test, in the shape its question "
                    "takes: what is computed to judge it, the unit of analysis, which rows test "
                    "it, and what result supports, refutes or leaves it undecided",
                    "Give each hypothesis its test plan (test_json), as a design stage would run "
                    "it, and what each result changes for the purpose.",
                ),
                Exit(
                    "challenged",
                    "framework",
                    "before the hypotheses are fixed, a reviewer on another model "
                    "challenged the chosen question (unless it did so before the choice), its "
                    "leads, rivals and tests, scored every candidate and hypothesis 1 to 10 "
                    "with its evidence, and every point that could change the answer is "
                    "answered, accepted and acted on or rejected with the evidence, and the "
                    "reviewer's recheck finds it resolved",
                    "Once the main question and its hypotheses are drafted, ask for the challenge "
                    "(question_request_challenge), recheck each point of high severity on the "
                    "data and answer it (question_answer_challenge, all at once): the reviewer "
                    "then "
                    "rereads the answers by itself.",
                ),
            ),
        ),  # fmt: skip
        Phase(
            "critique",
            "Critique: review and finish",
            "Have the work checked by a reviewer who did not make it, know whether it is ready "
            "for experiment design, and hold the brief and the package the design Workspace "
            "would receive. The critic changes nothing; the researcher decides, and chooses "
            "when to hand on.",
            Roles(
                code=(
                    "checks each question can be answered on the data and keeps the critique stale "
                    "once a question or hypothesis changes"
                ),
                agent=(
                    "answers the critic's objections in plain words and prepares the brief; the "
                    "critic, on another model, only reads and objects"
                ),
                researcher=(
                    "runs or reads the critique, chooses the main question or stops, looks at the "
                    "ethics again, and alone decides to hand on through the manager's approval"
                ),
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
                    "the document experiment design would receive, with the ethics looked at again",
                ),
            ),
            (
                Exit(
                    "critique",
                    "critique",
                    "a critic on another model, reading only the record, reviewed the current "
                    "version",
                    "Wait for the independent critique, then read its comments.",
                ),
                Exit(
                    "resolved",
                    "critique",
                    "every objection of the critique that could change the answer is "
                    "answered: repaired in the study, disagreed with a reason, or, when the "
                    "repair takes data or a decision the study does not have, carried as a "
                    "limitation",
                    "Answer the objections of high severity; the others are limitations.",
                ),
                Exit(
                    "feasible",
                    "readiness",
                    "every candidate question can be answered on the data: its columns, their "
                    "time order, its groups and, for a hypothesis stated after looking, unseen "
                    "rows",
                    "A question cannot be answered on this data yet: open its feasibility list "
                    "to see what is missing, then change the question or stop and say what "
                    "data is needed.",
                ),
                Exit(
                    "chosen",
                    "brief",
                    "the researcher chose the main question, or stopped saying why the data "
                    "cannot answer it",
                    "Choose one main question. If the data cannot answer any, stop and say "
                    "why: that is a valid result too.",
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
                    "experiment design can take the study over: a chosen question, hypotheses it "
                    "can test, a review that read them, and the data the package pins",
                    "Repair what experiment design would refuse in the package.",
                ),
                Exit(
                    "ethics",
                    "package",
                    "the ethics checklist is looked at again, when the study touches sensitive "
                    "data",
                    "Look over the ethics checklist once more before handing on.",
                ),
            ),
        ),  # fmt: skip
        Phase(
            "handoff",
            "Handoff: hand on to design",
            "Hand the study on to experiment design: the main question with its hypotheses, or "
            "the stop with its reason, and every limit the review and the readiness found. The "
            "researcher approves it; code refuses only what would mislead design.",
            Roles(
                code=(
                    "builds the package, refuses a claim on an unfound quote or a column known "
                    "only after the outcome, and carries every open objection as a limitation"
                ),
                agent=(
                    "asks the researcher to hand on (question_request_handoff), saying in plain "
                    "words what is handed and the limits it carries"
                ),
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
                    "Use question_preview_handoff, then question_request_handoff.",
                    integrity=True,
                ),
            ),
        ),  # fmt: skip
    ),
)
#: The exit conditions each phase cannot be left forward without (``Exit.minimum``).
MINIMUM: dict[str, tuple[str, ...]] = {
    "context": ("goal", "sensitive"),
    "question": ("candidates", "typed", "within_ceiling"),
    "literature": ("screened", "quotes"),
    "synthesis": ("evidence", "grounded", "question_chosen"),
    "hypothesis": ("standing", "measured", "look", "within_ceiling", "falsifiable", "challenged"),
    "critique": ("critique", "chosen", "package", "ready"),
    "handoff": ("published",),
}
#: Tools displayed with each phase's work. Research drafts can be written across phases.
TOOLS: dict[str, tuple[str, ...]] = {
    "context": ("question_write_purpose",),
    "question": ("question_propose", "question_withdraw", "question_analyse_data",
                 "question_run_code", "question_settle_timing", "question_note_leads"),
    "literature": ("question_note_paper", "question_screen_round", "question_write_protocol",
                   "question_record_review_scope"),
    "synthesis": ("question_note_paper", "question_add_gap", "question_draw_dag",
                  "question_propose", "question_withdraw",
                  "question_propose_hypothesis_candidates", "question_request_choose",
                  "question_record_review_scope", "question_link_study_reports",
                  "question_compare_evidence"),
    "hypothesis": ("question_run_code", "question_settle_timing",
                   "question_propose_hypothesis", "question_withdraw_hypothesis",
                   "question_name_threats", "question_draw_dag", "question_request_challenge",
                   "question_answer_challenge"),
    "critique": ("run_final_review", "question_propose_hypothesis", "question_run_code",
                 "question_request_correct"),
    "handoff": ("question_request_handoff", "run_final_review"),
}  # fmt: skip
PLAN = replace(
    PLAN,
    cross_phase_tools=frozenset(
        name
        for names in TOOLS.values()
        for name in names
        if name
        not in {
            "question_request_handoff",
            "run_final_review",
        }
    ),
    open_with_reasons=True,
    no_empty=True,
    guidance=(
        "The phases are steps done one after the other. Read, look and compute freely in any "
        "phase; every look is recorded. You end each phase (propose_phase_change): its minimum "
        "says only that you may leave, and the exit conditions still open there are carried to "
        "the handoff as limitations. Propose the move once more work there would no longer "
        "change the question, the gap, the rivals or the size you expect. This is the most open "
        "of the Workspaces: follow what the evidence opens. Spend your calls on that work, not "
        "on records: analyse the rows in your notebook (question_run_code, "
        "question_analyse_data) to open directions as well as to check them, read in full the "
        "papers that could change a direction and note each once (question_note_paper), and let "
        "code keep the bookkeeping. With a data handoff, its whole package is the ground the "
        "study stands on: read it to the last page once, before you word a question, and later "
        "only the part (question_read_data) or topic (read_input) you need (dictionary, "
        "profile, findings, patterns, subgroups, relations between columns, limits, the "
        "questions it left), go on from it with your own analysis, and open a question for each "
        "different thing it shows could be learnt (who, when, under what condition, through "
        "what, how stable, how measured), each with the ids it rests on; one question reworded "
        "is not a second direction, and a question opened only to have another one beside the "
        "first is worth nothing. Keep them open while you read: search the literature for each "
        "direction, to explain, contradict, bound or extend it, and open new ones where a paper "
        "and the data disagree or a paper asks what these rows can answer. In synthesis set the "
        "package, your analyses and the papers side by side, add, revise (replaces) or take "
        "back questions, then ask for the choice of the main one on what each would teach; its "
        "fit to the stated purpose is one reason among others, and the researcher decides. Only "
        "the main question takes formal hypotheses, because the rows held out are read once; "
        "they differ in what explains the result, not only in which side wins. The other "
        "directions go on with the handoff, with what they rest on and why they were not "
        "chosen. Without a data handoff the literature is the ground: search it freely, and let "
        "its gaps and disagreements open the directions. Go back to an earlier phase "
        "(propose_phase_change with a reason) only for work there that would change the result. "
        "A minimum condition you truly cannot meet may be left open with propose_phase_change and "
        "your reason for it (open_reasons): say what was tried and what is missing; the "
        "researcher decides, the handoff carries it, and an integrity condition is never left "
        "open. The gap, the theory and the rivals are yours to settle: put them at their stop with "
        "the option you take recommended; nobody waits, and the researcher reads them at the "
        "handoff. Never ask what the brief, a document or an earlier answer already says. "
        "Ask for approval on formal selection, changes to the approved purpose, and "
        "publication."
    ),
    phases=tuple(
        replace(
            phase,
            tools=TOOLS[phase.key],
            exits=tuple(replace(e, minimum=e.key in MINIMUM[phase.key]) for e in phase.exits),
        )
        for phase in PLAN.phases
    ),
)
FIRST = PLAN.first
#: The stops where a person decides, as ``Decision.stop`` reads them.
GOAL, DOMAIN, ETHICS, GAP, THEORY, RIVALS = "goal", "domain", "ethics", "gap", "theory", "rivals"
#: The stop where the researcher gives the smallest effect that matters to their decision, on a
#: hypothesis (or its question); "the design stage sets it" is an answer too.
SESOI = "sesoi"
#: The stop where the researcher says whether the study touches sensitive data or a vulnerable
#: group: ``choice`` "yes" or "no"; "I don't know" (``known`` False) counts as yes, so the
#: ethics checklist is asked rather than skipped.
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
    """Whether the study touches sensitive data, as the researcher last said; None when not
    asked yet. Not knowing counts as yes."""
    said = [d for d in record.items(Decision) if d.stop == SENSITIVE]  # type: ignore[attr-defined]
    if not said:
        return None
    last = said[-1]
    return not last.known or not says_no(last.choice)  # type: ignore[attr-defined]


def critique_of(record: StudyRecord) -> Critique | None:
    """The latest critique that ended, else the last attempt; None when none ran. An attempt that
    failed since never hides the findings of the one before."""
    found = list(record.items(Critique))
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
    """Identify the evidence and framing the reviewer is asked to evaluate."""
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
        review.LITERATURE_SCOPE,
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
        }
    )


def publication_basis(record: StudyRecord) -> str:
    """The research result plus decisions that can affect delivery and its limitations."""
    kinds = (Critique, Decision, PhaseSummary, Resolution, Stopped)
    decisions = sorted({item.id for kind in kinds for item in record.items(kind)})
    return sha256({"research": review_basis(record), "decisions": decisions})


def critique_state(record: StudyRecord) -> str | None:
    """The outcome of the latest attempt, or stale after its research basis changed."""
    found = critique_of(record)
    if found is None:
        return None
    if found.state == "unavailable":  # it read nothing, so no change makes it stale
        return found.state
    stop = stopped_of(record)
    include_stop = bool(stop and stop.id in found.on)
    if found.basis_sha256 is None:  # an older critique names only the ids it read
        if sorted(found.on) != subjects(record, include_stop=include_stop):
            return "stale"
    elif found.basis_sha256 != review_basis(record, include_stop=include_stop):
        return "stale"
    return found.state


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


def open_blockers(record: StudyRecord, *, include_stale: bool = False) -> list[dict]:
    review = critique_of(record)
    if (
        review is None
        or review.state != "done"
        or (not include_stale and critique_state(record) != "done")
    ):
        return []
    return unmet_findings(review_points(record, review))


def review_points(record: StudyRecord, critique: Critique) -> list[ReviewFinding]:
    """The findings of ``critique`` that stand on the record, each with the answer it got."""
    answered = resolutions(record, critique)
    return [
        ReviewFinding(
            index=index,
            severity=o.severity,
            purpose="research",
            text=o.text,
            evidence=[o.subject],
            clear_when=o.clear_when,
            rule=o.rule if o.blocking else None,
            outcome=answered[index].outcome if index in answered else None,
            needs=answered[index].needs if index in answered else "",
        )
        for index, o in enumerate(critique.objections)
        if o.status == "open"
    ]


def resolutions(record: StudyRecord, critique: Critique) -> dict[int, Resolution]:
    """The latest answer to each objection of ``critique``, by its number."""
    out: dict[int, Resolution] = {}
    for r in record.items(Resolution):
        if r.critique == critique.id:  # type: ignore[attr-defined]
            out[r.objection] = r  # type: ignore[attr-defined,assignment]
    return out


def resolve(
    record: StudyRecord,
    *,
    objection: int,
    outcome: str,
    why: str,
    by: str,
    evidence: list[str] | None = None,
    needs: str = "",
) -> Resolution:
    """The researcher's answer to objection ``objection`` of the latest critique."""
    found = critique_of(record)
    if found is None:
        raise ValueError("no critique ran: there is no objection to answer")
    if not 0 <= objection < len(found.objections):
        raise ValueError(f"the critique has {len(found.objections)} objections, numbered from 0")
    if not why.strip():
        raise ValueError("say why: an objection is answered with a reason")
    made = Resolution(
        critique=found.id,
        objection=objection,
        outcome=outcome,  # type: ignore[arg-type]
        why=why.strip(),
        by=by,
        evidence=evidence or [],
        needs=needs.strip() if outcome == "confirmed" else "",
        based_on=[found.id],
    )
    return record.append(made)  # type: ignore[return-value]


def unreviewed(record: StudyRecord) -> list[str]:
    """The main question and its hypotheses that the latest review did not read: each is read
    when its id is among what the review read, or it is a revision of something read, cited as
    the repair of an objection (a ``fixed`` answer with it as evidence). With no review done, or
    no main question, everything handed counts as unread."""
    found = critique_of(record)
    main = [q for q in latest(list(record.items(Question))) if q.main and q.chosen_by]
    if not main:
        return []
    handed = [main[0], *(h for h in current_hypotheses(record) if h.question == main[0].id)]
    if found is None or found.state != "done":
        return [item.id for item in handed]
    read = set(found.on)
    cited = {e for r in resolutions(record, found).values() if r.outcome == "fixed"
             for e in r.evidence}  # fmt: skip
    by_id = _stated(record)
    # a version made only by the choice of the main question is the one the review read
    chosen_only = {
        q.id: q.based_on[0] for q in record.items(Question)
        if q.based_on and q.based_on[0] in by_id and q.model_dump(exclude=_CHOICE)
        == by_id[q.based_on[0]].model_dump(exclude=_CHOICE)
    }  # fmt: skip

    def was_read(item) -> bool:
        if item.id in read or chosen_only.get(item.id) in read:
            return True
        line = _line(item.id, by_id)
        return bool(line & read) and bool(line & cited)

    return [item.id for item in handed if not was_read(item)]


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


def beyond_review(record: StudyRecord) -> list[str]:
    """What is handed and is new since the latest review: no version of it was read, so no answer
    to an objection can stand for reading it. Only another review reads it."""
    found = critique_of(record)
    if found is None or found.state != "done":
        return []
    read, by_id = set(found.on), _stated(record)
    return [i for i in unreviewed(record) if not _line(i, by_id) & read]


def made_since(record: StudyRecord, critique: Critique) -> set[str]:
    """What the study recorded after ``critique`` (a revision, a run, a decision), the answers to
    it left out: what can show an objection repaired."""
    ids = [(item.id, type(item)) for item in record.items()]
    at = next((i for i, (key, _) in enumerate(ids) if key == critique.id), len(ids))
    return {key for key, kind in ids[at + 1 :] if kind is not Resolution}


def review_left(record: StudyRecord) -> tuple[list[int], list[int]]:
    """What the review of the study still asks of it, by objection number: those not answered,
    and those confirmed that the study can repair itself (``Resolution.needs`` empty)."""
    found = critique_of(record)
    if found is None or found.state != "done":
        return [], []
    asked = [p for p in review_points(record, found) if p.asks]
    return [p.index for p in asked if not p.rechecked], [p.index for p in asked if p.rechecked]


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
        domain = check(_stopped(decisions, DOMAIN), "the researcher confirmed the domain",
                       "the domain of the data is not confirmed")  # fmt: skip
    answered = ethics.answers(record)
    unanswered = [k for k in ethics.KEYS if k not in answered]
    if sensitive is None:
        is_sensitive = failed("the researcher has not said whether the study is sensitive")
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
        work.append(_work("record what the answer is for from what the person already wrote; ask "
                          "only for what they did not say (what A and B would change)",
                          "question_write_purpose, or ask_researcher (stop goal)"))  # fmt: skip
    if domain.state == "fail":
        work.append(
            _work("ask the researcher to confirm the domain", "ask_researcher (stop domain)")
        )
    if is_sensitive.state == "fail":
        work.append(_work("ask whether the study touches sensitive data",
                          "ask_researcher (stop sensitive)"))  # fmt: skip
    if checklist.state == "fail":
        work.append(_work("ask the unanswered ethics items, one at a time",
                          "ask_researcher (stop ethics)", unanswered))  # fmt: skip
    if mapped["mapped"].state == "fail":
        work.append(
            _work(
                "tell the researcher which sources are stale and ask whether to move to "
                "the newer version",
                "context_index",
                _scope_of(mapped["mapped"]),
            )
        )
    if mapped["intake"].state == "fail":
        work.append(_work("tell the researcher which chosen documents are missing",
                          "context_index", _scope_of(mapped["intake"])))  # fmt: skip
    if mapped["extracted"].state == "fail":
        work.append(_work("read the documents with no extraction state", "context_read",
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
    from logos_question.data_view import (
        unopened_parts,
        unsearched,
        unused_by_part,
        unused_leads,
    )

    found, unused = leads(record), unused_leads(record)
    # what the package still holds that opens nothing: said for the agent and the reader to see,
    # never a debt to write off one by one
    opened = {
        "leads": len(found),
        "leads_unused": unused,
        "package_parts_unopened": unopened_parts(record),
    }
    lead_work = []
    noted = {d.subject for d in record.items(Decision) if d.stop == LEAD}  # type: ignore[attr-defined]
    left = [c for c in unsearched(record) if f"column:{c}" not in noted]
    examined = check(not left, "every column the handoff ties to the outcome was searched",
                     "the data handoff ties these columns to the outcome but no subgroup "
                     "search took them in", columns=left)  # fmt: skip
    if left:
        lead_work.append(_work(
            "the handoff is input, not the answer: search these columns yourself "
            "(question_analyse_data, subgroups, with the columns already searched) "
            "or note why not (question_note_leads, lead column:<name>)",
            "question_analyse_data", left))  # fmt: skip
    if not questions:
        none_yet = unknown("no question is proposed yet")
        return Row(
            {"candidates": failed("no question is proposed yet"), "framed": none_yet,
             "grounded": none_yet, "examined": examined,
             "typed": none_yet, "done_when": none_yet, "within_ceiling": none_yet},
            False, {"questions": 0, **opened},
            work=[_work("read the whole data handoff, analyse its rows and open the questions they "
                        "give, each with what it rests on" if found else
                        "open the questions the problem and the sources give", "question_propose"),
                  *lead_work],
        )  # fmt: skip
    purpose = framing.purpose(record)
    aimless = [] if purpose else [q.id for q in questions if not q.why_it_matters.strip()]
    framed_qs = [q for q in questions if q.family in FRAMED]
    unframed = [q.id for q in framed_qs if not (q.population.strip() or q.unit.strip())]
    untyped = [q.id for q in questions if rules.type_problems(q, data)]
    open_ended = [q.id for q in questions if not q.done_when.strip()]
    above = [q.id for q in questions if rules.ceiling_problems(q, data)]
    bare = [q.id for q in questions if q.source == "agent" and not q.refs]
    criteria = {
        "candidates": check(not aimless, f"{len(questions)} questions, each with its aim",
                            "some questions say neither why they matter nor under which purpose",
                            questions=aimless),
        "grounded": check(not bare, "every question says what opened it",
                          "some questions do not say what opened them", questions=bare)
        if found else not_applicable(
            "the data handoff holds no lead (no data, or nothing its tests kept)"
        ),
        "examined": examined,
        "framed": check(not unframed, "every comparative question names its population",
                        "some comparative questions name no population", questions=unframed)
        if framed_qs else not_applicable(
            "no comparison, association, prediction or effect question: no frame is forced"
        ),
        "typed": check(not untyped, "every question names the columns its type needs",
                       "some questions miss columns their type needs", questions=untyped),
        "done_when": check(not open_ended, "every question says when it is answered",
                           "some questions do not say when they are answered",
                           questions=open_ended),
        "within_ceiling": check(not above, "every question stays within its ceiling",
                                "some questions claim more than their ceiling", questions=above),
    }  # fmt: skip
    work = []
    if bare and found:
        work.append(_work("say what opened each question (refs), in its next version",
                          "question_propose (replaces)", bare))  # fmt: skip
    if unused:
        if gaps := opened["package_parts_unopened"]:
            work.append(_work("no question rests yet on these parts of the data handoff: "
                              + ", ".join(gaps) + "; read them (question_read_data) and say "
                              "whether one opens a direction", "question_propose"))  # fmt: skip
        left = unused_by_part(record)
        work.append(_work(f"{len(unused)} of {len(found)} leads of the data handoff open no "
                          "question yet, by part: "
                          + "; ".join(f"{k} {v['leads']} (e.g. {v['one']})"
                                      for k, v in left.items())
                          + ". Look whether a part gives a direction of its own or changes the "
                          "answer of one you hold (nothing is owed for the rest)",
                          "question_propose", unused))  # fmt: skip
    open_time = sorted({
        item["key"].removeprefix("time:")
        for q in questions if data is not None
        for item in feasibility(q, [], data)
        if item["key"].startswith("time:") and item["met"] is None
    })  # fmt: skip
    if open_time:
        work.append(_work("settle whether each predictor the data stage left open is known before "
                          "the outcome, from the data's documents, else by asking the researcher",
                          "question_settle_timing", open_time))  # fmt: skip
    if aimless:
        work.append(_work("say why each question matters (why_it_matters), or write the purpose",
                          "question_propose (replaces)", aimless))  # fmt: skip
    if unframed:
        work.append(_work("name the population of the comparative question",
                          "question_propose (replaces)",
                          unframed))  # fmt: skip
    if untyped:
        work.append(_work("name the columns the question's type needs, in its next version or "
                          "by the researcher's edit",
                          "question_propose (replaces)", untyped))  # fmt: skip
    if open_ended:
        work.append(_work("say when the question is answered (done_when)",
                          "question_propose (replaces)",
                          open_ended))  # fmt: skip
    if above:
        work.append(_work("lower the claim or change the question", None, above))
    return Row(criteria, True, {"questions": len(questions), **opened}, work=[*lead_work, *work])


def _literature_row(record: StudyRecord) -> Row:
    from logos_question.literature import screening
    from logos_question.literature import work as review_work

    cards = current_cards(record)
    kept = [c for c in cards if c.included]
    runs: list[SearchRun] = list(record.items(SearchRun))  # type: ignore[arg-type]
    protocol = review.protocol(record)
    intake = intake_of(record)
    unchecked = [c.id for c in kept if not c.quote_checked]
    none_kept = not_applicable("no study is kept yet")
    if intake is None:
        focal = not_applicable("no Research Intake: the researcher chose no paper to read first")
    elif not intake.papers:
        focal = not_applicable("the Research Intake names no paper")
    else:
        seen = {_norm(c.doi or "") for c in cards} | {_norm(c.title) for c in cards}
        lost = [p for p in intake.papers if _norm(p) not in seen]
        focal = check(not lost, f"the {len(intake.papers)} papers chosen each have a card",
                      "papers chosen in the Intake have no card yet", papers=lost)  # fmt: skip
    if runs:
        unnamed = [r.id for r in runs if not r.sources and not r.errors]
        scope = check(
            not unnamed,
            f"{len(runs)} searches, each naming its sources",
            "some searches do not name the sources searched",
            searches=unnamed,
        )
    elif cards:
        scope = not_applicable("every card is a study a person read: nothing was searched")
    else:
        scope = unknown("no search is recorded yet")
    from_search = [c for c in cards if c.proposed_by.startswith("agent:")]
    strategy = check(protocol is not None and (bool(runs) or not from_search),
                     "the criteria are written and every search is logged",
                     "no criteria are written yet" if protocol is None
                     else "studies were screened from a search that is not logged")  # fmt: skip
    if kept:
        quotes = check(
            not unchecked,
            f"{len(kept)} kept studies, every quote checked",
            "some kept studies have no checked quote",
            cards=unchecked,
        )
    else:
        quotes = none_kept
    assessment = not_applicable("this review has no staged assessment")
    work = []
    coverage = (
        review_work.progress(record, limit=1)["coverage"] if protocol and protocol.staged else {}
    )
    if coverage.get("ready_for_extraction"):
        work.append(_work("extract checked findings from readable papers",
                          "question_review_work"))  # fmt: skip
    if protocol and protocol.staged:
        owed = screening.outstanding(record, protocol, {card.paper for card in kept if card.paper})
        if owed is None:
            assessment = passed("eligible reports assessed to the planned review depth")
        else:
            stage, papers = owed
            assessment = failed(
                f"{len(papers)} reports still need a {stage} assessment at the planned depth",
                papers=papers[:20],
            )
            action = (
                "question_read_fulltext, then question_note_paper"
                if stage == "full_text"
                else "question_screen_round, or question_note_paper for one read"
            )
            work.append(_work(f"read and record the {stage} decisions", action, papers[:20]))
    if protocol is None:
        work.append(_work("write the criteria before screening", "question_write_protocol"))
    if focal.state == "fail":
        work.append(_work("look up the papers the researcher chose first",
                          "question_search_literature", _scope_of(focal)))  # fmt: skip
    if not cards and not coverage.get("ready_for_extraction"):
        work.append(_work("search and screen studies, the researcher's papers first",
                          "question_search_literature"))  # fmt: skip
    if unchecked:
        work.append(_work("find a passage that matches word for word, or ask the researcher to "
                          "paste the full text", "question_note_paper", unchecked))  # fmt: skip
    if kept and not any(c.stance in ("against", "mixed") for c in kept):
        source_scope = getattr(record, "question_intake", None) or {}
        if source_scope.get("public_sources") == "selected_only":
            if not review.scoped(record):
                work.append(_work("record that the selected sources did not provide contrary "
                                  "evidence and public search is outside scope",
                                  "question_record_review_scope"))  # fmt: skip
        else:
            work.append(_work("search for studies that found the opposite, and give each kept card "
                              "its stance", "question_search_literature"))  # fmt: skip
    # every record found is accounted for (PRISMA): each has a screening decision; a recorded
    # scope says what the review could not assess, it does not leave found papers unread
    unread = review.unscreened(record)
    left = len(unread)
    scoped = review.scoped(record)
    if cards and left:
        work.append(_work(f"screen at title the {left} found papers with no decision yet, in "
                          "batches, each by a line of the criteria: a title off the criteria is "
                          "excluded with that line, one that may fit passes on to its abstract",
                          "question_screen_round", unread[:40]))  # fmt: skip
    return Row(
        {"focal": focal,
         "scope": scope, "protocol": strategy,
         "screened": not_applicable("the review records its assessed scope and limitations")
         if not cards and scoped else check(
             bool(cards) and not left,
             f"{len(cards)} studies screened, each with its line and reason; every found paper "
             "has a screening decision",
             "no study is screened yet" if not cards else
             f"{left} found papers have no screening decision", papers=unread[:40]),
         "assessment": assessment, "quotes": quotes},
        bool(cards) or protocol is not None,
        {"screened": len(cards), "kept": len(kept), "prisma": review.prisma(record),
         "unappraised": review.unappraised(record)},
        work=work,
    )  # fmt: skip


def _synthesis_row(
    record: StudyRecord, decisions: list[Decision], questions: list[Question], applies: bool
) -> Row:
    from logos_question.literature import work as review_work

    kept = [c for c in current_cards(record) if c.included]
    appraised = review.appraisals(record)
    unappraised = review.unappraised(record)
    every_gap = synthesis.gaps(record)
    ungrounded = [g.id for g in every_gap if synthesis.gap_issues(record, g)]
    scoped = review.scoped(record)
    grounded_gaps = [g for g in every_gap if g.id not in ungrounded]
    causal = [q for q in questions if q.family == "effect"]
    sketches = {q.id: framing.sketch(record, q.id) for q in causal}
    unsketched = [k for k, v in sketches.items() if v is None]
    theory = _stopped(decisions, THEORY)
    none_kept = not_applicable("no study is kept yet")
    if kept:
        found = {
            "appraised": check(not unappraised, "every kept study is appraised and confirmed",
                               "some kept studies are not appraised or confirmed",
                               cards=unappraised),
        }  # fmt: skip
    else:
        found = {"appraised": none_kept}
    protocol = review.protocol(record)
    coverage = (
        review_work.progress(record, limit=1)["coverage"] if protocol and protocol.staged else {}
    )
    state = coverage.get("state")
    found["evidence"] = (
        failed(
            "findings from independent studies still need comparison"
            if coverage.get("needs_comparison")
            else "readable or previously extracted reports still need attention"
        )
        if state == "pending"
        else passed(f"{coverage['claims']} claims linked to evidence")
        if state == "grounded"
        else failed("no finding of a kept study is linked to evidence yet")
    )
    if every_gap:
        scopeless = [g.id for g in every_gap if not g.scope.strip()]
        found |= {
            "gaps": passed(f"{len(every_gap)} gaps, each of a kind"),
            "grounded": check(not ungrounded, "every gap rests on kept cards with checked quotes",
                              "some gaps rest on no kept card", gaps=ungrounded),
            "novelty": check(not scopeless, "every gap says where and up to when it was searched",
                             "some gaps do not say where they were searched", gaps=scopeless),
        }  # fmt: skip
    else:
        no_gap = not_applicable("no gap is named yet")
        # a scope note says why no gap is claimed: it is the reason to leave this open on the
        # move card, for the researcher to accept, not a pass
        found |= {"gaps": failed("no gap is named yet; the review recorded its scope instead")
                  if scoped else failed("no gap is named yet"), "grounded": no_gap,
                  "novelty": no_gap}  # fmt: skip
    main = next((q for q in questions if q.main and q.chosen_by), None)
    # the choice card names the gap the question fills: a choice made with the gaps on the record
    # is a choice of them too
    seen = {b for d in decisions if d.stop == "choose" and d.choice == "main" for b in d.based_on}
    gap_chosen = _stopped(decisions, GAP) or bool(main and seen & {g.id for g in every_gap})
    found |= {
        "question_chosen": failed("no main question is chosen yet") if main is None
        else check(bool(main.done_when.strip()), "the main question is chosen",
                   "the main question does not say when it is answered", questions=[main.id]),
        "gap_chosen": check(gap_chosen, "the gap is chosen",
                            "no gap is chosen yet"),
        "theory": check(theory, "a theory is chosen", "no theory is chosen yet")
        if applies else not_applicable("no question needs a hypothesis"),
        "related": check(not unsketched, "every effect question has its causal graph",
                         "some effect questions have no causal graph", questions=unsketched)
        if causal else not_applicable("no effect question"),
    }  # fmt: skip
    work = []
    if coverage.get("needs_comparison"):
        work.append(_work("compare what independent studies measured, found and could support",
                          "question_compare_evidence"))  # fmt: skip
    elif state == "pending":
        work.append(_work("read the next extraction or recheck, then save findings while reading",
                          "question_review_work"))  # fmt: skip
    if unappraised:
        work.append(_work("appraise design, risk of bias and fit; a person confirms",
                          "question_note_paper (appraisal)", unappraised))  # fmt: skip
    if not grounded_gaps and not scoped:
        work.append(
            _work(
                "name what the kept studies have not answered, each gap on its cards "
                "and with the scope searched",
                "question_add_gap",
                ungrounded,
            )
        )
        work.append(
            _work(
                "record the assessed scope if the evidence cannot justify a gap",
                "question_record_review_scope",
            )
        )
    if found["novelty"].state == "fail":
        work.append(_work("say where and up to when each gap was searched", "question_add_gap",
                          _scope_of(found["novelty"])))  # fmt: skip
    if news := {g.id: said for g in every_gap if (said := synthesis.gap_news(record, g))}:
        work.append(_work("look whether what was kept since changes a gap: "
                          + "; ".join(f"{k} {v}" for k, v in news.items()),
                          "question_add_gap (replaces)", list(news)))  # fmt: skip
    if main is None:
        by_question, untaken = synthesis.papers_of_questions(record, questions)
        if untaken:
            work.append(_work("kept studies no open question takes in: read what each shows "
                              "beside the data handoff and your analyses, and open or revise a "
                              "question where one disagrees with the rows or asks what they can "
                              "answer (nothing is owed for the rest)", "question_propose",
                              untaken))  # fmt: skip
        if bare := [k for k, v in by_question.items() if not v]:
            work.append(_work("open questions no kept study bears on yet: search for them, or "
                              "say with the choice why none is needed",
                              "question_search_literature", bare))  # fmt: skip
        work.append(_work("set the data handoff, your analyses and the papers side by side for "
                          "each open question; add, revise (replaces) or take back questions "
                          "with what they teach together", "question_propose",
                          [q.id for q in questions]))  # fmt: skip
        from logos_question import challenge

        asked = challenge.latest(record, "questions")
        if asked is None or sorted(asked.on) != sorted(challenge.subjects(record)):
            work.append(_work("have the open questions challenged by the reviewer before the "
                              "choice, and revise or take back a question for a point that "
                              "holds: the choice card shows each question's points and scores, "
                              "and the hypotheses do not reopen a question challenged here",
                              "question_request_challenge", [q.id for q in questions]))  # fmt: skip
        work.append(_work("then ask the researcher to choose the main one, naming the gap it "
                          "fills", "question_request_choose",
                          [q.id for q in questions]))  # fmt: skip
    elif not main.done_when.strip():
        work.append(_work("say when the main question is answered",
                          "question_request_correct (done_when)", [main.id]))  # fmt: skip
    if applies and not theory:
        work.append(_work("propose a theory and its mechanism, then ask",
                          "ask_researcher (stop theory)"))  # fmt: skip
    if unsketched:
        work.append(_work("draft the causal graph", "question_draw_dag", unsketched))
    return Row(
        found,
        bool(every_gap) or theory or bool(appraised) or scoped is not None,
        {
            "gaps": len(grounded_gaps),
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
    considered = {q.id for q in questions}
    hypotheses = [h for h in current_hypotheses(record) if h.question in considered]
    citable = {c.id for c in current_cards(record) if c.included and c.quote_checked}
    above = {q.id for q in questions if rules.ceiling_problems(q, data)}
    unsettled = [q.id for q in questions if rules.set_problems(q, hypotheses)]
    threatened = [q for q in questions if q.family in THREATENED]
    unthreatened = [q.id for q in threatened if not (q.threats or q.rivals)]
    reviewed = _stopped(decisions, RIVALS)
    by_person = any(d.stop == RIVALS and d.known for d in decisions)
    known = {q.id for q in questions}
    orphan = [h.id for h in hypotheses if h.question not in known]
    # a question whose type needs a hypothesis holds one: none is not a pass by default
    empty = [q.id for q in questions if HYPOTHESES[q.family][0] > 0
             and not any(h.question == q.id for h in hypotheses)]  # fmt: skip
    found: dict[str, Criterion] = {
        "standing": check(not unsettled and not orphan and not empty,
                          "every question holds what its type allows",
                          "some questions hold no hypothesis: grow the strongest candidate into "
                          "one",
                          questions=unsettled + empty, hypotheses=orphan)
        if questions else unknown("no question is proposed yet"),
        "threats": check(not unthreatened, "every question at risk names its threats",
                         "some questions name no threat", questions=unthreatened)
        if threatened else not_applicable("no association, comparison or effect question"),
        "reviewed": check(reviewed, "a person reviewed the rivals and the graph" if by_person
                          else "the assistant settled the rivals; no person reviewed them",
                          "nobody reviewed the rivals yet")
        if threatened else not_applicable("no association, comparison or effect question"),
    }  # fmt: skip
    if hypotheses:
        scope = getattr(record, "question_intake", None) or {}
        measurement_planned = scope.get("mode") == "literature_only" and (
            data is None or data.version is None
        )
        data_items = evidence_ids(record)
        groundless = [
            h.id
            for h in hypotheses
            if not set(h.chain.theory_grounds if h.chain else []) & citable
            and not set(h.grounds) & (citable | data_items.keys())
        ]
        chainless = [h.id for h in hypotheses if h.chain is None]
        unmeasured = [h.id for h in hypotheses if not h.columns]
        mislabelled = [h.id for h in hypotheses if not rules.labelled(h, data)]
        over = [h.id for h in hypotheses if h.question in above]
        # a structure (groups, a shape) has no direction; every other form predicts one way
        directed = [h for h in hypotheses if h.form != "structure"]
        directionless = [
            h.id
            for h in directed
            if rules.direction_of(h) is None and not (h.rival and h.rival_prediction.strip())
        ]
        # the researcher left the size to the design stage; where they do not know, the assistant
        # sets it from its pilot, the literature or what is at stake, and says why
        asked = {d.subject for d in decisions if d.stop == SESOI and (d.known or d.size)}
        unsized = {d.subject for d in decisions if d.stop == SESOI} - asked
        sizeless = [
            h.id
            for h in directed
            if rules.direction_of(h) is not None
            and h.sesoi is None
            and not {h.id, h.question} & asked
        ]
        untested = [h.id for h in hypotheses if h.test is None]
        irrefutable = [
            h.id
            for h in hypotheses
            if h.form not in FORMS
            or not h.refuted_if.strip()
            or (
                h.sesoi is None
                and (h.form == "equivalence" or rules.direction_of(h) in ("< size", "> -size"))
            )
        ]
        found |= {
            "grounded": check(not groundless, "every hypothesis rests on a kept, checked study "
                              "or on what the data stage computed",
                              "some hypotheses rest on no kept, checked study and no data "
                              "evidence", hypotheses=groundless),
            "mechanism": check(not chainless, "every hypothesis states its mechanism",
                               "some hypotheses state no mechanism", hypotheses=chainless),
            "measured": check(not unmeasured, "every hypothesis names its columns",
                              "some hypotheses name no column", hypotheses=unmeasured)
            if not measurement_planned else not_applicable(
                "the brief proposes future measurements"
            ),
            "look": check(not mislabelled, "every hypothesis is labelled as the look ledger "
                          "records", "some hypotheses are labelled against the look ledger",
                          hypotheses=mislabelled),
            "within_ceiling": check(not over, "every hypothesis stays within its question's "
                                    "ceiling", "some hypotheses sit on a question above its "
                                    "ceiling", hypotheses=over),
            "prediction": check(not directionless, "every hypothesis but a structure predicts a "
                                "direction (prediction, or its test plan's direction)",
                                "some hypotheses predict no direction",
                                hypotheses=directionless),
            "falsifiable": check(not irrefutable, f"{len(hypotheses)} hypotheses, each refutable",
                                 "some hypotheses cannot be refuted as stated",
                                 hypotheses=irrefutable),
            "tested": check(not untested, "every hypothesis hands design its test plan",
                            "some hypotheses give no test plan", hypotheses=untested),
            "magnitude": check(not sizeless, "every directed hypothesis has the size that "
                               "matters, or the researcher left it to the design stage",
                               "some hypotheses predict a direction with no size that matters: "
                               "the researcher was not asked, or does not know and it is yours "
                               "to set", hypotheses=sizeless),
        }  # fmt: skip
    else:
        found |= dict.fromkeys(
            ("grounded", "mechanism", "measured", "look", "within_ceiling", "prediction",
             "falsifiable", "magnitude", "testable", "tested"),
            not_applicable("no hypothesis is stated"),
        )  # fmt: skip
    found["challenged"], challenge_work = _challenged(record, questions)
    work = []
    if unsettled:
        work.append(_work("propose the hypotheses the question's type allows, each from the "
                          "theory", "question_propose_hypothesis", unsettled))  # fmt: skip
    if unthreatened:
        work.append(_work("name the threats and the rivals", "question_name_threats",
                          unthreatened))  # fmt: skip
    if threatened and not reviewed:
        work.append(_work("settle the rivals and the graph",
                          "ask_researcher (stop rivals)"))  # fmt: skip
    # a question that needs a hypothesis but holds none yet: its strongest exploratory candidate
    # is grown into one, labelled for what it lacks, rather than the phase passing empty-handed
    ungrown = [q.id for q in questions if HYPOTHESES[q.family][0] > 0
               and not any(h.question == q.id for h in hypotheses)
               and hypothesis_candidates.view(record, q.id)]  # fmt: skip
    if ungrown and not unsettled:
        work.append(_work("grow the strongest exploratory candidate into a hypothesis",
                          "question_propose_hypothesis (candidate_id)", ungrown))  # fmt: skip
    alone = [q.id for q in questions if (mine := [h for h in hypotheses if h.question == q.id])
             and not any(h.rival for h in mine)
             and hypothesis_candidates.ungrown(record, q.id)]  # fmt: skip
    if alone:
        work.append(_work("weigh the ideas left out of the hypotheses: grow each one that predicts "
                          "something else on these rows into a rival, and say in one line of the "
                          "rivals why each other is not", "question_propose_hypothesis "
                          "(candidate_id, rival), question_name_threats", alone))  # fmt: skip
    if sizeless := _scope_of(found["magnitude"]):
        agreed = [d for d in decisions if d.stop == SESOI and (d.known or d.size)]
        work.append(_work("give it the size already agreed for the study, or the size of a side "
                          "comparison you set from it: it is asked once",
                          "question_propose_hypothesis (sesoi_json, replaces)",
                          sorted(sizeless)) if agreed else
                    _work("the researcher does not know the size that matters: set it yourself "
                          "from the literature or what is at stake, and say why in "
                          "its source", "question_propose_hypothesis (sesoi_json, replaces)",
                          sorted(sizeless)) if unsized else
                    _work("ask the researcher what size of effect would change their decision, "
                          "then give it to the hypothesis's new version (sesoi_json, replaces)",
                          "ask_researcher (stop sesoi)", sorted(sizeless)))  # fmt: skip
    weak = sorted({i for k in ("grounded", "mechanism", "prediction", "falsifiable", "measured")
                   for i in _scope_of(found[k])})  # fmt: skip
    if weak:
        work.append(_work("give the grounds, the mechanism, the prediction, the columns and what "
                          "would refute it", "question_propose_hypothesis", weak))  # fmt: skip
    if untested := _scope_of(found["tested"]):
        work.append(_work("give each hypothesis its test plan as design would run it",
                          "question_propose_hypothesis (test_json, replaces)",
                          sorted(untested)))  # fmt: skip
    if (data is not None and data.version is not None
            and any(q.family in FRAMED for q in questions)
            and not any(r.reads_outcome for r in record.items(Run))):  # fmt: skip
        work.insert(0, _work("pilot on the exploration rows the quantity the question compares, "
                             "its size and uncertainty, before fixing the hypotheses: their "
                             "grounds come from it",
                             "question_run_code"))  # fmt: skip
    work.extend(challenge_work)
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


def _challenged(record: StudyRecord, questions: list[Question]) -> tuple[Criterion, list[Any]]:
    """Whether the chosen question and its hypotheses faced the independent challenge, every
    point that could change the answer is answered, and the reviewer reread the answers against
    the work as it now stands and found each resolved. A point left open on the move card is
    carried as a limitation."""
    from logos_question import challenge

    if not any(q.main and q.chosen_by for q in questions):
        return unknown("no main question is chosen yet"), []
    found = challenge.latest(record)
    if found is None:
        return check(False, "", "no independent challenge yet"), [
            _work("ask for the independent challenge of the question and its hypotheses",
                  "question_request_challenge")]  # fmt: skip
    if found.state == "not_independent":
        return not_applicable(f"no independent reviewer: {found.reason}"), []
    if found.state == "failed":
        return check(False, "", f"the challenge did not complete: {found.reason}"), [
            _work("ask for the challenge again", "question_request_challenge")
        ]
    if missing := challenge.unscored(record, found):
        return check(False, "", f"the challenge scored no {len(missing)} of what it was on",
                     unscored=missing), [
            _work("ask for the challenge again so every candidate and hypothesis is scored",
                  "question_request_challenge", missing)]  # fmt: skip
    left = challenge.unanswered(record, found)
    if left:
        return check(False, "", f"{len(left)} of {len(found.points)} points of the challenge "
                     "are not answered", points=left), [
            _work("recheck each point of high severity on the data and answer it",
                  "question_answer_challenge",
                  [challenge.subject(found, i) for i in left])]  # fmt: skip
    if challenge.recheck_due(record, found):
        return check(False, "", "the reviewer has not reread the answers to the challenge"), [
            _work("answer a point again: the reviewer rereads the answers once all are answered",
                  "question_answer_challenge")]  # fmt: skip
    if still := [p.index for p in challenge.points(record, found) if p.asks]:
        return check(False, "", f"the reviewer's recheck left {len(still)} of "
                     f"{len(found.points)} points not resolved", points=still), [
            _work("change the work for each point not resolved (the reviewer's reason says what is "
                  "missing) and answer it again, the reviewer then rereads it; a point the work "
                  "cannot resolve is left open on the move card with why, for the researcher to "
                  "decide",
                  "question_answer_challenge",
                  [challenge.subject(found, i) for i in still])]  # fmt: skip
    return check(
        True,
        f"{len(found.points)} points of the independent challenge, each that could change the "
        "answer found resolved by the reviewer, or with no independent recheck to ask",
        "",
    ), []


def _critique_row(
    record: StudyRecord,
    data: DataView | None,
    questions: list[Question],
    sensitive: bool | None,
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
        critiqued = failed("no critique ran")
    elif critique == "stale":
        unread, new = unreviewed(record), beyond_review(record)
        answers = resolutions(record, found).values() if found is not None else ()
        fixed = any(a.outcome == "fixed" and a.evidence for a in answers)
        critiqued = check(
            fixed and not unread,
            "the critique ran, and what changed since repairs what it found",
            "new since the critique: " + ", ".join(new) + " (left open on the move card with "
            "why; the researcher decides whether another round reads it)"
            if new
            else "changed since the critique and not cited as the repair of an objection: "
            + ", ".join(unread)
            + " (record the repair with record_finding_recheck, citing it)",
        )
    elif critique == "failed":
        critiqued = failed(found.reason if found else "the independent review failed")
    elif critique == "not_independent":
        critiqued = passed("no independent model is set: carried to the handoff as a limitation")
    elif critique == "unavailable":
        critiqued = passed("the review failed again: carried to the handoff as a limitation")
    else:
        assert found is not None
        critiqued = passed(f"the critique ran on {found.model or 'another model'}")
    answers = {} if found is None else resolutions(record, found)
    if critique in COMPLETE and critique != "done":
        resolved = not_applicable("no independent critique ran: there is no objection to answer")
    elif found is None or found.state != "done":
        resolved = unknown("no independent critique of the current version to answer yet")
    else:
        unanswered, to_repair = review_left(record)
        resolved = check(
            not unanswered and not to_repair,
            "every objection that matters is answered, and what the study can repair is repaired",
            f"{len(unanswered)} objections are not answered and {len(to_repair)} confirmed ones "
            "are not repaired",
            objections=[f"{found.id}#{i}" for i in [*unanswered, *to_repair]],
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
    if sensitive is None:
        looked_again = unknown("whether the study touches sensitive data is not said yet")
    elif not sensitive:
        looked_again = not_applicable("the study touches no sensitive data")
    else:
        looked_again = check(ethics.reviewed(record), "the checklist was looked at again",
                             "the checklist is not looked at again")  # fmt: skip
    work = []
    if critiqued.state == "fail":
        work.append(_work("the independent review starts by itself in this phase: read it "
                          "(read_review_feedback waits while it runs) and recheck what it asks",
                          "read_review_feedback"))  # fmt: skip
    if resolved.state == "fail":
        work.append(
            _work(
                "recheck each open objection against the source or a fresh check, and repair "
                "in this phase what the study can: correct the chosen question's words or scope "
                "(question_request_correct), give a hypothesis its next version "
                "(question_propose_hypothesis with replaces), run the missing comparison "
                "(question_run_code); several objections often share one repair. Then record "
                "each: fixed, citing what you made; dismissed, with the contrary evidence; or "
                "confirmed with ``needs``, only when the repair takes new rows or something only "
                "a person holds, which goes to the handoff as a limitation",
                "record_finding_recheck",
                _scope_of(resolved),
            )
        )
    if refused:
        work.append(_work("repair what experiment design would refuse: " + "; ".join(refused),
                          "question_propose_hypothesis, question_add_gap (replaces)"))  # fmt: skip
    has_data = data is not None and data.version is not None
    if infeasible and has_data:
        work.append(_work("change the question so the data can answer it, and record what the "
                          "data stage must still give (question_record_data_need)",
                          "question_propose", infeasible))  # fmt: skip
    if chosen.state == "fail" and questions:
        work.append(_work("ask the researcher to choose the main question",
                          "question_request_choose"))  # fmt: skip
    if looked_again.state == "fail":
        work.append(_work("ask the researcher to look at the ethics again",
                          "ask_researcher (stop ethics_review)"))  # fmt: skip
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
            "ethics": looked_again,
        },
        found is not None or bool(main) or stopped is not None,
        {
            "critique": critique,
            "feasibility": checks,
            "data_issues": {q.id: issues_for(q, hypotheses, data) for q in questions},
            "objections": [] if found is None else [
                {**o.model_dump(), "number": i,
                 "answer": None if i not in answers
                 else answers[i].model_dump(include={"outcome", "why", "by"})}
                for i, o in enumerate(found.objections)
            ],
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
    # no question yet: whether hypotheses are needed is not known, so they are not ruled out
    chosen = next((q for q in questions if q.main and q.chosen_by), None)
    focus = [chosen] if chosen else questions
    checks = {q.id: feasibility(q, hypotheses, data) for q in focus}
    infeasible = [k for k, items in checks.items() if not feasible(items)]
    applies = not focus or any(
        HYPOTHESES[q.family][0] > 0 or any(h.question == q.id for h in hypotheses) for q in focus
    )
    return {
        "context": _context_row(record, data, decisions, questions, sensitive, context),
        "question": _question_row(record, data, questions),
        "literature": _literature_row(record),
        "synthesis": _synthesis_row(record, decisions, focus, applies),
        "hypothesis": _hypothesis_row(record, data, decisions, focus, applies),
        "critique": _critique_row(record, data, focus, sensitive, critique, checks, infeasible),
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
