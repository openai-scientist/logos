"""The hypothesis engine: a rapid review on the common stage harness. Read this file to know the
whole flow.

    protocol -> first search and screening -> draft hypotheses
                                              <-> focused rounds, evidence map and brief
                                           choose gaps and refine hypotheses -> select the set

Code runs the prelude (the question, the dataset snapshot and a one-call draft of the protocol);
the agent then drives the review and the hypotheses with the tools of ``evidence/`` and
``hypotheses.py``: it writes and locks the protocol, runs the review rounds (one tool, whose steps
code fixes: search, screen, extract, appraise, count; the agent chooses the queries and when to
stop), maps, proposes the gaps, writes the hypotheses and their rivals and selects the set. Each
contract item is a check on the workspace, shown as feedback; the run ends when none is red or the
budget is spent, and what is still open is published as a gap. Code makes a call itself only where
no judgment is left (the student's own claim, a set no larger than the least a selection holds).
``handoff.py`` builds the published artifacts.

The setting ``review_depth`` picks the review: a ``brief`` (the default) runs search rounds with
English strings aimed at the confounding, mechanism and size of each pair, one screener, and then
the brief of ``evidence/brief.py``. A ``systematic`` review uses independent screening and writes
no brief. In either depth, the agent chooses whether another round would advance the hypotheses.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import replace
from functools import partial
from typing import Any

from logos_contract import PLATFORM_DATASET
from logos_contract.artifacts import DATASET_BRIEF, DATASET_DATA_CARD
from logos_contract.handoff import DatasetSnapshot
from logos_engine import EngineSpec, RunContext, Step, StepError, decisions, research_ledger
from logos_engine.harness import (
    Actor,
    Budgets,
    CheckResult,
    ContractItem,
    ContractOutcome,
    HarnessSpec,
    Workspace,
    agent_fix,
    earlier_orders,
    load_views,
    to_engine_spec,
)
from pydantic import BaseModel

from logos_hypothesis import (
    __version__,
    adjustment_evidence,
    candidates,
    covariate_roles,
    earlier,
    entry,
    exploration,
    inquiry,
    ledger,
    names,
    refutation,
    snapshot_view,
)
from logos_hypothesis.add_rival import ADD_RIVAL
from logos_hypothesis.add_rival import tools as add_rival_tools
from logos_hypothesis.ask_again import ASK_AGAIN, ask_again_tools
from logos_hypothesis.checkpoints import CHECKPOINTS
from logos_hypothesis.covariate_roles import CONFIRM_ROLES
from logos_hypothesis.covariate_roles import tools as covariate_role_tools
from logos_hypothesis.evidence import background, brief
from logos_hypothesis.evidence.appraisal import APPRAISE_PROGRESS, check_appraisal
from logos_hypothesis.evidence.cards import CARD_PROGRESS, check_cards
from logos_hypothesis.evidence.evidence_map import (
    BUILD_MAP,
    check_cell_support,
    check_map,
    keep_partial_map,
    map_tools,
)
from logos_hypothesis.evidence.protocol import (
    DRAFT_PROTOCOL,
    check_protocol,
    draft_first_protocol,
    frozen_after_selection,
    protocol_draft,
    protocol_tools,
)
from logos_hypothesis.evidence.review_round import (
    REVIEW_ROUND,
    review_limit_gaps,
    review_tools,
    unextracted_gaps,
)
from logos_hypothesis.evidence.screening import (
    SCREEN_PROGRESS,
    check_screening,
    not_screened_gaps,
)
from logos_hypothesis.evidence.search import (
    SEARCH_PROGRESS,
    chase_tools,
    check_one_round,
    check_search_log,
)
from logos_hypothesis.evidence.synthesis import SYNTHESISE, synthesis_gaps, synthesis_tools
from logos_hypothesis.exploration import exploration_scan, scan_gaps
from logos_hypothesis.gap_choice import (
    RECORD_GAPS,
    SELECT_GAPS,
    anatomy_findings,
    gap_draft,
    gap_tools,
)
from logos_hypothesis.gaps import SELECTED as SELECTED_GAPS
from logos_hypothesis.gaps import check_selected_gaps
from logos_hypothesis.handoff import (
    build_evidence,
    build_hypotheses,
    build_hypothesis_set,
    build_literature_base,
)
from logos_hypothesis.hypotheses import (
    CHECK_PRIOR_ART,
    DICTIONARY_COLUMNS,
    EXPLORATION_SCANS,
    GUARDS,
    JUDGE_PRIOR_SUPPORT,
    PROPOSE,
    SELECT_SET,
    approve_handed_set,
    assume_handed_set,
    check_hypotheses,
    check_selected_set,
    handed_over,
    handed_set_lines,
    hypotheses_view,
    hypothesis_tools,
    selected_gaps_view,
    selection_at_limit,
    selection_call,
    selection_gaps,
    set_awaits_approval,
)
from logos_hypothesis.ideas import RECORD_IDEAS, idea_tools, open_sources
from logos_hypothesis.inquiry import WRITE_RIVALS, rival_findings
from logos_hypothesis.kit import INVALID_PARAMS, Kit, read_job
from logos_hypothesis.question_pin import OBJECT as PINNED_QUESTION
from logos_hypothesis.question_pin import PIN_QUESTION, question_tools
from logos_hypothesis.review import OBJECT, SKEPTIC, left_out, reviewed
from logos_hypothesis.review_lines import review_lines
from logos_hypothesis.settings import HypothesisSettings
from logos_hypothesis.stage_digest import stage_digest
from logos_hypothesis.story import build_story
from logos_hypothesis.student_claim import (
    ATTACH_EVIDENCE,
    RECORD_CLAIM,
    STATE_CLAIM,
    ask_claim,
    claim_call,
    student_tools,
)

ENGINE_KEY = names.ENGINE_KEY

#: The records of the review and of the claim an agent reads as they are stored: the question and
#: the protocol, what each search, screen and card found, the map, the gaps, the hypotheses'
#: premises and the researcher's own words. None holds a value of a column or a statistic of the
#: table: the objects that serve an exploration estimate have their own view above, and the
#: snapshot's findings stay out of its view. An object with no entry is not readable, so a new
#: object stays closed until it is named here.
READABLE = (
    "question", "protocol", "protocol_draft", "prisma", "records", "screening", "not_screened",
    "fulltext_unread", "kappa", "search_log", "search_ranks", "reference_lookup", "cards",
    "appraisals", "quote_support", "concept_match", "outcome_sides", "evidence_map", "brief",
    "rivals", "gap_candidates", "gap_anatomy", "selected_set", "entry", "student_claim",
    "study_intent", "decisions", "limits", "stated_limits", "role_readings", "exposure_listing",
    "outcome_refusals", "risks_sent_back", "research_ledger",
    "carried_answers", "covariate_roles_asked", "prior_support", "syntheses", "research_ideas",
    "hypothesis_history", "researcher_checks",
    PINNED_QUESTION,
    candidates.DISPOSITIONS,
)  # fmt: skip


def _as_stored(_ws: Workspace, value: Any) -> Any:
    return value


SNAPSHOT_SCHEMA = "dataset.snapshot/v1"
LITERATURE_BASE_FILE, LITERATURE_BASE = "literature_base.json", f"{ENGINE_KEY}.literature_base/v1"
HYPOTHESIS_SET_FILE, HYPOTHESIS_SET = "hypothesis_set.json", f"{ENGINE_KEY}.set/v1"

SYSTEM_PROMPT = """\
You turn the researcher's question and the evidence into hypotheses worth testing. You drive the
work yourself with your tools. Start with the locked protocol and one review_round. A round
holds you while the slowest source answers. When you have drafting to do meanwhile (hypotheses
from the question and the dataset, rivals, dispositions), start it with start_review_round
instead, draft, then call await_review_round: its result names the hypotheses the new cards bear
on, drafted ones included, and you judge those again before select_set (which waits while a round
runs or its result is unread). Use review_round when nothing else waits for it. Use its
synthesis and the table's evidence to propose provisional hypotheses in the review task, even
while the map, brief and gap choice are open. When the first round only screened records, draft
from the question and available dataset grounds and use the retained records to plan which
predictions or mechanisms to investigate. Cite only cards you actually hold. A later round can
revise a draft or introduce a different hypothesis. Give each round a scientific purpose and
use extract or deep with a reason for each selected record. The synthesis gives changes per cell
and per hypothesis. Read cards and records in full with read_object and keys when the decision
depends on their wording. Each turn is a model round: name every object you need in one
read_object call (names), and every card or record of one object in one call (keys), and read an
object only for what your next step needs. A task that opens with a hand-over follows agents that
already read and wrote; start from their notes and the count, not from the first object again.
If an item is unclear, contract_status gives its current checks.
When no tool of yours can repair an item, call cannot_repair with the reason; the researcher
sees it. A thin
cell can suggest a synonym, a mechanism, or an indirect relation worth searching. You may carry
the gap forward when another search or reading is unlikely to change the hypotheses. In
a task for an outcome, name the item.

The review serves understanding, not a count of papers. Write the terms of each concept from the
concept and its mechanism (what the exposure does, through what, to whom), never from a column
name or a caveat about the data: the label is for the researcher and is never searched. What it
finds feeds three things: the rivals (the mechanisms of confounding and the reverse paths), the
third variables of the brief (what to adjust for), and the effect range that sets the smallest
effect of interest. Evidence on the same mechanism, a neighbouring exposure or another population
is welcome when it is labelled indirect and you can say what it opens (the screener keeps a paper
for a cell or for a stated purpose): the appraisal marks it, the label follows the card into the
effect range, the suggested margin and the brief, and a reader weighs it as indirect. A cell that
topical papers cannot fill (a column that exists only in this table, one that records a decision
or a process) is searched by the mechanism that produces it and the bias that follows, with
lenses in the protocol, not by the column's name. chase_citations follows the references or the
citing papers of included records when you judge a thin cell may open that way; it is yours to
use or leave. Each round's cell_yield says what it added to each cell: read it to judge whether
more screening or reading could change a candidate's direction, mechanism, rival, or strength.
Use a focused screen when source records can address that question. Carry the rest forward as a
review limit. Take the evidence you use into the hypothesis and explain what its cards changed.
check_prior_art helps when the pair may already be tested by a paper: use it before you propose
a claim as new. judge_prior_support helps once cards exist for a pair: it says how far they
back the claim, so call it before you rely on them. add_rival is for an explanation of a claim
with its own mechanism and the observable it predicts; propose_hypothesis is for a claim that
deserves its own test, a reverse path or a competing mechanism included.

Read the objects "question" (topic, domains, constraints) and, when a dataset is given,
"snapshot" (each column and what the question asks of the table; no value, no statistic) with
read_object before you write the protocol. A first protocol drafted by one model call may be shown
with the task: edit it, write it and lock it. The project brief may list next research from the
last run: those are proposals, and the question is the object "question", never a proposal.

What you must keep:
- Every number comes from a tool; you write none. Code computes effect sizes, counts and the map.
  Use results on the exposure and outcome for a direct prior. A card from another cell or off
  the map can inform a mechanism, a rival or a method. State how it bears on the hypothesis
  and the limits of transfer. Its population is the people the question's map names.
- The literature is searched in English whatever language the run speaks. A rapid review draws on
  indirect evidence (the same mechanism, a neighbouring exposure or population, labelled
  indirect): the population criterion of the protocol admits the target population and
  comparable ones, the appraisal judges the match and the map shows it as a gap. Write
  kind_of_person as the field's, and the table's own place or course in stratum, a comment that
  never excludes.
- The earlier results of this file (the object "earlier_results"), when it exists, are unsealed:
  decide what this run does with the claims that bear on its question (replicate one, sharpen it
  or ask a new question) and never propose one again only because the review finds it again. A
  claim chosen after those results is labelled exploratory by the design stage; the statement
  says what is true of the people studied, never what kind of test this run is.
- The researcher's own claim (the object "student_claim", or a first hypothesis with origin
  student) is theirs: you never write, change or drop it. Read their question and the documents
  for what it asks, as the tools say.
- The gaps are your proposal with a reason, and the researcher may change it. The literature
  and the hypotheses grow together: after the first round you write draft hypotheses with
  propose_hypothesis, each later round says in serves which hypothesis or mechanism it is for,
  and what it finds revises, drops or adds a hypothesis (propose again on the same columns to
  revise one, saying what changed). Searching a mechanism outside the hypotheses you hold stays
  open. Candidates for the set are not only the chosen gaps: the object "candidate_pool" lists
  the pairs of the exploration scans, the rivals with their predictions, the cells of the map and
  the columns that may modify an effect. No count is asked for, and you never invent a
  hypothesis to make the set larger. When the researcher refused a selection with words, those
  words rule.
- Where two or more studies of a cell report an effect with an interval, decide with
  synthesise_effects whether they are alike enough to pool, and say why; code converts them to one
  scale and pools them, and the heterogeneity it reports is yours to read before you rely on the
  average. Once the hypotheses are written, record_research_ideas keeps what the run leaves for a
  later study: a gap the set did not take, a rival the table cannot tell apart, studies that
  disagree. Write none when nothing is worth doing.
- Read the researcher's brief in "entry" and the working question in "snapshot". When they gave a
  goal, propose a question for this set with pin_research_question. When they stated a question,
  keep it or propose a refinement with a reason. The researcher sees your proposal with the set.
- A hypothesis may be revised when a review finding, the earlier results or any evidence against it
  show the claim is wrong; the researcher's own claim is never replaced. A result of this file's
  own earlier runs outweighs a study on other people, and a study outweighs an abstract. The
  predicted direction is yours to judge and defend: say what speaks for it and against it.
- A causal claim on observational data is an effect under stated assumptions: state them. You do
  not choose the covariates. Argue a third variable only from its parts (can the exposure change
  it, can the outcome change it, can it change the exposure, can it change the outcome, and when
  it is fixed relative to the exposure), each from how the column is made or from a card, or say
  you assume it; cannot_tell is a valid answer. When you start this stage again, entries of
  "research_ledger" that carry an iteration are your own role readings from the earlier try, with
  your reason: nothing applies them; argue the role again to keep it, change it or drop it.
  Rivals hold the causes no column measures, and the researcher says what a third column is.
- The object "exploration_notes" holds what the researcher asked of the exploration rows, and
  "exploration_scans" the pairs that clear the false discovery rate, with their rank and direction
  and never their size. A hypothesis built from either says so and stays exploratory. Each candidate
  you consider gets one disposition with record_dispositions, and a reason when you leave it.
- A rival the researcher asks for goes in with add_rival, with the request's id and their words
  exactly. A hypothesis they ask for ("add H2", "as a separate hypothesis", even an opposing one)
  is proposed with propose_hypothesis and the request's id, never added as a rival; only when
  propose_hypothesis refuses it for the columns of an earlier claim of theirs is it their rival.
  When the researcher rejects the set and asks to change an answer code used (their claim
  or their gaps), call ask_again with that topic. For a claim outside the map, propose with basis
  question or theory. Amend and lock the protocol when a changed construct, term or eligibility
  criterion is needed for a search that could change the study.

Finish when the item or the outcome you were given is met: an outcome is met when each of its
items is green or not applicable. A red search_log or a failed source does not stop a task for
"hypotheses": call propose_hypothesis."""


def _prelude_question(ctx: RunContext, ws: Workspace) -> None:
    job = read_job(ctx)
    question: dict[str, Any] = {
        "topic": job.topic,
        "domains": list(job.domains),
        "constraints": list(job.constraints),
    }
    brief = job.dataset.brief if job.dataset is not None else None
    if brief and brief.questions:
        question["dataset_candidates"] = [
            {"id": q.id, "text": q.text, "variables": q.variables} for q in brief.questions
        ]
    ws.put("question", question, Actor.code)
    # The stopping check reads the limit from the workspace: a check sees no settings.
    ws.put(
        "limits",
        {
            "saturation_k": ctx.settings.saturation_k,
            "min_screened": ctx.settings.min_screened,
            "max_search_rounds": ctx.settings.search_rounds(),
            "source_retries": ctx.settings.source_retries,
            "review_depth": ctx.settings.review_depth,
            "max_screened_per_round": ctx.settings.max_screened_per_round,
            "outcome_tasks": ctx.settings.outcome_tasks,
        },
        Actor.code,
    )


def _prelude_protocol(ctx: RunContext, ws: Workspace) -> None:
    """The first protocol comes from one model call under the rules of the stage."""
    draft_first_protocol(ctx, ws, SYSTEM_PROMPT)


def _prelude_snapshot(ctx: RunContext, ws: Workspace) -> None:
    file = ctx.input(SNAPSHOT_SCHEMA)
    if file is None:
        return
    try:
        snapshot = DatasetSnapshot.model_validate(json.loads(file.path.read_bytes()))
    except ValueError as exc:  # JSON errors and pydantic's ValidationError
        raise StepError(INVALID_PARAMS, f"the dataset snapshot is not valid: {exc}") from exc
    ws.put("snapshot", snapshot.model_dump(mode="json"), Actor.code)
    views = load_views(ctx)
    research_ledger.seed(ws, snapshot.ledger, views.earlier_entries if views is not None else ())
    _seed_earlier_orders(ctx, ws, snapshot)


def _seed_earlier_orders(ctx: RunContext, ws: Workspace, snapshot: DatasetSnapshot) -> None:
    """Take back the orders of columns the researcher typed in an earlier run of the project, for
    the exposure the dataset question names (the hypotheses do not exist yet): their own records,
    which they change by typing another order."""
    exposure = [
        str(row["column"])
        for row in snapshot.question_map
        if row.get("kind") == "exposure" and row.get("column")
    ]
    columns = {str(row["column"]) for row in snapshot.dictionary if "column" in row}
    earlier = [r for r in earlier_orders(ctx, [exposure]) if r.subject in columns]
    if earlier:
        ws.put(
            decisions.OBJECT,
            [*ledger.upstream(ws), *(r.model_dump(mode="json") for r in earlier)],
            Actor.code,
        )


def _stopping(ws: Workspace) -> CheckResult:
    """Record the scientific gaps indicated by the search and the evidence map."""
    search = check_one_round(ws)
    cells = check_cell_support(ws)
    return CheckResult(
        search.ok and cells.ok, "; ".join(r.reason for r in (search, cells) if not r.ok)
    )


def _stopping_gaps(ws: Workspace) -> list[str]:
    """The measured gaps stay visible regardless of the agent's decision to continue."""
    result = _stopping(ws)
    return [f"Literature coverage: {result.reason}"] if not result.ok else []


def _coverage_recorded(ws: Workspace) -> CheckResult:
    """This item reports coverage. A scientific gap does not open a repair task."""
    return CheckResult(True, _stopping(ws).reason)


def _claim_by_code(ws: Workspace) -> tuple[str, BaseModel] | None:
    """The claim the student stated in the question once the map exists, else the claim of the
    case, which needs no review."""
    return claim_call(ws) or entry.case_claim_call(ws)


def _set_at_task_end(ws: Workspace) -> tuple[str, BaseModel] | None:
    """Offer the set after repairs end, including when review stopped with a stated limit."""
    if ws.get(candidates.POOL) is None:
        return None
    ledger.record_after_roles(ws)  # a column the researcher placed after the exposure
    return selection_call(ws) or selection_at_limit(ws)


def _hypotheses_check(ws: Workspace) -> CheckResult:
    """The check of the hypotheses. Once they stand, what the agent still owes (rivals, the
    researcher's word on the roles of third columns) shows as advice in the reason of the green
    item: it blocks nothing, and the hand-off states it as a limit."""
    result = check_hypotheses(ws)
    if not result.ok or result.not_applicable:
        return result
    notes = [*inquiry.feedback(ws), *covariate_roles.feedback(ws)]
    return CheckResult(True, "advice, not a block: " + "; ".join(notes)) if notes else result


#: The items of the literature review: one repair task owns them, so a red item whose repair needs
#: another item's object (a new search term for a thin cell) is reachable. The gaps stay alone:
#: they are the researcher's or code's choice.
REVIEW = "evidence_review"
#: The hypotheses and the set: one task proposes, hears the review of the set, revises its own
#: claims and selects, so a finding of the review reaches the author of the claim.
CLAIMS = "hypothesis_set"


def _claims_task(ws: Workspace) -> str:
    """The scientific objective of the hypotheses and the set, when the setting asks for it; no
    text otherwise, and the task is then the list of items."""
    if not (ws.get("limits") or {}).get("outcome_tasks"):
        return ""
    snapshot = ws.get("snapshot") or {}
    timing = (snapshot.get("timeline") or {}).get("measurement_timing") or []
    open_timing = [
        item["question"]
        for item in timing
        if item.get("question")
        and any(
            claim.get("status") != "confirmed" for claim in (item.get("columns") or {}).values()
        )
    ]
    return (
        "Develop the researcher's question into hypotheses worth testing: what this part owes is "
        "propose_hypothesis calls and a select_set. Read the object "
        '"candidate_pool" first: each of its candidates carries its ids and, for a cell of the '
        "map, its cards in a line each (who was studied, which way each effect went, the start of "
        "each quote); a gap you were given that holds no card is listed too, with the bases a "
        'proposal on it can use. The object "cards" holds the full quotes: read one card by its '
        "card_id with read_object (name cards, key the card_id) when a proposal turns on its "
        "words, and never page the object. Start from what the "
        'run holds: the object "snapshot" (the dataset hand-off with its findings and limits, '
        "and research leads when it has them), the evidence cards and the map, the brief, "
        '"earlier_results" and "exploration_scans" when they exist, and the researcher\'s own '
        "words. The researcher's own claim is one candidate and stays as it is: its columns, "
        "direction and words are theirs, but the line code wrote for it is a template, so write "
        "it as a scientific statement with write_student_statement. Attach to it, with "
        "attach_evidence, the cards that bear on it, each in its role (support, contrast or "
        "mechanism): "
        "a card that points the other way is contrast, and the direction stays theirs. You may "
        "propose "
        "other candidates, each on the columns that carry it, which need not be the researcher's "
        "pair: an effect modifier, a difference between schools, courses or groups, a selection "
        "mechanism with its own columns, a competing explanation of the same pair. A reverse path "
        "(the outcome shapes the exposure, for example worse machines get more maintenance) or a "
        "mechanism that would mask the relation is a hypothesis of its own when the table can "
        "test it: propose it with its prediction, not only as a rival in prose. Where an "
        "alternative explanation of a claim has its own mechanism, add it as a rival with the "
        "observable it predicts that the claim does not. An association scan is unordered. For "
        "a recorded label with undocumented timing, examine how it was assigned and whether "
        "the exposure or outcome could have triggered it. Carry selection and reverse order as "
        "rivals if the table cannot distinguish them. A contrast by that label can describe the "
        "groups without saying which measurement came first. Ground each candidate in cards or "
        "in a computed result of the run, and say why it matters: what the "
        "researcher would learn from it that the claim alone does not give. Read the object "
        '"candidate_pool": the pairs of the exploration scans (propose one with its scan_rank), '
        "the rivals with their predictions and the check on the exploration rows (a rival whose "
        "prediction differs from the claim's may be a hypothesis of its own, on the same columns "
        "with a difference), the cells of the map with their direct and indirect studies, and "
        "the columns that may modify an effect. Give every candidate you consider one "
        "disposition with record_dispositions: proposed under a hypothesis, merged with a "
        "repeat, left with a reason, or the data it would need. No count is asked for; a "
        "candidate you leave with a reason is a valid answer when it is not worth testing. A "
        "hypothesis of each origin, literature and data, is what the rows literature_hypotheses "
        "and data_hypotheses look for: when none stands, the row says what was looked at, and the "
        "hand-off states it. The researcher chooses the set and the primary hypothesis: select "
        "what you recommend with your reasons. When the evidence for a hypothesis is thin or a "
        "rival needs a study, run review_round with serves naming it before you select, and "
        "revise the hypothesis from what it finds. Call select_set as soon as the hypotheses "
        "stand and "
        "their prior support is judged: the rivals and the roles of third columns come after it "
        "and may change the set with another select_set, so a stage that runs out of time still "
        "holds your choice. When a tool refuses a candidate for a reason that "
        "protects the integrity of the study, take the reason as given; when it refuses for "
        "another reason, say so in your finish note."
    ) + (
        "\nTiming questions carried by the dataset:\n- " + "\n- ".join(open_timing)
        if open_timing
        else ""
    )


def _review_task(ws: Workspace) -> str:
    """Give a resumed review its scientific goal once there is search evidence to work from."""
    if not (ws.get("limits") or {}).get("outcome_tasks") or not ws.get("search_log"):
        return ""
    return (
        "Develop draft hypotheses and their grounds together. Write and lock the protocol and "
        "run a first review_round. Then use propose_hypothesis with the available grounds: the "
        "question, dataset evidence and any cards. The protocol, map and gap choice can develop "
        "around those drafts. Use each round's synthesis to decide what would change a draft. Each "
        "later round names in serves the hypothesis it could support, refute or adjust, or the "
        "mechanism it explores outside them, and its synthesis says what changed for each "
        "hypothesis. Search further only while a round can still change what you would "
        "propose: a new lens on a thin cell, the mechanism or a rival explanation of the pair, "
        "or a cell no topical paper describes, searched by the mechanism that produces it (for "
        "a recorded flag, how it is set and the bias that follows) and not by the column's "
        "name. Keep a paper for a stated reason and read it deeply only for a stated purpose. "
        "You finish this task when you judge the grounds enough for hypotheses worth testing; "
        "the set is selected in the next task, which may still send a round for a hypothesis. "
        "What the review did not reach (records not screened "
        "or not read, a cell that stays thin, a source that did not answer) is stated as a "
        "limit of the review, so a row that is still open when you finish is a stated limit, "
        "not an unfinished job."
    )


OUTCOMES = (
    ContractOutcome(
        REVIEW,
        "draft hypotheses from the first review_round, then refine them through focused reading "
        "and searches, with the map, brief and remaining gaps available for choosing what to test",
        task=_review_task,
        # a hypothesis may be drafted while the review runs; only the set waits for the evidence
        withheld=("select_set",),
    ),
    ContractOutcome(
        CLAIMS,
        "hypotheses that stand against the evidence and the review, and the set the researcher "
        "approves",
        task=_claims_task,
        # the work of the review and of the choice of gaps is done before it starts
        # a hypothesis can send the review back for more: the rounds stay open until the set is
        # selected, and the gaps were chosen before this task
        withheld=("record_gap_choice",),
    ),
)
CONTRACT = [
    ContractItem(
        "protocol",
        "protocol",
        check_protocol,
        draft=protocol_draft,
        label="the plan for the literature review",
        outcome=REVIEW,
    ),
    ContractItem(
        "search_log",
        "search_log",
        partial(check_search_log, require_retry=False),
        label="the record of the searches",
        outcome=REVIEW,
    ),
    ContractItem(
        "stopping",
        "search_log",
        _coverage_recorded,
        label="the account of search coverage and gaps",
        outcome=REVIEW,
    ),
    ContractItem(
        "screening",
        "screening",
        check_screening,
        label="the screening of papers, including how well two screeners agree",
        outcome=REVIEW,
    ),
    ContractItem(
        "cards",
        "cards",
        check_cards,
        label="the evidence cards",
        outcome=REVIEW,
    ),
    ContractItem(
        "appraisal",
        "appraisals",
        check_appraisal,
        label="the quality rating of the cards",
        outcome=REVIEW,
    ),
    ContractItem(
        "evidence_map",
        "evidence_map",
        check_map,
        label="the map of the evidence",
        outcome=REVIEW,
    ),
    ContractItem(
        "brief",
        brief.OBJECT,
        brief.check_brief,
        label="the brief: what the field says of each pair (third columns, direction, size)",
        outcome=REVIEW,
    ),
    ContractItem(
        "selected_gaps",
        "selected_gaps",
        check_selected_gaps,
        draft=gap_draft,
        label="the choice of gaps to work on",
    ),
    ContractItem(
        "hypotheses",
        "hypotheses",
        _hypotheses_check,
        by_code=_claim_by_code,
        label="the hypotheses",
        draft=earlier.evidence_draft,
        outcome=CLAIMS,
    ),
    ContractItem(
        "literature_hypotheses",
        "hypotheses",
        candidates.check_kind(candidates.LITERATURE),
        label="a hypothesis that comes from the literature",
        outcome=CLAIMS,
    ),
    ContractItem(
        "data_hypotheses",
        "hypotheses",
        candidates.check_kind(candidates.DATA),
        label="a hypothesis that comes from the exploration of the table",
        outcome=CLAIMS,
    ),
    ContractItem(
        "selected_set",
        "selected_set",
        check_selected_set,
        at_task_end=_set_at_task_end,
        at_time_limit=selection_at_limit,
        label="the choice of hypotheses",
        outcome=CLAIMS,
    ),
]
ACTIONS = {
    a.name: a
    for a in (
        DRAFT_PROTOCOL,
        REVIEW_ROUND,
        BUILD_MAP,
        brief.WRITE_BRIEF,
        SYNTHESISE,
        RECORD_IDEAS,
        PIN_QUESTION,
        PROPOSE,
        CHECK_PRIOR_ART,
        DICTIONARY_COLUMNS,
        JUDGE_PRIOR_SUPPORT,
        STATE_CLAIM,
        RECORD_CLAIM,
        ATTACH_EVIDENCE,
        SELECT_GAPS,
        RECORD_GAPS,
        ASK_AGAIN,
        CONFIRM_ROLES,
        ADD_RIVAL,
        refutation.TEST_IMPLICATION,
        WRITE_RIVALS,
        candidates.RECORD_DISPOSITIONS,
        background.AWAIT_ACTION,
    )
}


def _stage_gaps(ws: Workspace) -> list[str]:
    return [
        *_stopping_gaps(ws),
        *review_limit_gaps(ws),
        *unextracted_gaps(ws),
        *not_screened_gaps(ws),
        *brief.brief_gaps(ws),
        *synthesis_gaps(ws),
        *open_sources(ws),
        *entry.gaps(ws),
        *selection_gaps(ws),
        *anatomy_findings(ws),
        *scan_gaps(ws),
        *adjustment_evidence.gaps(ws),
        *rival_findings(ws),
        *covariate_roles.unconfirmed_gaps(ws),
        *background.gaps(ws),
        *candidates.readiness_gaps(ws, (handed_over(ws) or {}).get("ids")),
    ]


#: Leave time for wide reviews and for the claims that use their evidence.
BUDGETS = Budgets(call_s=120)


def build_harness(kit: Kit | None = None) -> HarnessSpec:
    """The harness of the stage; ``kit`` carries the test seams into the tools."""
    kit = kit or Kit()

    def literature(ctx: RunContext):
        return kit.literature_of(ctx)

    return HarnessSpec(
        engine_key=ENGINE_KEY,
        ask_context=lambda ws: {
            "hypotheses": hypotheses_view(ws, ws.get(OBJECT) or []),
        },
        version=__version__,
        contract=CONTRACT,
        outcomes=OUTCOMES,
        prelude=[
            _prelude_question,
            _prelude_snapshot,
            entry.prelude_entry,
            exploration_scan,
            adjustment_evidence.prelude,
            earlier.prelude_earlier,
            ask_claim,
            _prelude_protocol,
        ],
        tools=background.guarded(
            [
                *protocol_tools(),
                *review_tools(literature, _stopping),
                *background.tools(literature, _stopping),
                *chase_tools(literature, REVIEW_ROUND),
                *map_tools(),
                *brief.brief_tools(),
                *synthesis_tools(),
                *idea_tools(),
                *question_tools(),
                *student_tools(),
                *entry.tools(),
                *gap_tools(),
                *ask_again_tools(),
                *covariate_role_tools(),
                *add_rival_tools(),
                *inquiry.tools(),
                *hypothesis_tools(literature),
                *refutation.tools(),
                *candidates.tools(),
            ]
        ),
        actions=ACTIONS,
        checkpoints=CHECKPOINTS,
        stage_review=True,
        stage_review_summary=review_lines,
        stage_review_gate_lines=handed_set_lines,
        on_stage_approved=approve_handed_set,
        stage_review_owes=set_awaits_approval,
        # only owed gates are asked: the counts and the agent-decided lines join the set question
        review_in_ask=True,
        # the counts of the search and the evidence map the researcher accepts open first
        review_reads=(names.STORY_FILE,),
        budgets=BUDGETS,
        gaps=_stage_gaps,
        before_item=_before_item,
        before_handoff=_before_handoff,
        stage_digest=stage_digest,
        unfinished=background.unfinished,
        background=background.settle,
        guards=[
            *GUARDS,
            frozen_after_selection,
            candidates.selection_only(
                CLAIMS, *(item.key for item in CONTRACT if item.outcome == CLAIMS)
            ),
        ],
        activity_types=[CARD_PROGRESS, SEARCH_PROGRESS, SCREEN_PROGRESS, APPRAISE_PROGRESS],
        reviewers=[SKEPTIC],
        statements=ledger.statement_frame,
        system_prompt=SYSTEM_PROMPT,
        handoff=(names.HYPOTHESES_FILE, names.HYPOTHESES),
        build_handoff=build_hypotheses,
        # The dataset inputs of a run without a snapshot are read by ``read_job``.
        input_schemas=[SNAPSHOT_SCHEMA, DATASET_BRIEF, DATASET_DATA_CARD, PLATFORM_DATASET],
        # A run that starts here has no dataset stage and no card; one that follows the dataset
        # stage needs the card that stage made.
        reads_from_previous=[DATASET_DATA_CARD],
        settings_model=HypothesisSettings,
        review_object=OBJECT,
        views_only=True,
        agent_views={
            **dict.fromkeys(READABLE, _as_stored),
            "snapshot": snapshot_view.agent_view,
            # each served exploration estimate of a pair is logged (``ledger.exploration_seen``)
            EXPLORATION_SCANS: exploration.served(
                EXPLORATION_SCANS, exploration.agent_view, exploration.scan_pairs
            ),
            adjustment_evidence.OBJECT: exploration.served(
                adjustment_evidence.OBJECT,
                adjustment_evidence.agent_view,
                adjustment_evidence.pairs_shown,
            ),
            refutation.OBJECT: refutation.agent_view,
            candidates.POOL: exploration.served(
                candidates.POOL, candidates.pool_view, candidates.pool_pairs
            ),
            OBJECT: hypotheses_view,
            SELECTED_GAPS: selected_gaps_view,
            earlier.EARLIER: earlier.agent_view,
            entry.NOTES: entry.notes_view,
        },
        # the candidates are reviewed before the researcher picks the set from them
        reviewed_actions={SELECT_SET: OBJECT},
        # a confirmed blocking finding goes back to the agent once before the researcher is asked
        repair_before_ask=True,
        # each confirmed finding is a challenge on the record it names; the agent answers it
        # before the selection question
        review_records=ledger.held,
        # a finding on a candidate the researcher did not pick is published closed
        left_out=left_out,
        fix=agent_fix(SYSTEM_PROMPT, reviewed, turns=None, close_requests=True),
        # a note of several parts is one request each; a request is closed before the stage
        # finishes, or by code as not done when the revision runs out of budget
        split_note=True,
        handoff_items={HYPOTHESIS_SET_FILE: "hypotheses"},  # experiment design needs the set
        outputs=[
            (names.EVIDENCE_FILE, names.EVIDENCE, build_evidence),
            (names.STORY_FILE, names.STORY, build_story),
            (LITERATURE_BASE_FILE, LITERATURE_BASE, build_literature_base),
            (HYPOTHESIS_SET_FILE, HYPOTHESIS_SET, build_hypothesis_set),
        ],
    )


def _closes_search(step: Step, kit: Kit, last: bool) -> Step:
    """``step``, closing the search of the run when the step ends the run or stops it. The search
    stays open between two steps of a run, so its breakers keep their counts."""

    async def run(ctx: RunContext) -> Any:
        try:
            result = await step.run(ctx)
        except BaseException:
            await kit.close_literature(ctx.run_id)
            raise
        if last:
            await kit.close_literature(ctx.run_id)
        return result

    return replace(step, run=run)


def _before_item(ctx: RunContext, ws: Workspace, keys: Sequence[str]) -> None:
    if "selected_gaps" in keys or any(
        item.outcome == CLAIMS and item.key in keys for item in CONTRACT
    ):
        keep_partial_map(ws)
    candidates.open_pool(ctx, ws, list(keys))
    inquiry.before_item(ctx, ws, keys)


def _before_handoff(ctx: RunContext, ws: Workspace) -> None:
    inquiry.before_handoff(ctx, ws)
    assume_handed_set(ctx, ws)


def build_spec(kit: Kit | None = None) -> EngineSpec:
    """The engine spec; ``kit`` carries the test seams into the tools."""
    kit = kit or Kit()
    spec = to_engine_spec(build_harness(kit))
    return replace(
        spec,
        steps=[_closes_search(step, kit, step is spec.steps[-1]) for step in spec.steps],
        reuses_prior_run=True,
        optional_integrations=["semantic_scholar", "openalex", "typesafe"],
    )
