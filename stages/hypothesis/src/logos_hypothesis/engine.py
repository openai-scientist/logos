"""The hypothesis engine: a rapid review on the common stage harness. Read this file to know the
whole flow.

    protocol -> search -> screen -> extract cards -> appraise -> evidence map -> choose gaps
                                                                                   |
                                                                              hypotheses
                                                                                   |
                                                                            select the set

Code runs the prelude (the question and the dataset snapshot); an agent then repairs one contract
item at a time with the tools of ``evidence/`` and ``hypotheses.py``. Each item is a check on the
workspace; the run ends when none is red or the budget is spent, and what is still open is
published as a gap. ``handoff.py`` builds the published artifacts.
"""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any

from logos_contract import PLATFORM_DATASET
from logos_contract.artifacts import DATASET_BRIEF, DATASET_DATA_CARD
from logos_contract.handoff import DatasetSnapshot
from logos_engine import EngineSpec, RunContext, Step, StepError
from logos_engine.harness import (
    Actor,
    Budgets,
    CheckResult,
    ContractItem,
    ContractOutcome,
    HarnessSpec,
    Workspace,
    agent_fix,
    to_engine_spec,
)
from pydantic import BaseModel

from logos_hypothesis import __version__, earlier, exploration, inquiry, names, snapshot_view
from logos_hypothesis.ask_again import ASK_AGAIN, ask_again_tools
from logos_hypothesis.checkpoints import CHECKPOINTS
from logos_hypothesis.evidence.appraisal import (
    APPRAISE,
    APPRAISE_PROGRESS,
    appraisal_tools,
    appraise_call,
    check_appraisal,
)
from logos_hypothesis.evidence.cards import (
    CARD_PROGRESS,
    EXTRACT,
    ExtractArgs,
    card_tools,
    check_cards,
    extract_call,
)
from logos_hypothesis.evidence.evidence_map import (
    BUILD_MAP,
    build_map_call,
    check_map,
    map_tools,
)
from logos_hypothesis.evidence.protocol import (
    DRAFT_PROTOCOL,
    check_protocol,
    draft_first_protocol,
    frozen_after_selection,
    protocol_call,
    protocol_tools,
)
from logos_hypothesis.evidence.screening import (
    SCREEN,
    SCREEN_PROGRESS,
    check_screening,
    not_screened_gaps,
    screen_call,
    screening_tools,
)
from logos_hypothesis.evidence.search import (
    SEARCH,
    SEARCH_PROGRESS,
    check_search_log,
    check_stopping,
    first_search_call,
    refuse_early_give_up,
    search_limit,
    search_tools,
)
from logos_hypothesis.exploration import exploration_scan, scan_gaps
from logos_hypothesis.gap_choice import (
    RECORD_GAPS,
    SELECT_GAPS,
    anatomy_findings,
    gap_tools,
    gaps_call,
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
    PROPOSE,
    SELECT_SET,
    check_hypotheses,
    check_selected_set,
    hypotheses_view,
    hypothesis_tools,
    pool_gaps,
    selected_gaps_view,
    selection_at_limit,
    selection_call,
    selection_gaps,
)
from logos_hypothesis.inquiry import rival_findings
from logos_hypothesis.kit import INVALID_PARAMS, Kit, read_job
from logos_hypothesis.review import OBJECT, SKEPTIC, reviewed
from logos_hypothesis.settings import HypothesisSettings
from logos_hypothesis.story import build_story
from logos_hypothesis.student_claim import (
    RECORD_CLAIM,
    STATE_CLAIM,
    ask_claim,
    claim_call,
    student_tools,
)

ENGINE_KEY = names.ENGINE_KEY
SNAPSHOT_SCHEMA = "dataset.snapshot/v1"
#: The most turns of a repair task: a contract item or a blocking review finding.
REPAIR_TURNS = 12
LITERATURE_BASE_FILE, LITERATURE_BASE = "literature_base.json", f"{ENGINE_KEY}.literature_base/v1"
HYPOTHESIS_SET_FILE, HYPOTHESIS_SET = "hypothesis_set.json", f"{ENGINE_KEY}.set/v1"

SYSTEM_PROMPT = """\
You run a rapid review that ends in hypotheses a later stage can test. You repair one contract
item at a time with your tools; code checks every item and tells you what is missing. The flow:
protocol, search, screening, evidence cards, appraisal, evidence map, hypotheses, selection.

Read the objects "question" (topic, domains, constraints) and, when a dataset is given,
"snapshot" (each column and what the question asks of the table) with read_object before you
write the protocol. The snapshot you read holds no value and no statistic of a column; code reads
the screening of the table itself. When a dataset is given, call dictionary_columns first: it
lists every column of the dictionary (name, type, role, meaning, its tier on the timeline and how
far that tier is settled) in one answer.
The project brief may list next research from the last run's close: those are proposals from
the last run, and the researcher picks. Never treat a proposal as the researcher's question; the
question is the object "question", and code refuses a hypothesis with basis gap off the chosen
gaps.
When the object "earlier_results" exists, the researcher's earlier runs on this file already
tested claims and their results are unsealed: read it before you propose. Decide what this run
does with each and say why: replicate a claim (its result is unsettled, weak, or named replicate
as its next step), sharpen it (a subgroup, a mechanism, a rival the earlier run left open), or ask
a new question. Do not propose an earlier claim again only because the review finds it again. A
claim chosen now is chosen after those results were seen on the same rows, so the design stage
labels it exploratory; never present it as a fresh confirmatory test. Code labels and states that;
the statement of a hypothesis says what would be true of the people studied, never what kind of
test this run is. When the researcher rejects
the set and says to change an earlier answer code used (their claim or their gaps), call
ask_again with that topic.

- Protocol: write it, then lock it. Each of the four PECO elements (population, exposure,
  comparator, outcome) needs a phrase; an empty or blank one is refused. Search and screening
  use only a locked protocol. A concept
  lists dataset columns only when a snapshot is given, and only columns of its dictionary. A
  column belongs to at most one concept.
  Rapid reviews draw on indirect evidence: the population criterion admits the target population
  and comparable ones (for example other occupations or a general workforce when the target is
  one profession); how well each study's population matches is judged in the appraisal and shown
  as a gap of the evidence map, so do not exclude for population what can inform the question.
  An edit after screening is an amendment and needs amendment_reason, the reason the protocol
  changes; code refuses it without one. An amendment keeps every concept of the earlier version
  with its key and its columns; code refuses one that drops a concept, renames its key or removes
  a column: add terms or a new concept instead. Every version stays in the record. Lock it, then
  screen: new terms or sources keep the screening done so far, and a change of the
  eligibility criteria screens every record again. Amend when screening keeps nothing, and add
  terms to a concept when the stopping rule asks for another round. Once the researcher approved
  a selection of hypotheses, code refuses write_protocol and lock_protocol: the set rests on the
  screening, the cards and the map of that protocol. You do not write search
  strings: code composes them from the concepts. Each concept has a label and at most two other
  terms (words the literature uses for it); for every exposure x outcome cell, code searches each
  exposure term with each outcome term, and with a dataset only the cells whose concepts both list
  columns. write_protocol returns the strings it composed.
- Search: run_search takes only search strings of the protocol. Code composed them. Code asks only
  the sources the protocol names, and asks a source again only when its answer failed for a reason
  other than a rate limit. The PRISMA counts come from code.
  After each round, screen the new records. Run another round while the last round added as many
  eligible papers as saturation_k (an object "limits") or more; stop when it added fewer, at
  least two rounds were answered and at least min_screened records are screened. A round in which
  no source answered does not count. After max_search_rounds rounds no round runs, and a round
  after the first also does not run once the stage has spent search_budget_share of its tokens
  (an object "limits"). Past either limit code records a rule still unmet as a gap of the review
  and gives no task to repair it: go on with the records you have and do not amend the protocol
  for it. Before both limits, cannot_repair on this rule is refused. A
  source that failed has no finding: run its
  queries again, or call cannot_repair to keep the failure as a gap of the review. A source that
  answers HTTP 429 is an external gap that code records once; do not repair it. A round whose
  queries all ran before is refused. A query that ran before is not sent again. Every exposure
  x outcome cell has a search string from its labels, composed by code. A cell with no study is a
  true_gap only when at least two sources returned hits for it, no page of them was full (hits at
  the limit), every record they returned was screened and no card without an effect exists;
  otherwise it is search_limited, which says the search did not read enough to show a gap.
  Coverage: after each round code counts, for the whole search and for each cell, the hits of
  every source, the eligible records of every source and the eligible records each pair of
  sources both returned, in the object "prisma" (coverage). Only a screened, included record is
  eligible; found records not screened are counted apart. Over the two sources with most eligible
  records code estimates the eligible records neither found (Chapman's capture-recapture
  estimate); the estimate is not defined when the two share no eligible record, and it is a lower
  bound, because the sources do not search independently. The estimate does not change the
  stopping rule. To reach records it says are missed, add a new term on a concept of a cell, from
  which code composes new search strings. That is an amendment: it needs amendment_reason, and
  every version stays in the record.
- Screening: a review of at most screening_dual_limit records has every record screened by two
  screeners; a larger one every fifth record, and every other record of the call when kappa is
  below screening_kappa_target. The agreement is published, not repaired. A record with no abstract
  is looked up by DOI; one still without an abstract is read on its title alone and never
  included, and does not count toward min_screened.
  Code picks the records a round screens: at most max_screened_per_round (an object "limits"),
  in turn from the queries in their source rank order. Screening stops once the stage has spent
  search_budget_share of its tokens, the first round too; what is screened stays. A record left
  out is counted in PRISMA as not screened with its reason, and is a gap of the review; the
  stopping rule reads only the screened records. Do not ask to screen a record left out: go on to
  the cards with the screened records.
  Code excludes a record that a source reports as retracted, with the reason retracted, and drops
  its card.
- Cards and appraisal: extract a card for every included record and appraise every card. Each
  quote is copied from the abstract and each number is in its quote. Code already makes the first
  search round, the screening, the extraction, the appraisal and the map with no ids before a
  task starts, so a task for them means that call failed or left a problem: read its reason. In
  a task for the review, once such a call is ready (the protocol is locked, a round has run, the
  cards are written), finish: code makes it next, not you.
- Evidence map: call build_map after the cards and appraisals are final, and give outcome_sides
  in that first call: for each outcome concept, whether up, down or neither is good for those
  studied, read from what its column means. A side that differs from the one a cell's cards call
  good marks the cell as direction unclear; it never flips the cards. A cell whose appraised
  cards are all high risk is never read as a replication, and code sets a certainty ceiling for
  each cell that the selection question shows. An effect whose quote the support check judged
  "no" places no study in a cell; the card keeps it. Nor does an effect that the concept check
  judged "different": the study measured another construct than the concept. Counts, gaps and
  testability come from code, never from your text.
- Gaps: after the map, code ranks the gaps, one for each exposure and outcome column pair (what
  the table can answer first, and a pair it cannot
  answer is left out; then a real gap before a search that was too narrow, then conflicting
  literature, then a new gap before a repeat) and
  asks the researcher to pick one to three, or every gap on a column pair the question names; an
  away researcher or an auto run gets those gaps (the top gap when the question names none),
  unconfirmed. A claim the student stated always has its gap. For each chosen gap code writes
  what is known, why the gap exists, what the table can give and what each result would mean; a
  model writes what evidence would fill it and which assumption lies under it, and code checks
  that neither is empty and neither holds a number. A tag of measurement, heterogeneity or theory
  must cite a card of the gap.
  A failed check is retried once, then kept as a known gap. The objects
  "gap_candidates", "selected_gaps" and "gap_anatomy" hold them; code makes this call, you do not.
  A hypothesis with basis gap sits on a cell of the chosen gaps; code refuses it on any other
  cell. A hypothesis with basis question or theory may sit outside the chosen gaps, and
  hypotheses_min counts only the chosen cells: every number below is capped by the column pairs
  of those cells that code would not refuse (at least one hypothesis), so one chosen cell
  that holds the claim of the student needs no second hypothesis.
- Hypotheses: propose hypotheses on about hypotheses_min distinct exposure-outcome pairs (an
  object "limits"). It is a suggestion, never a floor: with fewer pairs the stage records a gap
  and goes on, so never invent a pair to reach it. Two hypotheses are enough to finish (one when
  the chosen cells offer one pair), once each chosen gap holds one: propose one on each chosen
  gap, since the item stays red and names the chosen gaps that hold none; when no hypothesis can
  stand on one, call cannot_repair with the reason, which the researcher sees. Read
  selected_gaps first: for each chosen cell it holds the columns of both concepts and the
  effects its cards report, so you need not page through cards. A pair is an exposure column
  and an outcome column. Every column pair of a chosen cell counts toward it, and a column pair
  holds one claim: proposing again on the pair of your own hypothesis revises it under the same
  id, whichever way it predicts. Revise when a review finding or the earlier results show the
  claim is wrong, rather than defend it to the researcher; the researcher's own claim is never
  replaced.
  Call cannot_repair when the question names one exposure and one outcome and no other pair
  fits. Use propose_hypothesis; each one:
  - has a basis, and code checks it. gap: it sits on a chosen gap cell and cites at least one
    card of that cell; a chosen cell that holds no card takes basis theory or question. question:
    an exposure column the question_map names as an exposure, an outcome column it names as an
    outcome, or a column the researcher typed about the selection. theory: a mechanism sentence.
    A question or theory hypothesis may name a pair that is not a cell of the map;
  - gets a map label from code (supported_prior, contested, no_prior, unmapped) that the
    researcher sees; the label never drops a hypothesis;
  - on a cell of the evidence map, cites only cards in that cell; off the map, only stored cards;
  - makes a claim (exposure, outcome, prediction) that no other hypothesis makes;
  - names at least one confounder. Each one cites cards of its cell (off the map, stored cards)
    or names in column a column of the dictionary outside the claim whose role is covariate or
    other; code refuses any other and writes
    which of the two it came from. A claim_type
    "causal" is an effect under stated assumptions, because the data are observational: it needs
    its confounders, and code refuses it without them;
  - has a draft estimand with population, exposure contrast, outcome and summary measure, none
    empty. The population is part of the question: when the question map has a population row,
    write the people it names (its requirement and levels) in the question's words, not a wider
    group. When the claim will speak for other rows (the row is not confirmed, or names no level,
    so the design runs every row), say so in the population and why; never widen it silently.
    The design stage states what the result speaks for from the rows its program keeps;
  - gets its falsification from code, from the prediction and the columns, and you write none of
    it: the threshold is the smallest published effect of the cards that support the claim, at
    most the conventional small effect, or the margin the design stage sets when none gives one;
  - gets a literature_summary from code, and you write none of it: the direction of every card it
    cites on the good side of the outcome (positive, negative, null, unclear), the share in your
    prediction and its interval; with
    no cited card it has none and its origin is model, not literature.
    Only an effect in a comparable measure (correlation, standardized mean difference, odds ratio,
    risk ratio, hazard ratio) gives a size, never a p-value or a test statistic;
  - with a dataset, lists exposure and outcome columns of the dictionary, and its cell is
    testable with the dataset (a gap hypothesis; a question or theory one is tested on its own
    columns);
  - with a dataset, the outcome column is not a key, no exposure or outcome column is a date,
    and the exposure is not a near copy of the outcome (a near_copy finding of the snapshot); code
    refuses it;
  - with a dataset, names no covariates: code chooses them in the design stage, from the columns
    measured before the exposure that are related to it, and ignores any you name; code refuses
    a column known to come after the outcome (a confirmed order on the timeline).
  - with a dataset, an exposure column is not a key, not the outcome itself, not a covariate and
    not a column that a confirmed tier of the timeline puts after the outcome; code refuses it.
    Only a confirmed tier orders columns: code refuses nothing on a proposed or unknown tier, and
    the dataset stage often confirms none. An exposure on a late tier that nobody confirmed is
    written on the hypothesis as a risk for the researcher and is not sent back. A column flagged
    as possible leakage as the exposure, a change score as the outcome of an exposure that
    measures the same thing (a change regressed on its own start, regression to the mean), a pair
    the dataset stage says can only be described, and a causal claim on a pair whose time order
    is settled and that the dataset stage holds at an association, are sent back once; proposed
    again they are kept and the researcher sees the risk. The last two go above the ceiling of
    the pair: proposed again, such a claim is kept and a selection may hold it; the next stages
    hold its claim at the ceiling, a description or an association. A claim's exposure and
    outcome columns are columns of its two concepts whenever a concept lists columns. What is
    sent back names the sides that hold a pair and no count of the table; you do not read the
    risks written on a stored hypothesis. What the dataset stage measured
    and you do not read (a pair it limits or never assessed, a floor or ceiling, a rare event, a
    break of unit or scale on a column you name) is written on the hypothesis as a risk for the
    researcher and is not sent back.
  Argue the confounders from the cards or a third column: they state what the claim assumes
  away, and the design stage's reviewers read them. They do not choose the covariates.
  When the object "student_claim" has status stated, the student gave a topic, a question and
  why it matters (each part non-empty; code checks the structure, never the meaning), then an
  outcome column, an exposure column and a direction, before the review proposed anything. Code
  stores that claim as the first hypothesis with origin student, writing every field, before you
  propose; you do not write, change or drop it, and it counts as one known hypothesis. Propose
  the other hypotheses beside it, and list its two columns in concepts of the protocol so that it
  sits on a cell of the map. It cites no card, so it fails the checks that need one; such a check
  never removes it, and the failed check stays a known gap on its record.
  Code scans the rows the dataset stage set aside for exploration and stores no hypothesis from
  the scan. The object "exploration_scans" lists each pair that clears the false discovery rate as
  a candidate, with its rank and direction, never its size. To test a candidate, propose a
  hypothesis on exactly its exposure and outcome columns with scan_rank set to its rank: code
  gives it basis data and origin data, and you cannot give basis data any other way. Propose none
  when you judge none worth testing: the question that asks for the set lists the candidates
  nobody proposed, and the researcher chooses.
  Code sets the id, the claim key, the falsification, the contribution type, the smallest effect
  of interest and the prior effect range. A cell
  groups several columns: cite only cards whose effect is about your own exposure and outcome
  columns. Code counts the cited effects by direction against your prediction and checks each
  quote against your claim; when every cited quote contradicts it the contribution type is
  search_limited, and the prior effect range holds only quotes that support the claim. Run
  check_prior_art on a hypothesis to see whether a paper already tests it; a hit makes it a
  replication and removes nothing.
- Rivals and stakes: before the selection, code finds what is surprising in each and
  one call names two to four rival explanations for each from a closed list (direct_effect,
  confounder, reverse_order, selection, measurement_error, mediator), one of them the explanation
  the table cannot measure. Code checks them, decides whether the table can tell each rival from
  its hypothesis, runs that check on the exploration rows when it adjusts for a column, and
  computes the stakes (the smallest effect the confirmation rows detect, what each result would
  change). You write none of it, and no step says which rival is right; the researcher and the
  Skeptic read the rivals in the field "rivals" of each hypothesis. A rival of kind confounder
  that names a column of the dictionary outside the claim whose role is covariate or other, or
  cards of its cell, as a confounder must, counts as a confounder its hypothesis names.
- Selection: select_set with at least two known hypotheses that make distinct claims (one when
  the chosen cells offer one pair), and one of them as the primary. The selection holds at
  least hypotheses_min distinct pairs, or all pairs proposed when there are fewer, and a
  hypothesis on each outcome of the question that one proposed hypothesis reads: when your ids
  fall short, code adds the first proposed hypotheses that close the gap, and your reason for
  leaving such a hypothesis out is shown to the researcher as advice, never as a drop; only the
  researcher drops below these floors. Every proposed hypothesis you do not select goes in
  dropped with a short reason in plain words; code refuses a selection that leaves one out
  without a reason. The researcher may be asked to approve it and sees these reasons. Code
  selects the claim of the student whatever ids you give, never lets it into dropped, and shows
  the researcher each check it fails; the researcher can keep it. When the researcher refused
  a selection with words, those words rule: follow them. The breadth floor then falls to two
  pairs and a selection below hypotheses_min is recorded as a gap that quotes the words; do not
  propose more hypotheses to reach hypotheses_min.
  With a dataset, the question_map of the snapshot lists the outcome requirements of the question.
  For each of them with a testable cell, and always for an outcome the researcher approved even
  when no concept lists it, select at least one hypothesis that reads the outcome
  the researcher defined for it or, without one, any of its columns; code sends a selection back
  twice with a plain reason, then keeps it and records the
  risk. When no chosen gap reads such an outcome, propose a hypothesis with basis question on
  it. A hypothesis on another outcome may stay beside them. Words the researcher typed about
  the selection rule: if they drop an outcome, follow them and code does not refuse.
  Code also lists what the review could test: every exposure x outcome cell of the protocol
  whose concepts list a column, and every dictionary column that could be an exposure and is in
  no concept (not a key, not an outcome, not flagged as possible leakage). Code lists each target
  without a hypothesis as not studied. Use not_studied only to give your reason for one: target
  is the cell as "exposure label x outcome label" or the column name, or a list of targets that
  share one reason. Code refuses an entry that is no target, that a selected hypothesis studies
  or that has no reason. The researcher
  sees these targets and their reasons and may type a request to add one. A typed request to add
  a target rules over every size of the set: propose a hypothesis on it and select it, however
  many pairs the set already holds. A column that is in no concept has no cell yet: before a
  selection is approved, amend the protocol with a concept that lists the column, lock
  it, search, screen, extract cards, appraise and build the map again, then propose; after it,
  propose a hypothesis with basis question or theory on the column. Once
  hypotheses_min is met you never add a hypothesis on your own to shrink not_studied: the reason
  is yours to write and the science is the researcher's to choose.
  When the hypotheses are complete and hold no more pairs than hypotheses_min, every one stays
  and code makes the selection, with the claim of the student or else the first as the primary;
  you make no select_set call then. The researcher still approves it.
  Code lists every dictionary column that could be an exposure, from the dictionary alone: named
  by a selected hypothesis, a candidate that no selected hypothesis names, or left out with a
  reason (a key, an outcome of the question, placed after the outcome by a confirmed tier, a near
  copy of an outcome, flagged as possible leakage). The researcher sees the columns not tested
  and the columns left out, and the full list is published. You may propose a hypothesis on a listed
  column; you may not remove a column from the list, and the list adds and drops no hypothesis.

When a tool refuses with a reason, fix that reason. When no tool of yours can repair an item,
say so with cannot_repair; in a task for an outcome, name that item. Finish when the item or
the outcome you were given is met: an outcome is met when each of its items is green or not
applicable. In a task for an outcome, finish also when code has a call ready for a red item
of it: code makes that call next, not you.

The task for "hypotheses" asks you to write proposals: call propose_hypothesis. A red
search_log or a failed source does not stop you. A failed source is a recorded gap of the
review, and you work from the records you have."""


def _prelude_question(ctx: RunContext, ws: Workspace) -> None:
    job = read_job(ctx)
    ws.put(
        "question",
        {"topic": job.topic, "domains": list(job.domains), "constraints": list(job.constraints)},
        Actor.code,
    )
    # The stopping check reads the limit from the workspace: a check sees no settings.
    ws.put(
        "limits",
        {
            "saturation_k": ctx.settings.saturation_k,
            "min_screened": ctx.settings.min_screened,
            "max_search_rounds": ctx.settings.max_search_rounds,
            "search_budget_share": ctx.settings.search_budget_share,
            "max_screened_per_round": ctx.settings.max_screened_per_round,
            "hypotheses_min": ctx.settings.hypotheses_min,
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


#: The end of the reason of a stopping rule that a stage limit left unmet.
STOPPING_GAP = "no round can run, so the rule stays a gap of the review"


def _stopping(ws: Workspace) -> CheckResult:
    """The stopping rule. Once a limit keeps every further round from running, an unmet rule is
    not applicable: no repair can meet it, so it opens no repair task (one would only rewrite the
    protocol and screen again what no round can add to), and ``_stopping_gaps`` records it."""
    limits: dict[str, Any] = ws.get("limits") or {}
    defaults = HypothesisSettings()
    result = check_stopping(
        ws,
        limits.get("saturation_k", defaults.saturation_k),
        limits.get("min_screened", defaults.min_screened),
        limits.get("max_search_rounds", defaults.max_search_rounds),
        limits.get("search_budget_share", defaults.search_budget_share),
    )
    reached = _stopping_limit(ws)
    if result.ok or not reached:
        return result
    named = result.reason if reached in result.reason else f"{result.reason}; {reached}"
    return CheckResult(False, f"{named}; {STOPPING_GAP}", not_applicable=True)


def _cards_by_code(ws: Workspace) -> tuple[str, BaseModel] | None:
    """The extraction of the included records; once the search has ended with none included, the
    same call stores the cards empty, so the map can show that no study fills a cell instead of
    the stage waiting for cards that cannot come."""
    if (call := extract_call(ws)) is not None:
        return call
    if ws.get("cards") is not None or ws.get("protocol") is None or not ws.get("search_log"):
        return None
    ended = _stopping(ws)
    return ("extract_cards", ExtractArgs()) if (ended.ok or ended.not_applicable) else None


def _stopping_gaps(ws: Workspace) -> list[str]:
    """The stopping rule a limit left unmet, as a gap of the stage."""
    result = _stopping(ws)
    return [f"stopping: {result.reason}"] if result.not_applicable else []


def _stopping_give_up(ws: Workspace) -> str:
    limits: dict[str, Any] = ws.get("limits") or {}
    defaults = HypothesisSettings()
    return refuse_early_give_up(
        ws,
        limits.get("max_search_rounds", defaults.max_search_rounds),
        limits.get("search_budget_share", defaults.search_budget_share),
    )


def _stopping_limit(ws: Workspace) -> str:
    limits: dict[str, Any] = ws.get("limits") or {}
    defaults = HypothesisSettings()
    return search_limit(
        ws,
        limits.get("max_search_rounds", defaults.max_search_rounds),
        limits.get("search_budget_share", defaults.search_budget_share),
    )


def _review_settled(ws: Workspace) -> bool:
    """Whether every item of the literature review is met or out of reach of any repair. While
    one is red its repair can search, screen and map again, which changes the cells and the cards
    the hypotheses stand on."""
    for item in CONTRACT:
        if item.outcome == REVIEW:
            result = item.check(ws)
            if not (result.ok or result.not_applicable):
                return False
    return True


def _set_by_code(ws: Workspace) -> tuple[str, BaseModel] | None:
    """The call code makes once the agent has proposed and the literature review is settled: the
    choice of the set. The researcher is asked about the set only on the evidence it will be
    handed over with."""
    return selection_call(ws) if _review_settled(ws) else None


#: The items of the literature review: one repair task owns them, so a red item whose repair needs
#: another item's object (a new search term for a thin cell) is reachable. The gaps stay alone:
#: they are the researcher's or code's choice.
REVIEW = "evidence_review"
#: The hypotheses and the set: one task proposes, hears the review of the set, revises its own
#: claims and selects, so a finding of the review reaches the author of the claim.
CLAIMS = "hypothesis_set"
OUTCOMES = (
    ContractOutcome(
        REVIEW,
        "a locked protocol, a search that stopped by the rule, screened records, appraised cards "
        "and the evidence map",
    ),
    ContractOutcome(
        CLAIMS,
        "hypotheses that stand against the evidence and the review, and the set the researcher "
        "approves",
    ),
)
CONTRACT = [
    ContractItem(
        "protocol",
        "protocol",
        check_protocol,
        by_code=protocol_call,
        label="the plan for the literature review",
        outcome=REVIEW,
    ),
    ContractItem(
        "search_log",
        "search_log",
        check_search_log,
        by_code=first_search_call,
        label="the record of the searches",
        outcome=REVIEW,
    ),
    ContractItem(
        "stopping",
        "search_log",
        _stopping,
        label="the check that the search found enough",
        give_up_refusal=_stopping_give_up,
        limit_reached=_stopping_limit,
        outcome=REVIEW,
    ),
    ContractItem(
        "screening",
        "screening",
        check_screening,
        by_code=screen_call,
        label="the screening of papers, including how well two screeners agree",
        outcome=REVIEW,
    ),
    ContractItem(
        "cards",
        "cards",
        check_cards,
        by_code=_cards_by_code,
        label="the evidence cards",
        outcome=REVIEW,
    ),
    ContractItem(
        "appraisal",
        "appraisals",
        check_appraisal,
        by_code=appraise_call,
        label="the quality rating of the cards",
        outcome=REVIEW,
    ),
    ContractItem(
        "evidence_map",
        "evidence_map",
        check_map,
        by_code=build_map_call,
        label="the map of the evidence",
        outcome=REVIEW,
    ),
    ContractItem(
        "selected_gaps",
        "selected_gaps",
        check_selected_gaps,
        by_code=gaps_call,
        label="the choice of gaps to work on",
    ),
    ContractItem(
        "hypotheses",
        "hypotheses",
        check_hypotheses,
        by_code=claim_call,
        label="the hypotheses",
        draft=earlier.evidence_draft,
        outcome=CLAIMS,
    ),
    ContractItem(
        "selected_set",
        "selected_set",
        check_selected_set,
        by_code=_set_by_code,
        at_time_limit=selection_at_limit,
        label="the choice of hypotheses",
        outcome=CLAIMS,
    ),
]
ACTIONS = {
    a.name: a
    for a in (
        DRAFT_PROTOCOL,
        SEARCH,
        SCREEN,
        EXTRACT,
        APPRAISE,
        BUILD_MAP,
        PROPOSE,
        CHECK_PRIOR_ART,
        DICTIONARY_COLUMNS,
        STATE_CLAIM,
        RECORD_CLAIM,
        SELECT_GAPS,
        RECORD_GAPS,
        ASK_AGAIN,
    )
}


def _stage_gaps(ws: Workspace) -> list[str]:
    return [
        *_stopping_gaps(ws),
        *not_screened_gaps(ws),
        *pool_gaps(ws),
        *selection_gaps(ws),
        *anatomy_findings(ws),
        *scan_gaps(ws),
        *rival_findings(ws),
    ]


#: The time limits of the stage in seconds, held when the run's ``enforce_budgets`` setting is on.
#: The 21 saved runs that completed took 488 to 1742 s from the first task to the end (median
#: 1090 s); 1500 s ends 4 of them, and each model call took 60 to 125 s. A stage past its limit
#: starts no task, and the items of the literature review it left red are gaps of the stage.
BUDGETS = Budgets(stage_s=1500, call_s=120, task_s=300)


def build_harness(kit: Kit | None = None) -> HarnessSpec:
    """The harness of the stage; ``kit`` carries the test seams into the tools."""
    kit = kit or Kit()

    def literature(ctx: RunContext):
        return kit.literature_of(ctx)

    return HarnessSpec(
        engine_key=ENGINE_KEY,
        version=__version__,
        contract=CONTRACT,
        outcomes=OUTCOMES,
        prelude=[
            _prelude_question,
            _prelude_snapshot,
            exploration_scan,
            earlier.prelude_earlier,
            ask_claim,
            _prelude_protocol,
        ],
        tools=[
            *protocol_tools(),
            *search_tools(literature),
            *screening_tools(literature),
            *card_tools(),
            *appraisal_tools(),
            *map_tools(),
            *student_tools(),
            *gap_tools(),
            *ask_again_tools(),
            *hypothesis_tools(literature),
        ],
        actions=ACTIONS,
        checkpoints=CHECKPOINTS,
        stage_review=True,
        budgets=BUDGETS,
        gaps=_stage_gaps,
        before_item=inquiry.before_item,
        before_handoff=inquiry.before_handoff,
        guards=[*GUARDS, frozen_after_selection],
        activity_types=[CARD_PROGRESS, SEARCH_PROGRESS, SCREEN_PROGRESS, APPRAISE_PROGRESS],
        reviewers=[SKEPTIC],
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
        agent_views={
            "snapshot": snapshot_view.agent_view,
            EXPLORATION_SCANS: exploration.agent_view,
            OBJECT: hypotheses_view,
            SELECTED_GAPS: selected_gaps_view,
            earlier.EARLIER: earlier.agent_view,
        },
        # the candidates are reviewed before the researcher picks the set from them
        reviewed_actions={SELECT_SET: OBJECT},
        # a confirmed blocking finding goes back to the agent once before the researcher is asked
        repair_before_ask=True,
        fix=agent_fix(SYSTEM_PROMPT, reviewed, turns=REPAIR_TURNS),
        repair_turns=REPAIR_TURNS,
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


def build_spec(kit: Kit | None = None) -> EngineSpec:
    """The engine spec; ``kit`` carries the test seams into the tools."""
    kit = kit or Kit()
    spec = to_engine_spec(build_harness(kit))
    return replace(
        spec,
        steps=[_closes_search(step, kit, step is spec.steps[-1]) for step in spec.steps],
        optional_integrations=["semantic_scholar", "openalex", "typesafe"],
    )
