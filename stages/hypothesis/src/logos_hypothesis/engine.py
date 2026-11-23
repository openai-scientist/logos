"""The hypothesis engine: a rapid review on the common stage harness. Read this file to know the
whole flow.

    protocol -> search -> screen -> extract cards -> appraise -> evidence map -> choose gaps
                                                         (brief: what the field says of each pair)
                                                                                   |
                                                                              hypotheses
                                                                                   |
                                                                            select the set

Code runs the prelude (the question and the dataset snapshot); an agent then repairs one contract
item at a time with the tools of ``evidence/`` and ``hypotheses.py``. Each item is a check on the
workspace; the run ends when none is red or the budget is spent, and what is still open is
published as a gap. ``handoff.py`` builds the published artifacts.

The setting ``review_depth`` picks the review: a ``brief`` (the default) runs search rounds with
English strings aimed at the confounding, mechanism and size of each pair, one screener, and then
the brief of ``evidence/brief.py``; once the map exists it goes on to another round, refining the
terms, while a cell holds fewer than ``min_studies_per_cell`` studies (the stop rule its protocol
states) and fewer than ``brief_search_rounds`` rounds ran. A
``systematic`` review runs two screeners and the stopping rule over more rounds, and writes no
brief.
"""

from __future__ import annotations

import json
from dataclasses import replace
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
    to_engine_spec,
)
from pydantic import BaseModel

from logos_hypothesis import (
    __version__,
    adjustment_evidence,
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
from logos_hypothesis.covariate_roles import CONFIRM_ROLES, roles_call
from logos_hypothesis.covariate_roles import tools as covariate_role_tools
from logos_hypothesis.evidence import brief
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
    check_cell_support,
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
    check_one_round,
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
    approve_handed_set,
    assume_handed_set,
    check_hypotheses,
    check_selected_set,
    handed_set_lines,
    hypotheses_view,
    hypothesis_tools,
    selected_gaps_view,
    selection_at_limit,
    selection_call,
    selection_gaps,
)
from logos_hypothesis.inquiry import rival_findings
from logos_hypothesis.kit import INVALID_PARAMS, Kit, read_job
from logos_hypothesis.review import OBJECT, SKEPTIC, reviewed
from logos_hypothesis.review_lines import review_lines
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
You turn the researcher's question and the evidence into hypotheses worth testing. Code checks
what the review still lacks, and your tools say why they refuse: fix that reason. When no tool of
yours can repair an item, call cannot_repair with the reason; the researcher sees it. In a task
for an outcome, name the item.

Read the objects "question" (topic, domains, constraints) and, when a dataset is given,
"snapshot" (each column and what the question asks of the table) with read_object before you
write the protocol. The snapshot holds no value and no statistic of a column. With a dataset, call
dictionary_columns first: it lists every column with its role, meaning and place on the timeline.
The project brief may list next research from the last run. Those are proposals, and the
researcher picks. The question is the object "question", never a proposal.

When the object "earlier_results" exists, the researcher's earlier runs on this file tested
claims, and their results are unsealed. Read it before you propose. Decide what this run does
with each claim: replicate it (its result is unsettled, weak, or named replicate as
its next step), sharpen it (a subgroup, a mechanism, a rival the earlier run left open), or ask a
new question. Do not propose an earlier claim again only because the review finds it again. A
claim chosen now is chosen after those results were seen on the same rows, so the design stage
labels it exploratory. The statement of a hypothesis says what would be true of the people
studied, never what kind of test this run is. When the researcher rejects the set and asks to
change an earlier answer that code used (their claim or their gaps), call ask_again with that
topic.

Evidence. Rapid reviews draw on indirect evidence. The population criterion of the protocol
admits the target population and comparable ones (for example other occupations or a general
workforce when the target is one profession). The appraisal judges how well each study's
population matches, and the evidence map shows it as a gap. So do not exclude for population
what can inform the question. Write kind_of_person of the protocol as the field's (the kind of
people the question is about, for example secondary-school students), never as the rows or the
schools of the table at hand, and put the table's own place or course in stratum, a comment that
never excludes: a study of the same kind of people elsewhere is evidence.
The literature is searched in English whatever language the run speaks: the terms of a concept
are English words and synonyms that papers use, and a label in the researcher's language is for
the researcher. When a round finds few eligible papers, read the exclusion reasons and refine:
other terms the field uses, a broader population or design.
Code runs the search rounds, the screening, the extraction, the appraisal and the map. A task
for one of them means that call failed or left a problem: read its reason. Once such a call is
ready, finish; code makes it next. A failed source is a recorded gap of the review: work from
the records you have. The review is there to tell you what is known: the mechanisms, the common
causes and selection that others found, the size of an effect. A thin review is a stated limit,
not a reason to search again. When you call
build_map, give outcome_sides: for each outcome concept,
whether up, down or neither is good for those studied, read from what its column means.
In a brief (review_depth in the object "limits"), one screener reads each record, and the search
goes on, once the map exists, for up to max_search_rounds rounds while a cell of the map holds
fewer studies than the protocol's stop_rule asks for. A study that measures a neighbouring
construct is listed as related in its cell and is never counted.
After the map, call write_brief for every testable cell: from the cards, the common
causes, mediators and colliders the field names for the relation, each with the dataset column
that measures it, or no column when the table does not; the direction the field expects and how
settled it is; a few cards to cite. Every claim names the cards it rests on, and a card that says
nothing of a role is no ground for it. Code computes the size of the effect. The roles are
premises the design stage reads, so name the strongest common cause first.
After the map, code asks the researcher to choose one to three gaps. The objects
"gap_candidates", "selected_gaps" and "gap_anatomy" hold them.
Hypotheses. Read selected_gaps first: for each chosen cell it holds the columns of both concepts
and the effects its cards report. Propose a hypothesis on each chosen gap with propose_hypothesis;
the item stays red and names the chosen gaps that hold none. When no hypothesis can stand on a
gap, call cannot_repair with the reason. No count of hypotheses is asked for: propose the pairs
the evidence supports, and never invent one to make the set larger.
A column pair holds one claim. Proposing again on the pair of your own hypothesis revises it.
Revise it when a review finding, the earlier results or any evidence against it show the claim is
wrong, rather than defend it to the researcher. The researcher's own claim is never replaced.
Weigh what speaks against it: a result of this file's own earlier runs outweighs a study on
other people, and a study outweighs an abstract. The predicted direction is yours to judge and
to defend: say in the reasoning what speaks for it and what speaks against it. A prediction of
no direction answers another question than the one the researcher asked, so make it only when
the evidence against a direction is stronger than the evidence for it, and say which.
- Cite only cards whose effect is about your own exposure and outcome columns: a cell groups
  several columns.
- The population is part of the question. When the question map has a population row, write the
  people it names (its requirement and levels) in the question's words, not a wider group. When
  the claim will speak for other rows (the row is not confirmed, or names no level, so the design
  runs every row), say so in the population and why. Never widen it silently.
- Argue a third variable from the cards or a third column only when you can state its parts; none
  is required, and the rivals hold the cause no column measures. What you name states what the
  claim assumes away, and the design stage's reviewers read it. You do not choose the covariates.
  State the role of each one in its parts: can the exposure change it, can the outcome change it,
  can it change the exposure, can it change the outcome, and when is it fixed relative to the
  exposure. Answer each from how the column is made and when it is recorded, with the card or
  passage you read it from, or say you assume it; cannot_tell is a valid answer. Code derives the
  role from the parts, and a second reading that never sees yours states the same parts: where
  the two give two roles, the finding asks the researcher. A column the exposure or the outcome can
  change is a mediator or a collider, never a common cause, however the estimate moves with it.
- A causal claim on observational data is an effect under stated assumptions: state them.

When the object "student_claim" has status stated, code stores that claim as the first
hypothesis before you propose. You do not write, change or drop it. Propose the other hypotheses
beside it, and list its two columns in concepts of the protocol so that it sits on a cell of the
map. Read the student's question and the documents for what the question asks, and record it with
read_student_claim (question_kind and kind_reason; for an effect question whose exposure a document
says was assigned at random, the passage in assignment_refs and its words, copied exactly, in
assignment_quote). Leave the assignment out when no passage says how it was assigned.

When the student's claim is the first hypothesis with no columns (origin student, a field
student_words, no variables), its statement is the student's own words and you never change it. Once
the evidence map exists, call map_claim_columns with the dataset columns and the direction that
claim names; if no column fits it, leave it and say so in your reasons. Read the student's words
and the documents for what the question asks: pass claim_type and question_kind with it. For an
effect question whose exposure a document says was assigned at random (a lottery, a random draw, a
coin flip), pass the passage in assignment_refs and its words, copied exactly, in assignment_quote.

When the object "exploration_notes" exists, the researcher asked each of its questions of the
exploration rows. Read the notes before you propose: a hypothesis built from a note says so in
its statement, and it is exploratory until the researcher locks it and the confirmation rows are
computed.

Code scans the rows set aside for exploration. The object "exploration_scans" lists each pair
that clears the false discovery rate as a candidate, with its rank and direction, never its size.
To test a candidate, propose a hypothesis on exactly its exposure and outcome columns with
scan_rank set to its rank. Propose none when you judge none worth testing.

Selection. Use select_set to pick the hypotheses worth testing and name the primary one. Give
every proposed hypothesis you leave out a short reason in plain words. When the researcher
refused a selection with words, those words rule: follow them, and do not propose more
hypotheses to widen the set. A typed request to add a target rules over the size of the
set: propose a hypothesis on it and select it. Use not_studied only to give your reason for a
target left without a hypothesis. Never add a hypothesis on your own
to shrink not_studied: the reason is yours to write and the science is the researcher's to
choose. A column that is in no concept has no cell yet: before a selection is approved, amend the
protocol with a concept that lists the column, lock it, and let the search, screening, cards,
appraisal and map run again, then propose; after approval, propose a hypothesis with basis
question or theory on the column.

A rival explanation the researcher asks for in a request goes in with add_rival: pass the
request's id and their words exactly, and the request is closed with it.

Finish when the item or the outcome you were given is met: an outcome is met when each of its
items is green or not applicable. In a task for an outcome, finish also when code has a call
ready for a red item of it: code makes that call next, not you. A red search_log or a failed
source does not stop a task for "hypotheses": call propose_hypothesis."""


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
            "max_search_rounds": ctx.settings.search_rounds(),
            "source_retries": ctx.settings.source_retries,
            "review_depth": ctx.settings.review_depth,
            "search_budget_share": ctx.settings.search_budget_share,
            "max_screened_per_round": ctx.settings.max_screened_per_round,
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
    research_ledger.seed(ws, snapshot.ledger)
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


#: The end of the reason of a stopping rule that a stage limit left unmet.
STOPPING_GAP = "no round can run, so the rule stays a gap of the review"


def _brief_stopping(ws: Workspace) -> CheckResult:
    """A brief stops when its round is screened and every cell of the map holds the studies the
    protocol's stop rule asks for, or a limit keeps another round from running."""
    result = check_one_round(ws)
    return result if not result.ok else check_cell_support(ws)


def _stopping(ws: Workspace) -> CheckResult:
    """The stopping rule. Once a limit keeps every further round from running, an unmet rule is
    not applicable: no repair can meet it, so it opens no repair task (one would only rewrite the
    protocol and screen again what no round can add to), and ``_stopping_gaps`` records it."""
    limits: dict[str, Any] = ws.get("limits") or {}
    defaults = HypothesisSettings()
    result = (
        _brief_stopping(ws)
        if brief.depth(ws) == "brief"
        else check_stopping(
            ws,
            limits.get("saturation_k", defaults.saturation_k),
            limits.get("min_screened", defaults.min_screened),
            limits.get("max_search_rounds", defaults.max_search_rounds),
            limits.get("search_budget_share", defaults.search_budget_share),
        )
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


def _claim_by_code(ws: Workspace) -> tuple[str, BaseModel] | None:
    """The claim the student stated in the question once the map exists, else the claim of the
    case, which needs no review."""
    return claim_call(ws) or entry.case_claim_call(ws)


def _set_by_code(ws: Workspace) -> tuple[str, BaseModel] | None:
    """The call code makes once the agent has proposed and the literature review is settled: the
    researcher's question on the roles of the third columns, once, and then the choice of the set.
    The researcher is asked about the set only on the evidence it will be handed over with."""
    if not _review_settled(ws):
        return None
    return roles_call(ws) or selection_call(ws)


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
        "a locked protocol, a search that stopped by the rule, screened records, appraised cards, "
        "the evidence map and, in a brief, what the field says of each pair",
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
        by_code=gaps_call,
        label="the choice of gaps to work on",
    ),
    ContractItem(
        "hypotheses",
        "hypotheses",
        check_hypotheses,
        by_code=_claim_by_code,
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
        boundary="S4",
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
        brief.WRITE_BRIEF,
        PROPOSE,
        CHECK_PRIOR_ART,
        DICTIONARY_COLUMNS,
        STATE_CLAIM,
        RECORD_CLAIM,
        SELECT_GAPS,
        RECORD_GAPS,
        ASK_AGAIN,
        CONFIRM_ROLES,
        ADD_RIVAL,
        refutation.TEST_IMPLICATION,
    )
}


def _stage_gaps(ws: Workspace) -> list[str]:
    return [
        *_stopping_gaps(ws),
        *not_screened_gaps(ws),
        *brief.brief_gaps(ws),
        *entry.gaps(ws),
        *selection_gaps(ws),
        *anatomy_findings(ws),
        *scan_gaps(ws),
        *adjustment_evidence.gaps(ws),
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
            entry.prelude_entry,
            _prelude_snapshot,
            exploration_scan,
            adjustment_evidence.prelude,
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
            *brief.brief_tools(),
            *student_tools(),
            *entry.tools(),
            *gap_tools(),
            *ask_again_tools(),
            *covariate_role_tools(),
            *add_rival_tools(),
            *hypothesis_tools(literature),
            *refutation.tools(),
        ],
        actions=ACTIONS,
        checkpoints=CHECKPOINTS,
        stage_review=True,
        stage_review_summary=review_lines,
        stage_review_gate_lines=handed_set_lines,
        on_stage_approved=approve_handed_set,
        # only owed gates are asked: the counts and the agent-decided lines join the set question
        review_in_ask=True,
        # the counts of the search and the evidence map the researcher accepts open first
        review_reads=(names.STORY_FILE,),
        budgets=BUDGETS,
        gaps=_stage_gaps,
        before_item=inquiry.before_item,
        before_handoff=_before_handoff,
        guards=[*GUARDS, frozen_after_selection],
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
        agent_views={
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
        fix=agent_fix(SYSTEM_PROMPT, reviewed, turns=REPAIR_TURNS, close_requests=True),
        # a note of several parts is one request each; a request is closed before the stage
        # finishes, or by code as not done when the revision runs out of budget
        split_note=True,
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
        optional_integrations=["semantic_scholar", "openalex", "typesafe"],
    )
