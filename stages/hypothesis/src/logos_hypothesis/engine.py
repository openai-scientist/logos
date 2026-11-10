"""The hypothesis engine: a rapid review on the common stage harness. Read this file to know the
whole flow.

    protocol -> search -> screen -> extract cards -> appraise -> evidence map -> hypotheses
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

from logos_contract.artifacts import (
    DATASET_BRIEF,
    DATASET_DATA_CARD,
    DATASET_DATA_SUGGESTIONS,
    EVIDENCE_RECORDS,
)
from logos_contract.handoff import DatasetSnapshot, Fitness
from logos_engine import EngineSpec, RunContext, StepError
from logos_engine.harness import (
    Actor,
    CheckResult,
    ContractItem,
    HarnessSpec,
    Workspace,
    agent_fix,
    to_engine_spec,
)

from logos_hypothesis import __version__, names
from logos_hypothesis.checkpoints import CHECKPOINTS
from logos_hypothesis.evidence.appraisal import (
    APPRAISE,
    appraisal_tools,
    appraise_call,
    check_appraisal,
)
from logos_hypothesis.evidence.cards import EXTRACT, card_tools, check_cards, extract_call
from logos_hypothesis.evidence.evidence_map import (
    BUILD_MAP,
    build_map_call,
    check_map,
    map_tools,
)
from logos_hypothesis.evidence.protocol import DRAFT_PROTOCOL, check_protocol, protocol_tools
from logos_hypothesis.evidence.screening import (
    SCREEN,
    check_screening,
    screen_call,
    screening_tools,
)
from logos_hypothesis.evidence.search import (
    SEARCH,
    check_search_log,
    check_stopping,
    first_search_call,
    refuse_early_give_up,
    search_tools,
)
from logos_hypothesis.handoff import (
    build_evidence,
    build_hypotheses,
    build_hypothesis_set,
    build_literature_base,
)
from logos_hypothesis.hypotheses import (
    CHECK_PRIOR_ART,
    DICTIONARY_COLUMNS,
    GUARDS,
    PROPOSE,
    SELECT_SET,
    check_hypotheses,
    check_selected_set,
    hypothesis_tools,
    selection_gaps,
)
from logos_hypothesis.kit import INVALID_PARAMS, Kit, read_job
from logos_hypothesis.review import OBJECT, SKEPTIC, reviewed
from logos_hypothesis.settings import HypothesisSettings
from logos_hypothesis.student_claim import (
    RECORD_CLAIM,
    STATE_CLAIM,
    ask_claim,
    claim_call,
    student_tools,
)

ENGINE_KEY = names.ENGINE_KEY
SNAPSHOT_SCHEMA = "dataset.snapshot/v1"
#: The code of the failure of a run whose dataset snapshot has no split.
SNAPSHOT_WITHOUT_SPLIT = "SNAPSHOT_WITHOUT_SPLIT"
#: The most turns of a repair task: a contract item or a blocking review finding.
REPAIR_TURNS = 12
LITERATURE_BASE_FILE, LITERATURE_BASE = "literature_base.json", f"{ENGINE_KEY}.literature_base/v1"
HYPOTHESIS_SET_FILE, HYPOTHESIS_SET = "hypothesis_set.json", f"{ENGINE_KEY}.set/v1"

SYSTEM_PROMPT = """\
You run a rapid review that ends in hypotheses a later stage can test. You repair one contract
item at a time with your tools; code checks every item and tells you what is missing. The flow:
protocol, search, screening, evidence cards, appraisal, evidence map, hypotheses, selection.

Read the objects "question" (topic, domains, constraints) and, when a dataset is given,
"snapshot" (its dictionary lists the columns) with read_object before you write the protocol.
When a dataset is given, call dictionary_columns first: it lists every column of the dictionary
(name, type, time axis, role) in one answer, without paging. Do not page through the snapshot
to count the columns.

- Protocol: write it, then lock it. Each of the four PECO elements (population, exposure,
  comparator, outcome) needs a phrase; an empty or blank one is refused. Search and screening
  use only a locked protocol. A concept
  lists dataset columns only when a snapshot is given, and only columns of its dictionary.
  Rapid reviews draw on indirect evidence: the population criterion admits the target population
  and comparable ones (for example other occupations or a general workforce when the target is
  one profession); how well each study's population matches is judged in the appraisal and shown
  as a gap of the evidence map, so do not exclude for population what can inform the question.
  An edit after screening is an amendment and needs amendment_reason, the reason the protocol
  changes; code refuses it without one. Every version stays in the record. Lock it, then
  screen: new search strings or sources keep the screening done so far, and a change of the
  eligibility criteria screens every record again. Amend when screening keeps nothing, and add
  search strings when the stopping rule asks for another round.
- Search: run_search takes only search strings of the protocol. The PRISMA counts come from code.
  After each round, screen the new records. Run another round while the last round added as many
  eligible papers as saturation_k (an object "limits") or more; stop when it added fewer, at
  least two rounds were answered and at least min_screened records are screened. A round in which
  no source answered does not count. After max_search_rounds rounds no round runs; if the rule is
  still unmet, call cannot_repair on it; before that limit the call is refused on this rule. A
  source that failed has no finding: run its
  queries again, or call cannot_repair to keep the failure as a gap of the review. A source that
  answers HTTP 429 is an external gap that code records once; do not repair it. A round whose
  queries all ran before is refused. Every exposure x outcome cell needs a search string that holds
  the label of its exposure and the label of its outcome, and with a dataset only the cells whose
  concepts both list columns; the protocol is refused without one. A cell with no study is a
  true_gap only when at least two sources returned hits for it, no page of them was full (hits at
  the limit) and no card without an effect exists; otherwise it is search_limited, which says the
  search was too narrow to show a gap.
- Screening: a review of at most screening_dual_limit records has every record screened by two
  screeners; a larger one every fifth record, and every other record of the call when kappa is
  below screening_kappa_target. The agreement is published, not repaired. A record with no abstract
  is looked up by DOI; one still without an abstract is read on its title alone and never
  included, and does not count toward min_screened.
  Code excludes a record that a source reports as retracted, with the reason retracted, and drops
  its card.
- Cards and appraisal: extract a card for every included record and appraise every card. Each
  quote is copied from the abstract and each number is in its quote. Code already makes the first
  search round, the screening, the extraction, the appraisal and the map with no ids before a
  task starts, so a task for them means that call failed or left a problem: read its reason.
- Evidence map: call build_map after the cards and appraisals are final. A cell whose appraised
  cards are all high risk is never read as a replication, and code sets a certainty floor for each
  cell that the selection question shows. Counts, gaps and
  testability come from code, never from your text.
- Hypotheses: propose hypotheses on at least hypotheses_min distinct exposure-outcome pairs (an
  object "limits"), fewer only when the dictionary offers fewer testable pairs. Search the
  literature for each candidate exposure among the dictionary columns, not only the first idea.
  Call cannot_repair when the question names one exposure and one outcome and no other pair
  fits. Use propose_hypothesis; each one:
  - sits on one cell of the evidence map, and every card it cites is in that cell;
  - makes a claim (exposure, outcome, prediction) that no other hypothesis makes;
  - names at least one confounder, and every confounder cites cards that exist. A claim_type
    "causal" is an effect under stated assumptions, because the data are observational: it needs
    its confounders, and code refuses it without them;
  - has a draft estimand with population, exposure contrast, outcome and summary measure, none
    empty;
  - has a falsification with a text and a zone of two values (an open end is null) and a unit;
  - with a dataset, lists exposure and outcome columns of the dictionary, and its cell is
    testable with the dataset;
  - with a dataset, names no covariates: code chooses them in the design stage, from the columns
    measured before the exposure that are related to it, and ignores any you name; code refuses
    a column the dictionary places after the outcome.
  - with a dataset, an exposure column is not a key, not measured after the outcome, not the
    outcome itself and not a covariate; code refuses it. A column flagged as possible leakage as
    the exposure, and a change score as the outcome of an exposure that measures the same thing
    (a change regressed on its own start, regression to the mean), are sent back once; proposed
    again they are kept and the researcher sees the risk.
  Argue the confounders from the cards: they state what the claim assumes away, and the design
  stage's reviewers read them. They do not choose the covariates.
  When the object "student_claim" has status stated, the student gave an outcome column, an
  exposure column and a direction before the review. Code stores that claim as the first
  hypothesis with origin student, writing every field, before you propose; you do not write,
  change or drop it, and it counts as one known hypothesis. Propose the other hypotheses beside
  it, and list its two columns in concepts of the protocol so that it sits on a cell of the map.
  It cites no card, so it fails the checks that need one; such a check never removes it, and the
  failed check stays a known gap on its record.
  Code sets the id, the claim key, the contribution type and the prior effect range. A cell
  groups several columns: cite only cards whose effect is about your own exposure and outcome
  columns. Code counts the cited effects by direction against your prediction and checks each
  quote against your claim; when every cited quote contradicts it the contribution type is
  search_limited, and the prior effect range holds only quotes that support the claim. Run
  check_prior_art on a hypothesis to see whether a paper already tests it; a hit makes it a
  replication and removes nothing.
- Selection: select_set with at least two known hypotheses that make distinct claims, and one
  of them as the primary. Include every distinct proposed pair unless the researcher drops one;
  the selection holds at least hypotheses_min distinct pairs, or all pairs proposed when there
  are fewer. Every proposed hypothesis you do not select goes in dropped with a short reason in
  plain words; code refuses a selection that leaves one out without a reason. The researcher
  may be asked to approve it and sees these reasons. Code selects the claim of the student
  whatever ids you give, never lets it into dropped, and shows the researcher each check it fails;
  the researcher can keep it. When the researcher refused a selection
  with words, those words rule: follow them. The breadth floor then falls to two pairs and a
  selection below hypotheses_min is recorded as a gap that quotes the words; do not propose
  more hypotheses to reach hypotheses_min.
  With a dataset, the question_map of the snapshot lists the outcome requirements of the question.
  For each of them with a testable cell, select at least one hypothesis that reads the outcome
  the researcher defined for it or, without one, any of its columns; code sends a selection back
  twice with a plain reason, then keeps it and records the
  risk. A hypothesis on another outcome may stay beside them. Words the researcher typed about
  the selection rule: if they drop an outcome, follow them and code does not refuse.
  Code also lists what the review could test: every exposure x outcome cell of the protocol
  whose concepts list a column, and every dictionary column that could be an exposure and is in
  no concept (not a key, not an outcome, not flagged as possible leakage). Each target without a
  hypothesis goes in not_studied with a short reason: target is the cell as "exposure label x
  outcome label" or the column name, or a list of targets that share one reason. Code refuses
  a selection that leaves a target unaccounted and names up to 12 missing ones. The researcher
  sees these targets and their reasons and may type a request to add one. A typed request to add
  a target rules over every size of the set: propose a hypothesis on it and select it, however
  many pairs the set already holds. A column that is in no concept has no cell yet: amend the
  protocol with a concept that lists the column and a search string that names its cell, lock
  it, search, screen, extract cards, appraise and build the map again, then propose. You never
  add a hypothesis on your own to shrink not_studied: the reason is yours to write and the
  science is the researcher's to choose.
  Code lists every dictionary column that could be an exposure, from the dictionary alone: named
  by a selected hypothesis, a candidate that no selected hypothesis names, or left out with a
  reason (a key, an outcome of the question, measured after the outcome, a near copy of an
  outcome, flagged as possible leakage). The researcher sees the columns not tested and the
  columns left out, and the full list is published. You may propose a hypothesis on a listed
  column; you may not remove a column from the list, and the list adds and drops no hypothesis.

When a tool refuses with a reason, fix that reason. When no tool of yours can repair an item,
say so with cannot_repair. Finish when the item you were given is met.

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
            "hypotheses_min": ctx.settings.hypotheses_min,
        },
        Actor.code,
    )


def _prelude_snapshot(ctx: RunContext, ws: Workspace) -> None:
    file = ctx.input(SNAPSHOT_SCHEMA)
    if file is None:
        return
    try:
        snapshot = DatasetSnapshot.model_validate(json.loads(file.path.read_bytes()))
    except ValueError as exc:  # JSON errors and pydantic's ValidationError
        raise StepError(INVALID_PARAMS, f"the dataset snapshot is not valid: {exc}") from exc
    if snapshot.fitness is Fitness.not_fit and not snapshot.split:
        # A split of kind none is a decision of the dataset stage; an empty split means the stage
        # ended before it decided one, so no later stage can run on the data.
        raise StepError(
            SNAPSHOT_WITHOUT_SPLIT,
            "The dataset stage ended before it decided a split, so the dataset is not fit for the "
            "question yet. Answer the open items of the dataset stage, then run the dataset stage "
            "again.",
        )
    ws.put("snapshot", snapshot.model_dump(mode="json"), Actor.code)


def _stopping(ws: Workspace) -> CheckResult:
    limits: dict[str, Any] = ws.get("limits") or {}
    defaults = HypothesisSettings()
    return check_stopping(
        ws,
        limits.get("saturation_k", defaults.saturation_k),
        limits.get("min_screened", defaults.min_screened),
        limits.get("max_search_rounds", defaults.max_search_rounds),
    )


def _stopping_give_up(ws: Workspace) -> str:
    limits: dict[str, Any] = ws.get("limits") or {}
    return refuse_early_give_up(
        ws, limits.get("max_search_rounds", HypothesisSettings().max_search_rounds)
    )


CONTRACT = [
    ContractItem(
        "protocol", "protocol", check_protocol, label="the plan for the literature review"
    ),
    ContractItem(
        "search_log",
        "search_log",
        check_search_log,
        by_code=first_search_call,
        label="the record of the searches",
    ),
    ContractItem(
        "stopping",
        "search_log",
        _stopping,
        label="the check that the search found enough",
        give_up_refusal=_stopping_give_up,
    ),
    ContractItem(
        "screening",
        "screening",
        check_screening,
        by_code=screen_call,
        label="the screening of papers, including how well two screeners agree",
    ),
    ContractItem("cards", "cards", check_cards, by_code=extract_call, label="the evidence cards"),
    ContractItem(
        "appraisal",
        "appraisals",
        check_appraisal,
        by_code=appraise_call,
        label="the quality rating of the cards",
    ),
    ContractItem(
        "evidence_map",
        "evidence_map",
        check_map,
        by_code=build_map_call,
        label="the map of the evidence",
    ),
    ContractItem(
        "hypotheses",
        "hypotheses",
        check_hypotheses,
        by_code=claim_call,
        label="the hypotheses",
    ),
    ContractItem(
        "selected_set", "selected_set", check_selected_set, label="the choice of hypotheses"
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
    )
}


def build_spec(kit: Kit | None = None) -> EngineSpec:
    """The engine spec; ``kit`` carries the test seams into the tools."""
    kit = kit or Kit()

    def literature(ctx: RunContext):
        return kit.literature(ctx, ctx.settings)

    harness = HarnessSpec(
        engine_key=ENGINE_KEY,
        version=__version__,
        contract=CONTRACT,
        prelude=[_prelude_question, _prelude_snapshot, ask_claim],
        tools=[
            *protocol_tools(),
            *search_tools(literature),
            *screening_tools(literature),
            *card_tools(),
            *appraisal_tools(),
            *map_tools(),
            *student_tools(),
            *hypothesis_tools(literature),
        ],
        actions=ACTIONS,
        checkpoints=CHECKPOINTS,
        stage_review=True,
        gaps=selection_gaps,
        guards=GUARDS,
        reviewers=[SKEPTIC],
        system_prompt=SYSTEM_PROMPT,
        handoff=(names.HYPOTHESES_FILE, names.HYPOTHESES),
        build_handoff=build_hypotheses,
        # The dataset inputs of a run without a snapshot are read by ``read_job``.
        input_schemas=[
            SNAPSHOT_SCHEMA,
            DATASET_BRIEF,
            DATASET_DATA_CARD,
            DATASET_DATA_SUGGESTIONS,
            EVIDENCE_RECORDS,
        ],
        settings_model=HypothesisSettings,
        review_object=OBJECT,
        # the candidates are reviewed before the researcher picks the set from them
        reviewed_actions={SELECT_SET: OBJECT},
        fix=agent_fix(SYSTEM_PROMPT, reviewed, turns=REPAIR_TURNS),
        repair_turns=REPAIR_TURNS,
        outputs=[
            (names.EVIDENCE_FILE, names.EVIDENCE, build_evidence),
            (LITERATURE_BASE_FILE, LITERATURE_BASE, build_literature_base),
            (HYPOTHESIS_SET_FILE, HYPOTHESIS_SET, build_hypothesis_set),
        ],
    )
    return replace(
        to_engine_spec(harness), optional_integrations=["semantic_scholar", "openalex", "typesafe"]
    )
