"""Hypotheses of the review: proposed with a basis (a chosen gap, the question, or a theory),
checked by code against the map, the cards and the dataset, checked for prior art, and chosen as
a set. Where a hypothesis sits on the evidence map is a label code computes, never a reason to
drop it.

Code sets every id, key and number, and writes the falsification from the prediction. A model
supplies the statement, the draft estimand and the confounders; the guards below refuse what the
cards or the dictionary do not back."""

from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable, Sequence
from typing import Any, Literal

from logos_contract import InteractionMode
from logos_contract.actions import ActionGroup, ActionType
from logos_contract.artifacts.evidence import claim_key, pair_key
from logos_contract.artifacts.hypothesis import Construct, HypothesisVariables
from logos_contract.handoff import (
    ContributionType,
    HypothesisBasis,
    HypothesisDifference,
    MapLabel,
    PriorSupport,
    PriorSupportFacts,
)
from logos_contract.handoff_dataset import Timeline
from logos_contract.handoff_decisions import RoleParts, missing_parts
from logos_contract.words import CLAIM_TYPE_WORDS, DIRECTION_WORDS
from logos_engine import Finish, Tool, run_call
from logos_engine.agent import Trace
from logos_engine.ask_text import agent_text_problems, citable_ids, show_marks
from logos_engine.context import RunContext
from logos_engine.harness import (
    VISUALS_HELP,
    Actor,
    CheckResult,
    HarnessTool,
    VisualChoice,
    Workspace,
    answer_ref,
    answered_by,
    current_workspace,
    keep_visuals,
    review_failure_lines,
)
from logos_engine.harness import requests as asked
from logos_engine.harness.actions import MAX_REFUSALS
from logos_engine.i18n import add_templates
from logos_engine.quotes import MIN_QUOTE_WORDS, normalise_quote
from pydantic import BaseModel, Field
from pydantic.json_schema import SkipJsonSchema

from logos_hypothesis import (
    column_logic,
    coverage,
    earlier,
    exposure_listing,
    gaps,
    ledger,
    live_events,
    question_pin,
    snapshot_view,
    time_order,
)
from logos_hypothesis.evidence import brief, rivals
from logos_hypothesis.evidence.claim_support import (
    all_refuted,
    cited_effects,
    claim_of,
    judge_cited,
    support_summary,
    supported_effects,
)
from logos_hypothesis.evidence.concept import CONCEPT_MATCH
from logos_hypothesis.evidence.evidence_map import (
    cell_for_columns,
    contribution_type,
    indirect_card_ids,
    not_read,
    prediction_is_shared,
    prior_effect_range,
    set_aside_cards,
    size_exclusions,
)
from logos_hypothesis.evidence.models import GapType, MapCell, Protocol
from logos_hypothesis.evidence.protocol import cells_to_search
from logos_hypothesis.falsification import falsification, sesoi_suggestion
from logos_hypothesis.framing import RULE, frame, nonce_for
from logos_hypothesis.literature.models import LiteraturePort, make_paper_id

PROPOSE = ActionType(name="hypothesis.propose", group=ActionGroup.object_drafting)
CHECK_PRIOR_ART = ActionType(name="hypothesis.check_prior_art", group=ActionGroup.read_compute)
DICTIONARY_COLUMNS = ActionType(
    name="hypothesis.dictionary_columns", group=ActionGroup.read_compute
)
JUDGE_PRIOR_SUPPORT = ActionType(
    name="hypothesis.judge_prior_support", group=ActionGroup.object_drafting
)
#: The agent's judgement of the prior work of each hypothesis: ``{id: {judgement, reason,
#: card_ids}}``. The map label ``supported_prior`` is set only by a judgement of ``supported``.
PRIOR_SUPPORT = "prior_support"
#: The versions a hypothesis had before the agent revised it, with what changed it.
HISTORY = "hypothesis_history"
SELECT_SET = "hypothesis.select_set"
SELECT_SET_TOOL = "select_set"
#: The origin of the claim the student stated before the review. No step drops it.
STUDENT = "student"
#: The origin of a hypothesis code wrote from a scan of the exploration rows.
DATA = "data"
#: The log of every read of the exploration rows, one entry per scan.
EXPLORATION_SCANS = "exploration_scans"
#: The origin of a claim the review proposed and the researcher then approved: the idea is the
#: agent's, the approval is the researcher's and is kept in ``approved_by``.
PROPOSED = "model"


def researcher_claim(h: dict[str, Any]) -> bool:
    """Whether ``h`` is a claim the researcher decided to test: one they stated, or one the review
    proposed and they approved. No step drops it."""
    return h.get("origin") == STUDENT or (
        h.get("origin") == PROPOSED and h.get("approved_by") == "researcher"
    )


def stated_by_student(h: dict[str, Any]) -> bool:
    """Whether the idea of ``h`` is the student's own words, not a proposal they approved."""
    return h.get("origin") == STUDENT


def _written_by_code(h: dict[str, Any]) -> bool:
    """A hypothesis code writes and keeps: a check it fails is a known gap."""
    return researcher_claim(h) or h.get("origin") == DATA


MIN_SET = 2
#: The labels that come from the cards of the cell; the others come from the search.
_FROM_CARDS = {
    ContributionType.replication,
    ContributionType.extension,
    ContributionType.conflict_resolution,
}
_SHOWN_PROBLEMS = 6
_PRIOR_ART_PAPERS = 8

PRIOR_ART_SYSTEM = f"""\
You check one hypothesis for prior art. The task gives the hypothesis, its exposure and outcome,
the review population and some papers with their abstracts. Decide whether one of the papers
already tests the same exposure and outcome in the same population.

Rules, all checked by code:
- Answer by calling finish with paper_id and quote.
- paper_id is the id of one paper of the task, or null when no paper tests the same exposure and
  outcome in the same population. Then quote is null.
- quote is a passage of at least four words, copied word for word from that paper's abstract, that
  shows it tests the same exposure and outcome in the same population.

{RULE}"""


class Confounder(BaseModel):
    name: str = Field(description="A short name of the third variable, a few words.")
    #: The cards that report this confounder for the cell.
    card_ids: list[str] = Field(default_factory=list)
    column: str | None = Field(
        default=None,
        description="A column of the dataset dictionary outside the claim whose role is covariate "
        "or other, that measures this confounder, when no card of the cell reports it.",
    )
    parts: RoleParts | None = Field(
        default=None,
        description="What it is to the pair, in its parts, each with one sentence and the ref it "
        "is known from or none when you assume it: can the exposure change it, can the outcome "
        "change it, can it change the exposure, can it change the outcome, and when is it fixed "
        "relative to the exposure. Code derives the role from the parts (a common cause changes "
        "both and is changed by neither; a mediator is changed by the exposure and changes the "
        "outcome; a collider is changed by both). cannot_tell is a valid answer. A role without "
        "its parts is refused.",
    )


class Estimand(BaseModel):
    population: str = Field(
        description="The people the question's map names (its requirement and levels), in the "
        "question's words, never a wider group. When the claim will speak for other rows (the row "
        "is not confirmed, or names no level, so the design runs every row), say so and why."
    )
    exposure_contrast: str
    outcome: str
    summary_measure: str


class ProposeArgs(BaseModel):
    statement: str = Field(
        description="The claim in one or two plain sentences: what is tested and the expected "
        "direction. No analysis steps, data audits or split plans; the estimand and the "
        "falsification hold those."
    )
    claim_type: Literal["association", "causal"]
    question_kind: Literal["describe", "compare", "associate", "effect"] | None = Field(
        default=None,
        description="What the researcher's question asks, read from its words: describe (how "
        "large a quantity is, or how groups' levels look, with no effect asked), compare (do "
        "named groups differ, with no cause asked), associate (do the exposure and the outcome "
        "go together), effect (does the exposure change the outcome). It decides what the "
        "finding states; the researcher can change it. A describe or compare question takes "
        "claim_type association.",
    )
    kind_reason: str = Field(
        default="",
        description="Why the question is that kind, in one sentence citing its words; for "
        "effect, also how the exposure was assigned, as the documents say it.",
    )
    assignment_refs: list[str] = Field(
        default_factory=list,
        description="For an effect question: the passages (passage:...) of the documents that "
        "state the exposure was assigned at random, by a lottery, a random draw or a coin flip, "
        "so nobody and nothing chose who got it. Leave empty when people chose, staff chose, or "
        "no document says how it was assigned. Give assignment_quote with them.",
    )
    assignment_quote: str = Field(
        default="",
        description="For an effect question: the words of one cited passage, copied exactly, "
        "that say the exposure was assigned at random. Code looks for them in the passage; a "
        "quote it does not find leaves the assignment proposed, which identifies nothing until "
        "the researcher confirms it.",
    )
    # basis data is written by code when the proposal names a candidate of the scan (scan_rank),
    # so a tool call cannot claim it any other way
    basis: Literal[HypothesisBasis.gap, HypothesisBasis.question, HypothesisBasis.theory] = Field(
        default=HypothesisBasis.gap,
        description="gap: the cell is a gap the researcher chose, and the hypothesis cites at "
        "least one card of that cell. question: an exposure or "
        "outcome column is one the question or the researcher named. theory: a mechanism. Only "
        "gap must sit on a chosen gap.",
    )
    mechanism: str = Field(
        default="",
        description="For basis theory: one sentence on how the exposure would change the outcome.",
    )
    exposure: str = Field(
        description="Key of an exposure concept of the protocol (a map cell); a hypothesis with "
        "basis question or theory may name a pair that is not a cell."
    )
    outcome: str = Field(
        description="Key of an outcome concept of the protocol (a map cell); a hypothesis with "
        "basis question or theory may name a pair that is not a cell."
    )
    card_ids: list[str] = Field(default_factory=list, description="Cards of that cell it rests on.")
    variables: HypothesisVariables = Field(
        description="Dataset columns for the exposure and the outcome, and in covariates the "
        "columns the claim adjusts for or holds fixed. Use stratifiers for columns that define "
        "subgroups whose effects the claim compares or estimates separately. Both go to the design "
        "stage as part of the claim."
    )
    draft_estimand: Estimand
    prediction: Literal["> 0", "< 0", "!= 0", "≈ 0"]
    direction_reason: str = Field(
        default="",
        description="Why the prediction points this way, in one sentence: the cards, the "
        "mechanism or what the question states.",
    )
    confounders: list[Confounder] = Field(
        default_factory=list,
        description="Each third variable you can argue for the pair from the cards or a column, "
        "each with its parts. None is required; name only one whose parts you can state.",
    )
    constructs: list[Construct] = Field(default_factory=list)
    changed_because: str = Field(
        default="",
        description="When this proposal revises your own hypothesis on the same columns: what "
        "changed it (a round's finding, a card, a rival), in one or two sentences. The earlier "
        "version stays in the object hypothesis_history with this reason.",
    )
    request_id: str = Field(
        default="",
        description="The id of the researcher's open request that asks for this hypothesis. The "
        "hypothesis is then stored as theirs, the request is closed, and their words stay "
        "quoted as its source (draft_estimand.student_quote). You still write the statement, "
        "the columns and the prediction.",
    )
    difference: HypothesisDifference | None = Field(
        default=None,
        description="Only for a second hypothesis on columns another hypothesis already uses: "
        "from_id is that hypothesis, kind is how they differ (direction, mechanism, population "
        "or form of the relation) and reason says it. Leave it out otherwise; proposing again "
        "on the columns without it revises your own hypothesis.",
    )
    scan_rank: int | None = Field(
        default=None,
        ge=1,
        description="The rank of a candidate of the object exploration_scans, when this "
        "hypothesis tests that pair: its exposure and outcome columns are exactly the pair of "
        "that rank. Code then gives it basis data and origin data, with a trace to the scan; "
        "leave it out for any other hypothesis.",
    )


class PriorArtArgs(BaseModel):
    hypothesis_id: str


class SupportArgs(BaseModel):
    hypothesis_id: str
    judgement: Literal["supported", "mixed", "unsupported"] = Field(
        description="Whether the earlier studies of the hypothesis's columns support it, judged "
        "from their quality, their relevance to this population and the consistency of their "
        "findings, not from their count."
    )
    reason: str = Field(
        min_length=10,
        description="Why, in one or two sentences, naming what in the cards makes the studies "
        "strong or weak for this claim. Say how many studies are of another population and how "
        "sure the studies make us (the facts the tool returns); when you judge supported on "
        "studies of another population or of very low certainty, say why that still holds.",
    )
    card_ids: list[str] = Field(
        default_factory=list,
        description="The cards the judgement rests on, each a stored card, from any cell: a "
        "study of another pair or population that bears on this claim is cited like any other. "
        "Leave it empty when the review found no study that bears on the claim: the "
        "hypothesis is then recorded with no prior study found and your reason.",
    )


class Dropped(BaseModel):
    id: str
    reason: str = Field(description="Why this hypothesis is left out, in one short plain sentence.")


class NotStudied(BaseModel):
    target: str | list[str] = Field(
        description="A cell as 'exposure label x outcome label', or a dataset column; a list "
        "names many targets that share the reason."
    )
    reason: str = Field(description="Why the review does not study it, in one short sentence.")


#: The length the agent is asked to keep its own words at the selection gate to.
EXPLANATION_MAX = 400
#: The length past which the words are sent back: the question shows them whole, so a text a
#: little over the asked length is kept and only one far over it costs another turn.
EXPLANATION_REFUSED_OVER = 2 * EXPLANATION_MAX


def _question_now() -> str:
    try:
        return question_pin.held_question(current_workspace())
    except RuntimeError:  # built outside a run
        return ""


class SelectArgs(BaseModel):
    ids: list[str]
    primary: str
    #: The question the run held when the call was made, set by code and kept in the call that waits
    #: for the researcher: an answer approves the set under that question only.
    asked_under: SkipJsonSchema[str] = Field(default_factory=_question_now)
    explanation: str = Field(
        default="",
        description="What you propose and why, in your own words and in the researcher's "
        f"language, in at most {EXPLANATION_MAX} characters: why this set and this primary, how "
        "the earlier studies bear on each claim (their population and certainty included), what "
        "you left out and what stays open. It is the first thing the researcher reads. Put no "
        "number in it unless it is a value already in the workspace or sits in {{ref:name}}, "
        "in a sentence with {{cite:id}} of a card or record of the run, or inside "
        "{{knowledge:words}} for a fact from general knowledge.",
    )
    dropped: list[Dropped] = Field(
        default_factory=list,
        description="Every proposed hypothesis you do not select, each with a short reason.",
    )
    not_studied: list[NotStudied] = Field(
        default_factory=list,
        description="Every testable target with no hypothesis (a protocol cell, or a dataset "
        "column that is in no concept), each with a short reason.",
    )
    visuals: list[VisualChoice] = Field(
        default_factory=list,
        max_length=12,
        description=f"{VISUALS_HELP} Ids: search_plot, search_coverage, prisma_flow, exclusions, "
        "literature_cards, evidence_map, map_cells, syntheses, synthesis, gap_anatomy, "
        "hypotheses, rivals; a second figure of a kind ends in .2.",
    )


class _PriorArtAnswer(BaseModel):
    paper_id: str | None = None
    quote: str | None = None


# -- the stored hypotheses ----------------------------------------------------------------------


def _hypotheses(ws: Workspace) -> list[dict[str, Any]]:
    return ws.get("hypotheses") or []


def _cell(ws: Workspace, exposure: str, outcome: str) -> MapCell | None:
    cells = (ws.get("evidence_map") or {}).get("cells") or []
    found = next((c for c in cells if c["exposure"] == exposure and c["outcome"] == outcome), None)
    return MapCell.model_validate(found) if found else None


def map_label(ws: Workspace, h: dict[str, Any]) -> MapLabel | None:
    """Where the hypothesis sits on the evidence map, from its cell: no cell, a cell with no study,
    or a cell with studies. For a cell with studies the agent's judgement of them decides:
    ``supported`` gives ``supported_prior`` and any other judgement gives ``contested``, unless the
    cell holds no study: then nothing disagrees and the label is ``no_prior``. Without a
    judgement, studies that disagree or do not share the prediction give ``contested``, and
    studies that agree give no label: a count never says the prior work supports the claim. A
    label only."""
    judged = (ws.get(PRIOR_SUPPORT) or {}).get(h["id"])
    if judged and judged.get("judgement"):
        # the agent's judgement of the cards it cites stands wherever they sit on the map
        if judged["judgement"] == "supported":
            return MapLabel.supported_prior
        held = _cell(ws, h["exposure"], h["outcome"])
        # a cell with no study has none that disagree: the judgement is of related cards only
        return (
            MapLabel.no_prior if held is not None and not held.study_count else MapLabel.contested
        )
    cell = _cell(ws, h["exposure"], h["outcome"])
    if cell is None:
        return MapLabel.unmapped
    cell = cell_for_columns(cell, h.get("variables"))
    if not cell.study_count:
        return MapLabel.no_prior
    if GapType.conflicting in cell.gaps or not prediction_is_shared(cell, h.get("prediction")):
        return MapLabel.contested
    return None


def prior_support_facts(ws: Workspace, h: dict[str, Any]) -> PriorSupportFacts | None:
    """What the cards of the hypothesis's cell show, counted from the map and the appraisals;
    ``None`` when the pair is not a cell of the map."""
    cell = _cell(ws, h["exposure"], h["outcome"])
    if cell is None:
        # off the map: no study is counted for it, and a judgement of cards still has facts beside
        return PriorSupportFacts(studies=0) if (ws.get(PRIOR_SUPPORT) or {}).get(h["id"]) else None
    cell = cell_for_columns(cell, h.get("variables"))
    appraised = [a for a in ws.get("appraisals") or [] if a["card_id"] in cell.card_ids]
    clear = [d for d in ("positive", "negative", "null") if cell.directions.get(d)]
    return PriorSupportFacts(
        studies=cell.study_count,
        certainty=cell.certainty,
        population_match=sum(1 for a in appraised if a["population_match"]),
        population_differs=sum(1 for a in appraised if not a["population_match"]),
        directions=dict(cell.directions),
        directions_disagree=len(clear) > 1 or GapType.conflicting in cell.gaps,
        card_ids=list(cell.card_ids),
        related_card_ids=list(cell.related_card_ids),
    )


def prior_support(ws: Workspace, h: dict[str, Any]) -> PriorSupport | None:
    """The facts of the prior work of ``h`` with the agent's judgement of them, when it made one."""
    facts = prior_support_facts(ws, h)
    if facts is None:
        return None
    said = (ws.get(PRIOR_SUPPORT) or {}).get(h["id"]) or {}
    return PriorSupport(
        facts=facts,
        judgement=said.get("judgement"),
        reason=said.get("reason", ""),
        cited_card_ids=list(said.get("card_ids") or []),
    )


def falling_is_good(ws: Workspace, h: dict[str, Any]) -> bool:
    """Whether the cell of the hypothesis calls a fall of its outcome good; False off the map."""
    cell = _cell(ws, h["exposure"], h["outcome"])
    return cell is not None and cell.falling_is_good


def direction_unclear(ws: Workspace, h: dict[str, Any]) -> bool:
    """Whether the cell of the hypothesis has no agreed good side for its outcome."""
    cell = _cell(ws, h["exposure"], h["outcome"])
    return cell is not None and cell.direction_unclear


def _names(text: str, column: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(column)}(?!\w)", text) is not None


def question_columns(ws: Workspace) -> dict[str, set[str]]:
    """The columns the question map of the snapshot names as an exposure and as an outcome (the
    outcome the researcher defined in the dataset stage among them). A table with no map, the
    open case, has the columns the pinned question cites: the pair of a gap, or the variables of a
    question of the dataset brief (which name no side, so they stand on both)."""
    found: dict[str, set[str]] = {"exposure": set(), "outcome": set()}
    for row in (ws.get("snapshot") or {}).get("question_map") or []:
        if row.get("kind") in found and row.get("column"):
            found[str(row["kind"])].add(str(row["column"]))
    if any(found.values()):
        return found
    refs = (ws.get(question_pin.OBJECT) or {}).get("refs") or []
    ranked = {g["id"]: g for g in (ws.get(gaps.CANDIDATES) or {}).get("ranked") or []}
    briefed = {q["id"]: q for q in (ws.get("question") or {}).get("dataset_candidates") or []}
    for ref in refs:
        kind, _, name = str(ref).partition(":")
        if kind == "gap" and name in ranked:
            for side, key in (("exposure", "exposure_column"), ("outcome", "outcome_column")):
                if ranked[name].get(key):
                    found[side].add(str(ranked[name][key]))
        elif kind == "dataset_question" and name in briefed:
            for column in briefed[name].get("variables") or []:
                found["exposure"].add(str(column))
                found["outcome"].add(str(column))
    return found


def trace_problems(h: dict[str, Any], ws: Workspace) -> list[str]:
    """Why the exploration trace of a hypothesis does not hold. Basis data, origin data and a trace
    come together, and the trace names an answered scan of the log, the digest of that read, and a
    pair of that scan, on the hypothesis's own columns, that cleared the false discovery rate."""
    trace = h.get("exploration")
    is_data = h.get("basis") == HypothesisBasis.data.value
    if not is_data and trace is None and h.get("origin") != DATA:
        return []
    if not is_data or trace is None or h.get("origin") != DATA:
        return [f"{h['id']}: basis data, origin data and an exploration trace come together"]
    scan = next(
        (
            s
            for s in ws.get(EXPLORATION_SCANS) or []
            if s["scan_id"] == trace["scan_id"] and s["status"] == "answered"
        ),
        None,
    )
    if scan is None:
        return [f"{h['id']}: its exploration trace names no answered scan of the log"]
    test = next((t for t in scan["tests"] if t["rank"] == trace["rank"]), None)
    keys = ("op", "args_digest", "part", "rows", "pairs_tested")
    variables = h["variables"]
    if (
        any(trace[k] != scan[k] for k in keys)
        or test is None
        or variables["exposure"] != [test["exposure"]]
        or variables["outcome"] != [test["outcome"]]
        or test["q_value"] > scan["level"]
    ):
        return [f"{h['id']}: its exploration trace does not match the scan it names"]
    return []


def basis_problems(h: dict[str, Any], ws: Workspace) -> list[str]:
    """Why the basis of a hypothesis does not hold. gap: at least one stored card, unless the
    researcher added it. question: an exposure column the question names as an exposure, an outcome
    column it names as an outcome (the pinned question's, with no map), or a column the researcher
    typed about the selection. theory: a
    mechanism."""
    variables = h["variables"]
    if h.get("basis") == HypothesisBasis.gap and not h["card_ids"] and h.get("origin") != "user":
        return [
            "basis gap rests on at least one evidence card; cite a stored card, or use basis "
            "theory or question when no card grounds the proposal"
        ]
    if h.get("basis") == HypothesisBasis.question:
        named = question_columns(ws)
        words = ws.researcher_words(SELECT_SET)
        columns = (*variables["exposure"], *variables["outcome"])
        reads = [
            *(c for c in variables["exposure"] if c in named["exposure"]),
            *(c for c in variables["outcome"] if c in named["outcome"]),
            *(c for c in columns if any(_names(w, c) for w in words)),
        ]
        if not reads:
            return [
                "basis question needs an exposure or outcome column that the question names; it "
                f"names the exposures {sorted(named['exposure'])} and the outcomes "
                f"{sorted(named['outcome'])}"
            ]
    if h.get("basis") == HypothesisBasis.theory and not str(h.get("mechanism") or "").strip():
        return [
            "basis theory needs a mechanism: one sentence on how the exposure would change the "
            "outcome"
        ]
    return []


def _pair(h: dict[str, Any]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The columns of a claim, which every floor counts (its concepts when it names none): a
    concept groups several columns, and two columns of one concept are two claims."""
    return (
        tuple(sorted(h["variables"]["exposure"])) or (h["exposure"],),
        tuple(sorted(h["variables"]["outcome"])) or (h["outcome"],),
    )


def student_ids(ws: Workspace) -> list[str]:
    """The ids of the claims the researcher decided to test: stated by them, or proposed by the
    review and approved by them."""
    return [h["id"] for h in _hypotheses(ws) if researcher_claim(h)]


def unread_ids(ws: Workspace) -> list[str]:
    """The ids of the student's claims that name their columns and whose question has no kind in
    force: nobody has yet read what the question asks."""
    return [
        h["id"]
        for h in _hypotheses(ws)
        if researcher_claim(h)
        and (h.get("variables") or {}).get("exposure")
        and not ledger.has_kind(ws, h["id"])
    ]


def with_student(ws: Workspace, ids: list[str]) -> list[str]:
    """``ids`` with each claim of the student in front when it is missing: the claim is selected
    before the agent chooses."""
    return [*(i for i in student_ids(ws) if i not in ids), *ids]


def _distinct_key(h: dict[str, Any]) -> str:
    """What makes two hypotheses one claim: their columns, unless one states how it differs from
    another on the same columns. A hypothesis stored before the columns had a key has only its
    claim key."""
    return (h.get("pair_key") or h["claim_key"]) + ("#" + h["id"] if h.get("difference") else "")


def with_pairs(
    ws: Workspace, ids: list[str], dropped: list[dict[str, Any]]
) -> tuple[list[str], list[dict[str, Any]], list[dict[str, str]]]:
    """``ids`` completed by code for each outcome the researcher approved that no id reads: the
    first proposed hypothesis that reads it. Code adds no hypothesis to reach a count: the agent
    leaves a pair out with a reason and the researcher approves. When the researcher refused a
    selection with words, those words rule and ``ids`` stand as given. Returns the ids,
    the ``dropped`` entries of hypotheses still left out, and the agent's reasons for each
    hypothesis code added: advice the researcher reads, not a drop."""
    if ws.researcher_words(SELECT_SET):
        return ids, dropped, []
    found = _hypotheses(ws)
    by_id = {h["id"]: h for h in found}
    chosen = [i for i in ids if i in by_id]
    added: list[str] = []
    for need in unread_outcomes(ws, chosen):
        reader = next((h["id"] for h in found if any(_reads(h, c) for c in need["columns"])), None)
        if reader is not None and reader not in chosen and reader not in added:
            added.append(reader)
    reasons = {str(d.get("id")): str(d.get("reason") or "") for d in dropped}
    left = [d for d in dropped if str(d.get("id")) not in added]
    advice = [{"id": i, "reason": reasons[i]} for i in added if reasons.get(i)]
    return [*ids, *added], left, advice


def known_gaps(ws: Workspace) -> None:
    """Write on each claim of the student and each hypothesis from the exploration rows the checks
    it fails. Such a hypothesis is kept; the failed checks stay on its record, in the question and
    in the gaps of the stage."""
    found = _hypotheses(ws)
    if not any(_written_by_code(h) for h in found):
        return
    updated = [
        {**h, "known_gaps": hypothesis_problems(h, ws)} if _written_by_code(h) else h for h in found
    ]
    if updated != found:
        ws.put("hypotheses", updated, Actor.code)


def _offered_pairs(ws: Workspace) -> int:
    """How many pairs of columns a proposal can add, among the gaps the researcher chose when they
    chose some: every column pair of a testable cell that the guards would not refuse. A cell
    whose concepts list no column (a run without a dataset) offers one."""
    cells = (ws.get("evidence_map") or {}).get("cells") or []
    chosen = gaps.chosen_cells(ws)
    raw, snapshot = ws.get("protocol"), ws.get("snapshot")
    protocol = Protocol.model_validate(raw) if raw else None
    columns = {c.key: c.columns for c in (*protocol.exposures, *protocol.outcomes)} if raw else {}
    offered = 0
    for c in cells:
        if c.get("testable") is False or (
            chosen is not None and (c["exposure"], c["outcome"]) not in chosen
        ):
            continue
        pairs = [
            (e, o) for e in columns.get(c["exposure"], []) for o in columns.get(c["outcome"], [])
        ]
        offered += sum(not _pair_refusals(p, snapshot) for p in pairs) if pairs else 1
    return offered


def _min_set(ws: Workspace) -> int:
    """The least number of hypotheses: ``MIN_SET``, capped by the pairs the chosen cells offer
    (one claim per pair), and never below one."""
    return max(1, min(MIN_SET, _offered_pairs(ws)))


def outcome_gaps(ws: Workspace) -> list[str]:
    """A kept selection that reads none of an outcome of the question is a known risk."""
    selected = ws.get("selected_set")
    if selected is None:
        return []
    one = len(outcome_needs(ws)) == 1
    return [
        f"none of the selected hypotheses reads {_named(need)}, "
        f"{_whose(need, one, 'the researcher approved in the dataset stage')}"
        for need in unread_outcomes(ws, selected["ids"])
    ]


def risk_gaps(ws: Workspace) -> list[str]:
    """The column-logic risks of the selected hypotheses, kept because the researcher accepted the
    selection with them."""
    selected = ws.get("selected_set")
    if selected is None:
        return []
    return [
        f"{h['id']}: {risk}"
        for h in _hypotheses(ws)
        if h["id"] in selected["ids"]
        for risk in h.get("risks") or []
    ]


def student_gaps(ws: Workspace) -> list[str]:
    """The checks a claim of the student fails. The claim stays in the set; the checks are known
    gaps, and a claim with no supporting card has no confounder to name, so it always shows one."""
    selected = ws.get("selected_set")
    if selected is None:
        return []
    words = {
        "stated": "the claim you stated is kept although it fails this check",
        "approved": "the claim you approved is kept although it fails this check",
        DATA: "the hypothesis from the exploration rows is kept although it fails this check",
    }
    return [
        f"{h['id']}: {words[_how(h) if researcher_claim(h) else h['origin']]}: {problem}"
        for h in _hypotheses(ws)
        if _written_by_code(h) and h["id"] in selected["ids"]
        for problem in hypothesis_problems(h, ws)
    ]


def handover_selection(ws: Workspace) -> dict[str, Any] | None:
    """The selection the stage hands over when no valid one exists: the stored ids that exist (all
    hypotheses when none is stored or none exists), the claims of the student first and always
    in, completed like a selection (``with_pairs``), one hypothesis per claim key. The primary
    is the student's claim, else the stored primary when it is in the set, else the first.
    ``None`` when there is no hypothesis a selection may hold."""
    by_id = {h["id"]: h for h in _hypotheses(ws)}
    if not by_id:
        return None
    stored = ws.get("selected_set") or {}
    wanted = list(dict.fromkeys(i for i in stored.get("ids") or [] if i in by_id)) or list(by_id)
    ids: list[str] = []
    keys: set[str] = set()
    wanted, _, _ = with_pairs(ws, with_student(ws, wanted), [])
    for i in wanted:
        if _distinct_key(by_id[i]) not in keys:
            keys.add(_distinct_key(by_id[i]))
            ids.append(i)
    held = student_ids(ws)
    if held:
        primary = held[0]
    else:
        primary = stored.get("primary") if stored.get("primary") in ids else ids[0]
    # every target without a hypothesis is named with its reason, as a valid selection names it
    entries = _with_not_proposed(ws, list(stored.get("not_studied") or []), ids)
    left_out, _ = coverage.resolve(ws, entries, ids)
    return {**stored, "ids": ids, "primary": primary, "not_studied": left_out}


def handover_gaps(ws: Workspace) -> list[str]:
    """Every check the selection fails when the stage hands over its best set instead."""
    if not _hypotheses(ws) or (check := check_selected_set(ws)).ok:
        return []
    return [f"the hypothesis set was handed over without a valid selection: {check.reason}"]


def selection_gaps(ws: Workspace) -> list[str]:
    return (
        handover_gaps(ws)
        + hypotheses_gaps(ws)
        + outcome_gaps(ws)
        + risk_gaps(ws)
        + student_gaps(ws)
    )


def _after_outcome(
    h: dict[str, Any], dictionary: dict[str, dict[str, Any]], timeline: Timeline
) -> list[str]:
    """A column a confirmed order on the timeline puts after the outcome is never a covariate."""
    outcome = h["variables"]["outcome"]
    if after := [c for c in h["variables"]["covariates"] if timeline.after_any(c, outcome)]:
        return [
            f"these columns are measured after the outcome, so they cannot be covariates: {after}"
        ]
    return []


def _column_refusals(variables: dict[str, list[str]], snapshot: dict[str, Any]) -> list[str]:
    """Why the columns of a claim cannot stand, from the dictionary, the timeline and the near
    copies of the snapshot."""
    dictionary = snapshot_view.dictionary(snapshot)
    problems = column_logic.refusals(variables, dictionary, Timeline.of_snapshot(snapshot))
    problems += column_logic.table_refusals(variables, dictionary)
    copies = snapshot_view.near_copies(snapshot, variables["outcome"])
    if near := [f"{c} and {copies[c]}" for c in variables["exposure"] if c in copies]:
        problems.append(
            "these exposure and outcome columns move almost together, so one may be derived "
            f"from the other and the table cannot test the claim: {near}"
        )
    return problems


def _pair_refusals(pair: tuple[str, str], snapshot: dict[str, Any] | None) -> list[str]:
    """Why code would refuse one pair of columns; nothing without a dataset."""
    if snapshot is None:
        return []
    variables = {"exposure": [pair[0]], "outcome": [pair[1]], "covariates": []}
    return _column_refusals(variables, snapshot)


def _confounder_problems(
    confounder: dict[str, Any],
    h: dict[str, Any],
    cards: set[str],
    dictionary: dict[str, dict[str, Any]],
) -> list[str]:
    """Check references to cards and columns that a confounder names."""
    name, cited, column = confounder["name"], confounder["card_ids"], confounder.get("column")
    if missing := [i for i in cited if i not in cards]:
        return [f"confounder {name!r} must cite existing cards; not found: {missing}"]
    if column and not rivals.adjustable(column, h, dictionary):
        return [
            f"confounder {name!r} names {column!r}, which is not a covariate of this claim: name a "
            "column of the dictionary outside the claim whose role is covariate or other"
        ]
    if not cited and not column:
        return [
            f"confounder {name!r} must cite existing cards or name a column of the "
            "dictionary outside the claim whose role is covariate or other"
        ]
    return []


def parts_problems(
    ws: Workspace, confounders: list[Confounder], pair: Sequence[str] = ()
) -> list[str]:
    """Why the role of a third column the agent names is not argued in its parts: a column whose
    role comes without its parts, or a part known from a source the stage never read or from a
    passage that speaks of neither the column nor the ``pair``. What the parts say is the
    agent's: this checks the shape of the argument, never its content. A confounder only cards
    name, with no column, needs no parts."""
    problems = []
    after = ledger.after_exposure(ws)
    for c in confounders:
        if c.column in after:
            problems.append(
                f"confounder {c.name!r} names {c.column!r}, which you placed after the "
                f"exposure: it is a {ledger.MEDIATOR_NOT_ADJUSTED}, so it is no confounder"
            )
            continue
        if c.parts is None and c.column is None:
            continue
        if c.parts is None:
            missing = ", ".join(missing_parts(None))
            problems.append(
                f"confounder {c.name!r} gives its role as a bare word: state its parts ({missing})"
            )
            continue
        problems += [
            f"confounder {c.name!r}: {why}"
            for why in ledger.source_problems(ws, c.parts, [c.column or "", *pair])
        ]
    return problems


def _outside_concept(h: dict[str, Any], ws: Workspace) -> list[str]:
    """A known concept key carries a measurement mapping used by numeric literature priors."""
    raw = ws.get("protocol")
    if not raw:
        return []
    protocol = Protocol.model_validate(raw)
    concepts = {c.key: c for c in (*protocol.exposures, *protocol.outcomes)}
    problems: list[str] = []
    for side in ("exposure", "outcome"):
        concept = concepts.get(h[side])
        if concept and concept.columns:
            outside = sorted(set(h["variables"][side]) - set(concept.columns))
            if outside:
                problems.append(
                    f"{concept.key} is mapped to {concept.columns}, so its numeric evidence "
                    f"cannot be assigned to {outside}. Give your measurement its own concept "
                    "key or amend the protocol's measurement mapping."
                )
    return problems


def hypothesis_problems(h: dict[str, Any], ws: Workspace) -> list[str]:
    """Check a hypothesis's references, dataset variables and declared basis."""
    problems: list[str] = []
    cards = {c["card_id"] for c in ws.get("cards") or []}
    if missing := [i for i in h["card_ids"] if i not in cards]:
        problems.append(f"these cards are not stored: {missing}")
    if aside := [i for i in h["card_ids"] if i in set_aside_cards(ws)]:
        problems.append(
            f"the researcher set aside the findings of {aside} as not matching the paper; cite "
            "other cards or none"
        )
    snapshot = ws.get("snapshot")
    dictionary = snapshot_view.dictionary(snapshot) if snapshot is not None else {}
    if snapshot is not None:
        variables = h["variables"]
        named = {
            c
            for key in ("exposure", "outcome", "covariates", "stratifiers")
            for c in variables.get(key, [])
        }
        if unknown := sorted(named - set(dictionary)):
            problems.append(f"these variables are not in the dataset dictionary: {unknown}")
        problems += _after_outcome(h, dictionary, Timeline.of_snapshot(snapshot))
        problems += _column_refusals(variables, snapshot)
        problems += _outside_concept(h, ws)
        if not variables["exposure"] or not variables["outcome"]:
            problems.append("list the dataset columns of the exposure and of the outcome")
    for confounder in h["confounders"]:
        problems += _confounder_problems(confounder, h, cards, dictionary)
    empty = [k for k, v in h["draft_estimand"].items() if not str(v).strip()]
    if empty:
        problems.append(f"the draft estimand has empty fields: {empty}")
    return problems + basis_problems(h, ws)


def unanswered_gaps(ws: Workspace) -> list[str]:
    """The chosen gaps that no hypothesis sits on, as "exposure x outcome" (columns, or the keys
    of a cell that lists none). A column pair code would refuse on any hypothesis is not one: no
    proposal can fill it."""
    found = _hypotheses(ws)
    snapshot = ws.get("snapshot")
    missing: list[str] = []
    for cell in (ws.get(gaps.SELECTED) or {}).get("cells") or []:
        if "exposure_column" in cell:
            exposure, outcome = cell["exposure_column"], cell["outcome_column"]
            if _pair_refusals((exposure, outcome), snapshot):
                continue
            held = any(
                exposure in h["variables"]["exposure"] and outcome in h["variables"]["outcome"]
                for h in found
            )
        else:
            exposure, outcome = cell["exposure"], cell["outcome"]
            held = any((h["exposure"], h["outcome"]) == (exposure, outcome) for h in found)
        if not held:
            missing.append(f"{exposure} x {outcome}")
    return missing


def _own_problems(h: dict[str, Any], ws: Workspace) -> list[str]:
    """What is wrong with one hypothesis on its own; none for one code wrote and keeps, whose
    failed checks are known gaps."""
    if _written_by_code(h):
        return []
    return [f"{h['id']}: {p}" for p in hypothesis_problems(h, ws)]


def _shortfalls(ws: Workspace, found: list[dict[str, Any]]) -> list[str]:
    """What the set lacks beyond one hypothesis that states the question: fewer hypotheses than
    suggested, a chosen gap left without one, claims on the same columns, and the problems of
    each hypothesis on its own."""
    problems: list[str] = []
    if missing := unanswered_gaps(ws):
        problems.append(
            f"no hypothesis sits on the chosen gaps {', '.join(missing)}: propose one on each, "
            "with the basis the object candidate_pool lists for it (gap when its cell holds a "
            "card, question or theory when it holds none); when none can stand, call "
            "cannot_repair and say why, and the researcher sees it"
        )
    if len(found) < (least := _min_set(ws)):
        problems.append(f"{len(found)} hypotheses; propose at least {least}")
    keys = [_distinct_key(h) for h in found]
    if repeated := sorted({k for k in keys if keys.count(k) > 1}):
        problems.append(f"claims on the same columns are not distinct: {repeated}")
    for h in found:
        problems += _own_problems(h, ws)
    return problems


def check_hypotheses(ws: Workspace) -> CheckResult:
    """One hypothesis that states the question with no problem of its own, and no trace that
    does not match the log it cites: a hypothesis from the scan must name the scan it came from.
    Every other shortfall of the set (``_shortfalls``) is a limitation the hand-off states, and
    the agent may still mend it."""
    found = _hypotheses(ws)
    traces = [p for h in found for p in trace_problems(h, ws)]
    traces += [
        f"{i}: read the student's question and the documents, then record what it asks "
        "(read_student_claim)"
        for i in unread_ids(ws)
    ]
    stating = [h for h in found if not trace_problems(h, ws) and not _own_problems(h, ws)]
    if stating and not traces:
        return CheckResult(True)
    problems = [*traces, *_shortfalls(ws, found)]
    if not found:
        problems.insert(0, "0 hypotheses; propose one that states the question")
    elif not stating:
        problems.insert(0, "no hypothesis states the question without a problem of its own")
    more = len(problems) - _SHOWN_PROBLEMS
    shown = "; ".join(problems[:_SHOWN_PROBLEMS]) + (f"; and {more} more" if more > 0 else "")
    return CheckResult(False, shown)


def hypotheses_gaps(ws: Workspace) -> list[str]:
    """The shortfalls of a set that holds a hypothesis stating the question, each a limitation of
    the set handed over."""
    found = _hypotheses(ws)
    if not found or not check_hypotheses(ws).ok:
        return []
    return [f"limitation of the hypothesis set: {p}" for p in _shortfalls(ws, found)]


#: The claims whose column risks were already sent back once, as ``pair_key:kind``. It is kept in
#: the workspace because a guard sees no decision log.
RISKS_SENT_BACK = "risks_sent_back"


def hypotheses_view(ws: Workspace | None, hypotheses: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The stored hypotheses as a model reads them, each with its rivals once code wrote them. The
    risks are written for the researcher and can quote what the dataset stage counted; a model
    hears of one only when it is sent back."""
    records = (ws.get(rivals.RIVALS) if ws is not None else None) or {}
    return [
        {
            **{k: v for k, v in h.items() if k != "risks"},
            **({"rivals": records[h["id"]]["rivals"]} if h.get("id") in records else {}),
        }
        for h in hypotheses
    ]


#: What a proposal reads of an effect; the quote stays on the card.
_EFFECT_FIELDS = (
    "exposure_text",
    "outcome_text",
    "exposure_column",
    "kind",
    "direction",
    "measure",
    "value",
)


def selected_gaps_view(ws: Workspace, chosen: dict[str, Any]) -> dict[str, Any]:
    """The chosen gaps as a model reads them: for each cell the columns of its two concepts and the
    effects its cards report for the pair, so a proposal does not page through every card."""
    protocol = ws.get("protocol") or {}
    concepts = [*(protocol.get("exposures") or []), *(protocol.get("outcomes") or [])]
    columns = {c["key"]: c.get("columns") or [] for c in concepts}
    of_cell = {
        (c["exposure"], c["outcome"]): set(c.get("card_ids") or [])
        for c in (ws.get("evidence_map") or {}).get("cells") or []
    }

    def card_of(card: dict[str, Any], keys: tuple[str, str]) -> dict[str, Any]:
        effects = [e for e in card.get("effects") or [] if (e["exposure"], e["outcome"]) == keys]
        shown = [{k: e[k] for k in _EFFECT_FIELDS if k in e} for e in effects]
        return {"card_id": card["card_id"], "effects": shown}

    def cell_of(cell: dict[str, Any]) -> dict[str, Any]:
        keys = (cell["exposure"], cell["outcome"])
        members = of_cell.get(keys, set())
        return {
            **cell,
            "exposure_columns": columns.get(keys[0], []),
            "outcome_columns": columns.get(keys[1], []),
            "cards": [card_of(c, keys) for c in ws.get("cards") or [] if c["card_id"] in members],
        }

    return {**chosen, "cells": [cell_of(c) for c in chosen.get("cells") or []]}


def _column_risks(ws: Workspace, stored: dict[str, Any], user: bool) -> str | None:
    """Write the column risks of a hypothesis on it. The first time an agent proposes a claim with
    a risk the proposal is sent back with the reason; the same claim again is kept with the risk
    shown to the researcher. A claim above the ceiling of its pair proposed again is kept too: a
    selection may hold it, and the next stages hold its claim at the ceiling the dataset stage
    wrote, a description or an association. A hypothesis the researcher adds is never sent
    back."""
    snapshot = ws.get("snapshot")
    if snapshot is None:
        stored["risks"] = []
        return None
    variables, claim_type = stored["variables"], stored["claim_type"]
    of_columns = column_logic.risks(variables, snapshot_view.leaking(snapshot))
    found = of_columns + time_order.table_risks(variables, claim_type, snapshot)
    stored["risks"] = [text for _, text in found]
    told = of_columns + time_order.table_risks(variables, claim_type, snapshot, for_model=True)
    sent: list[str] = ws.get(RISKS_SENT_BACK) or []
    fresh = [
        (kind, text)
        for kind, text in told
        if kind not in time_order.SHOWN_ONLY and f"{_distinct_key(stored)}:{kind}" not in sent
    ]
    if user:
        return None
    if not fresh:
        return None
    ws.put(
        RISKS_SENT_BACK,
        [*sent, *(f"{_distinct_key(stored)}:{kind}" for kind, _ in fresh)],
        Actor.code,
    )
    again = (
        "propose the same claim again to keep it with its claim held at what the pair can carry"
        if any(kind == time_order.CEILING for kind, _ in fresh)
        else "propose the same claim again to keep it with this risk shown to the researcher"
    )
    return (
        "; ".join(text for _, text in fresh)
        + f". Propose a different exposure or outcome, or {again}"
    )


def _draft(
    ws: Workspace,
    args: ProposeArgs,
    actor: Actor,
    verdicts: list[dict[str, Any]] | str | None = None,
) -> dict[str, Any]:
    """The hypothesis as it would be stored, or ``{"error": ...}`` with the plain reason it is
    refused. ``verdicts`` are the judgments of the cited effects against the claim (a list), the
    reason there are none (a string), or None when no check ran."""
    quote = ""
    if args.request_id:
        request = next((r for r in asked.open_of(ws) if r["id"] == args.request_id), None)
        if request is None:
            return {"error": f"no open request {args.request_id}"}
        quote = request["quote"]  # the researcher asked for it; the claim is still the agent's
    trace: dict[str, Any] | None = None
    if args.scan_rank is not None:
        # a proposal on a candidate of the scan: its columns are checked against the log
        from logos_hypothesis.exploration import candidate_trace

        found = candidate_trace(ws, args.scan_rank, args.variables.exposure, args.variables.outcome)
        if isinstance(found, str):
            return {"error": found}
        trace = found
    basis = HypothesisBasis.data if trace is not None else args.basis
    if aside := [c for c in args.card_ids if c in set_aside_cards(ws)]:
        return {"error": f"the researcher set aside the findings of {aside}; cite other cards"}
    cell = _cell(ws, args.exposure, args.outcome)
    user = actor is Actor.user
    if (
        not user
        and basis == HypothesisBasis.gap
        and (refusal := gaps.outside_refusal(ws, args.exposure, args.outcome))
    ):
        return {"error": refusal}
    found = _hypotheses(ws)
    cards = ws.get("cards") or []
    effects = cited_effects(cards, list(args.card_ids), args.exposure, args.outcome)
    support = support_summary(effects, args.prediction, verdicts)
    # a pair off the map was never searched as a cell, so no search shows that it is a gap
    label = (
        contribution_type(cell_for_columns(cell, args.variables.model_dump(mode="json")))
        if cell is not None
        else ContributionType.search_limited
    )
    if all_refuted(support) and label in _FROM_CARDS:
        # Every cited effect is answered no, so the cards do not back this claim: the cell's
        # label would describe other claims of the same concept.
        label = ContributionType.search_limited
    concepts = ws.get(CONCEPT_MATCH)
    prior_range = prior_effect_range(
        cards,
        list(args.card_ids),
        args.exposure,
        args.outcome,
        supported_effects(support),
        list(args.variables.exposure),
        indirect_card_ids(ws.get("appraisals"), concepts),
        excluded=size_exclusions(concepts),
    )
    # In a brief, the size the field reports for the pair stands when the cited cards give none:
    # its cards join the evidence trail, so the design reads the cards the margin comes from.
    sized = None
    if prior_range is None:
        sized = prior_range = brief.size_range(
            ws, args.exposure, args.outcome, list(args.variables.exposure) or None
        )
    sesoi = sesoi_suggestion(prior_range)
    stored: dict[str, Any] = {
        "id": f"H{len(found) + 1}",
        "origin": "user"
        if user
        else (DATA if trace is not None else ("literature" if args.card_ids else "model")),
        "statement": args.statement,
        "claim_type": args.claim_type,
        **({"requested_by": args.request_id} if args.request_id else {}),
        **(
            {
                "question_kind": args.question_kind,
                "kind_reason": args.kind_reason.strip(),
                "assignment_refs": list(args.assignment_refs),
                "assignment_quote": args.assignment_quote.strip(),
            }
            if args.question_kind
            else {}
        ),
        "basis": basis.value,
        **({"mechanism": mechanism} if (mechanism := args.mechanism.strip()) else {}),
        "exposure": args.exposure,
        "outcome": args.outcome,
        "card_ids": list(args.card_ids),
        "variables": args.variables.model_dump(mode="json"),
        "draft_estimand": {
            **args.draft_estimand.model_dump(mode="json"),
            # what the student asked for, kept as typed
            **({"student_quote": quote} if quote else {}),
        },
        "prediction": args.prediction,
        "direction_reason": args.direction_reason.strip(),
        "falsify": falsification(
            args.prediction,
            args.variables.exposure or [args.exposure],
            args.variables.outcome or [args.outcome],
            sesoi,
            causal=args.claim_type == "causal",
        ),
        "confounders": [
            {
                **c.model_dump(mode="json", exclude_none=True),
                "source": "cards" if c.card_ids else "dictionary",
            }
            for c in args.confounders
        ],
        "constructs": [c.model_dump(mode="json") for c in args.constructs],
        "contribution_type": (ContributionType.user_defined if user else label).value,
        "claim_key": claim_key([args.exposure], [args.outcome], args.prediction),
        "pair_key": pair_key(
            args.variables.exposure or [args.exposure], args.variables.outcome or [args.outcome]
        ),
        "prior_effect_range": prior_range,
        "sesoi_suggestion": sesoi,
        "evidence_support": support,
        "evidence_trail": [
            {
                "cell": {"exposure": args.exposure, "outcome": args.outcome},
                "card_ids": list(args.card_ids),
                "label": "cited for the hypothesis",
            },
            *(
                [
                    {
                        "cell": {"exposure": args.exposure, "outcome": args.outcome},
                        "card_ids": sized["card_ids"],
                        "label": "prior effect range from the literature brief",
                    }
                ]
                if sized
                else []
            ),
        ],
        "prior_art": None,
        **({"exploration": trace} if trace is not None else {}),
    }
    if problems := hypothesis_problems(stored, ws):
        return {"error": "; ".join(problems)}
    if args.question_kind in ("describe", "compare") and args.claim_type == "causal":
        return {"error": f"a {args.question_kind} question takes claim_type association"}
    if unknown := [r for r in args.assignment_refs if r not in ledger.readable_refs(ws)]:
        return {
            "error": f"assignment_refs {unknown} are no passage the stage holds; cite a passage "
            "a record of the snapshot rests on, or leave them out"
        }
    pair = [*stored["variables"]["exposure"], *stored["variables"]["outcome"]]
    if not user and (problems := parts_problems(ws, args.confounders, pair)):
        return {"error": "; ".join(problems)}
    if refusal := _column_risks(ws, stored, user):
        return {"error": refusal}
    same = next((h for h in found if _distinct_key(h) == stored["pair_key"]), None)
    if args.difference is not None:
        # a second hypothesis on the columns of another: it names how they differ, and the
        # hypothesis it differs from stays as it is, the researcher's own included
        base = next((h for h in found if h["id"] == args.difference.from_id), None)
        if base is None or (base.get("pair_key") or base["claim_key"]) != stored["pair_key"]:
            return {
                "error": f"{args.difference.from_id} is no hypothesis on {stored['pair_key']}; "
                "name the hypothesis this one differs from, on the same columns"
            }
        if shared := next((h for h in found if h["claim_key"] == stored["claim_key"]), None):
            return {
                "error": f"{shared['id']} already has the claim key {stored['claim_key']}, and "
                "records of the Platform, the design and the execution are kept under that key, so "
                "a second hypothesis with it is refused. A different direction or different "
                "columns is a hypothesis of its own; a different mechanism, population or form "
                "of the same claim goes in with add_rival, with its grounds and what it predicts"
            }
        stored["difference"] = args.difference.model_dump(mode="json")
    elif same is not None:
        if user or same.get("origin") == "user" or researcher_claim(same):
            # the claim of the researcher stays as it is; a second hypothesis on its columns is
            # the agent's to state, with how the two differ, and a request stays open until then
            return {
                "error": f"{same['id']} already makes a claim on {stored['pair_key']}. A second "
                "hypothesis on the same columns is allowed when it differs in direction, "
                "mechanism, population or form: pass difference with from_id "
                f"{same['id']}, the kind and the reason. A rival explanation of the same claim "
                "goes in with add_rival"
            }
        # the agent proposes again on the same columns: a revision of its own claim, same id
        stored["id"] = same["id"]
    return stored


def record_hypothesis(
    ws: Workspace,
    args: ProposeArgs,
    actor: Actor = Actor.agent,
    verdicts: list[dict[str, Any]] | str | None = None,
    answer: Any | None = None,
) -> dict[str, Any]:
    """Store a hypothesis for a cell of the map, or return the plain reason it is refused. The
    researcher adds one the same way with ``Actor.user`` and the ``answer`` it rests on. Without
    ``verdicts`` no cited effect is known to support the claim, so the prior effect range stays
    empty."""
    stored = _draft(ws, args, actor, verdicts)
    if "error" in stored:
        return stored
    found = _hypotheses(ws)
    revised = any(_is_revised(h, stored) for h in found)
    if revised:
        before = next(h for h in found if _is_revised(h, stored))
        ws.update(
            HISTORY,
            lambda held: [
                *(held or []),
                {
                    "id": before["id"],
                    "version": 1 + sum(1 for r in held or [] if r["id"] == before["id"]),
                    "statement": before["statement"],
                    "prediction": before["prediction"],
                    "mechanism": before.get("mechanism"),
                    "card_ids": list(before["card_ids"]),
                    "replaced_because": " ".join(args.changed_because.split()),
                },
            ],
            actor,
        )
        ws.put(
            "hypotheses",
            [stored if _is_revised(h, stored) else h for h in found],
            actor,
            answer=answer,
        )
        if stored["id"] in (judged := ws.get(PRIOR_SUPPORT) or {}):
            # the claim changed, so a judgement of the prior work of the old one no longer stands
            ws.put(
                PRIOR_SUPPORT,
                {k: v for k, v in judged.items() if k != stored["id"]},
                actor,
                answer=answer,
            )
    else:
        ws.put("hypotheses", [*found, stored], actor, answer=answer)
    live_events.emit_hypothesis_drafted(getattr(ws, "ctx", None), ws, stored)
    refused = ledger.record_hypothesis(ws, stored, "researcher" if actor is Actor.user else "agent")
    closed = bool(args.request_id) and asked.close(ws, args.request_id, PROPOSE.name)
    return {
        "id": stored["id"],
        **({"request_closed": closed} if args.request_id else {}),
        "claim_key": stored["claim_key"],
        **({"revised": True} if revised else {}),
        # a premise that may not overrule the one in force is not recorded; the hypothesis stands
        **({"premises_not_recorded": refused} if refused else {}),
    }


def _is_revised(h: dict[str, Any], stored: dict[str, Any]) -> bool:
    """Whether ``stored`` is the agent's revision of ``h``: the same id on the same columns."""
    return h["id"] == stored["id"] and _distinct_key(h) == stored["pair_key"]


async def _propose(ctx: RunContext, args: ProposeArgs) -> dict[str, Any]:
    """Refuse a proposal the guards refuse before any model call; then judge each cited effect
    against the hypothesis's own claim and store the hypothesis with the verdicts."""
    ws = current_workspace()
    first = _draft(ws, args, Actor.agent)
    if "error" in first:
        return first
    protocol = Protocol.model_validate(ws.get("protocol"))
    effects = cited_effects(ws.get("cards") or [], list(args.card_ids), args.exposure, args.outcome)
    verdicts = await judge_cited(
        ctx,
        f"claim-{first['id']}",
        claim_of(protocol, args.exposure, args.outcome, args),
        effects,
    )
    stored = record_hypothesis(ws, args, verdicts=verdicts)
    if "error" not in stored and (note := _unstated_conditioning(ws, args)):
        stored["note"] = note
    return stored


def _unstated_conditioning(ws: Workspace, args: ProposeArgs) -> str:
    """Information for the agent when its statement or estimand names a dataset column that the
    structured fields leave out: the hand-off carries the fields, not the sentence. It refuses
    nothing."""
    snapshot = ws.get("snapshot")
    if snapshot is None:
        return ""
    variables = args.variables
    stated = {
        *variables.exposure,
        *variables.outcome,
        *variables.covariates,
        *variables.stratifiers,
        *(c.column for c in args.confounders if c.column),
    }
    text = " ".join([args.statement, *args.draft_estimand.model_dump().values()])
    left_out = [
        c for c in snapshot_view.dictionary(snapshot) if c not in stated and _names(text, c)
    ]
    if not left_out:
        return ""
    return (
        f"your statement or estimand names {left_out}, which none of variables.exposure, "
        "variables.outcome, variables.covariates, variables.stratifiers or the confounders holds. "
        "The hand-off carries "
        "those fields, not the sentence: if the claim is conditional on such a column, propose "
        "again with it in variables.covariates or variables.stratifiers as appropriate."
    )


def _judge_support(ctx: RunContext, args: SupportArgs) -> dict[str, Any]:
    """Store the agent's judgement of the prior work of a hypothesis, with the cards it cites.
    Code checks that the hypothesis and the cited cards exist; it does not weigh what the
    judgement says, and the cards need not sit in the cell of the hypothesis. With no card cited
    the hypothesis is recorded as having no prior study found, with the agent's reason."""
    ws = current_workspace()
    h = next((h for h in _hypotheses(ws) if h["id"] == args.hypothesis_id), None)
    if h is None:
        return {"error": f"{args.hypothesis_id} is not a hypothesis"}
    known = {c["card_id"] for c in ws.get("cards") or []}
    if missing := [c for c in args.card_ids if c not in known]:
        return {"error": f"{missing} are no stored cards; cite cards of the review"}
    if aside := [c for c in args.card_ids if c in set_aside_cards(ws)]:
        return {"error": f"the researcher set aside the findings of {aside}; cite other cards"}
    cited = list(dict.fromkeys(args.card_ids))
    ws.update(
        PRIOR_SUPPORT,
        lambda held: {
            **(held or {}),
            h["id"]: {
                # a judgement rests on the cards it cites; with none, no study was found
                "judgement": args.judgement if cited else None,
                "reason": " ".join(args.reason.split()),
                "card_ids": cited,
            },
        },
        Actor.agent,
    )
    facts = prior_support_facts(ws, h)
    return {
        "ok": True,
        "hypothesis_id": h["id"],
        "prior_study": "cited" if cited else "none found",
        "map_label": map_label(ws, h),
        # the counted facts beside the label; the label follows your judgement alone
        "facts": facts.model_dump(mode="json") if facts else None,
        "cards": [
            {k: a[k] for k in ("card_id", "design", "risk_of_bias", "population_match")}
            for a in ws.get("appraisals") or []
            if a["card_id"] in cited
        ],
    }


# -- prior art ----------------------------------------------------------------------------------


def _labels(protocol: Protocol, h: dict[str, Any]) -> tuple[str, str]:
    exposure = next((c.label for c in protocol.exposures if c.key == h["exposure"]), h["exposure"])
    outcome = next((c.label for c in protocol.outcomes if c.key == h["outcome"]), h["outcome"])
    return exposure, outcome


def _prior_art(
    literature: Callable[[RunContext], LiteraturePort],
) -> Callable[[RunContext, PriorArtArgs], Awaitable[dict[str, Any]]]:
    async def run(ctx: RunContext, args: PriorArtArgs) -> dict[str, Any]:
        ws = current_workspace()
        found = _hypotheses(ws)
        index = next((i for i, h in enumerate(found) if h["id"] == args.hypothesis_id), None)
        if index is None:
            return {"error": f"there is no hypothesis {args.hypothesis_id}"}
        raw = ws.get("protocol")
        if raw is None:
            return {"error": "there is no protocol yet"}
        protocol = Protocol.model_validate(raw)
        exposure, outcome = _labels(protocol, found[index])
        report = await literature(ctx).search(
            [f"{exposure} {outcome}", f"{exposure} {outcome} {protocol.peco.population}"],
            limit=ctx.settings.literature_max_results_per_query,
            year_min=protocol.year_min,
        )
        shown = {
            make_paper_id(p.doi, p.arxiv_id, p.title): p
            for p in report.papers
            if p.abstract.strip()
        }
        shown = dict(list(shown.items())[:_PRIOR_ART_PAPERS])
        if not shown:
            return {"hypothesis_id": args.hypothesis_id, "prior_art": None, "papers_checked": 0}

        def check(answer: _PriorArtAnswer, trace: Trace) -> list[str]:
            if answer.paper_id is None:
                return ["quote must be null when paper_id is null"] if answer.quote else []
            if answer.paper_id not in shown:
                return [f"paper_id {answer.paper_id!r} is not one of {sorted(shown)}"]
            quote = (answer.quote or "").strip()
            if len(quote.split()) < MIN_QUOTE_WORDS:
                return [f"quote must be a passage of at least {MIN_QUOTE_WORDS} words"]
            if normalise_quote(quote) not in normalise_quote(shown[answer.paper_id].abstract):
                return ["quote is not in the abstract of that paper word for word"]
            return []

        nonce = nonce_for(ctx, f"prior-art-{args.hypothesis_id}")
        result = await run_call(
            ctx,
            f"prior-art-{args.hypothesis_id}",
            role="review",
            system=PRIOR_ART_SYSTEM,
            task={
                "hypothesis": found[index]["statement"],
                "exposure": exposure,
                "outcome": outcome,
                "review_population": protocol.peco.population,
                "papers": [
                    {
                        "paper_id": pid,
                        "title": frame(p.title, nonce),
                        "year": p.year,
                        "abstract": frame(p.abstract, nonce),
                    }
                    for pid, p in shown.items()
                ],
            },
            finish=Finish(_PriorArtAnswer, check),
        )
        if result.output is None:
            return {"error": f"the prior-art judge gave no valid answer: {result.reason}"}
        verdict = result.output
        if verdict.paper_id is not None:
            paper = shown[verdict.paper_id]
            updated = {
                **found[index],
                "contribution_type": ContributionType.replication.value,
                "prior_art": {
                    "paper_id": verdict.paper_id,
                    "title": paper.title,
                    "quote": verdict.quote,
                },
            }
            ws.put("hypotheses", [*found[:index], updated, *found[index + 1 :]], Actor.agent)
        return {
            "hypothesis_id": args.hypothesis_id,
            "prior_art": verdict.paper_id,
            "papers_checked": len(shown),
        }

    return run


# -- the selected set ---------------------------------------------------------------------------


def _set_problems(
    ws: Workspace,
    ids: list[str],
    primary: str,
    dropped: list[dict[str, Any]],
    not_studied: list[dict[str, Any]],
) -> list[str]:
    by_id = {h["id"]: h for h in _hypotheses(ws)}
    problems: list[str] = []
    explained = {str(d.get("id")) for d in dropped if str(d.get("reason") or "").strip()}
    if unexplained := [i for i in by_id if i not in ids and i not in explained]:
        problems.append(
            f"these proposed hypotheses are neither selected nor dropped with a reason: "
            f"{unexplained}; list each in dropped with a short reason"
        )
    stray = [str(d.get("id")) for d in dropped if d.get("id") not in by_id or d.get("id") in ids]
    if stray:
        problems.append(f"dropped lists hypotheses that do not exist or are selected: {stray}")
    if absent := [i for i in student_ids(ws) if i not in ids]:
        problems.append(f"{absent} is the claim the student stated, so it is always selected")
    if len(ids) < (least := _min_set(ws)):
        problems.append(f"select at least {least} hypotheses")
    if unknown := [i for i in ids if i not in by_id]:
        problems.append(f"these hypotheses do not exist: {unknown}")
    if len(set(ids)) != len(ids):
        problems.append("an id is selected twice")
    keys = [_distinct_key(by_id[i]) for i in dict.fromkeys(ids) if i in by_id]
    if len(set(keys)) != len(keys):
        problems.append("the selected hypotheses must make distinct claims")
    if primary not in ids:
        problems.append(f"the primary hypothesis {primary!r} must be one of the selected ones")
    return problems + coverage.problems(ws, not_studied, ids)


#: The most characters of the question the selection words may fill.
_QUESTION_LIMIT = 1800
#: The most characters of the failed checks of the student's claim that the question shows.
_STUDENT_PROBLEMS = 300
#: How many times a selection that reads none of an outcome of the question was sent back. It is
#: kept in the workspace because a guard sees no decision log.
OUTCOME_REFUSALS = "outcome_refusals"


def _clip(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


def _columns(h: dict[str, Any], side: str) -> str:
    return ", ".join(h["variables"][side]) or h[side]


def _how(h: dict[str, Any]) -> str:
    return "stated" if stated_by_student(h) else "approved"


def _chosen_line(h: dict[str, Any], primary: bool) -> str:
    """One selected hypothesis as labelled fields from its stored records: the columns, the
    expected direction, the kind of claim, who decided it, the map label and what the cell
    holds, the checks it fails, the exploration trace, the risks and its rivals. Code states no
    claim about it; the agent's words come before these lines."""
    line = (
        f"- {h['id']}{' (primary)' if primary else ''}: {_columns(h, 'exposure')} -> "
        f"{_columns(h, 'outcome')}; expects "
        f"{DIRECTION_WORDS.get(h['prediction'], h['prediction'])}; "
        f"{CLAIM_TYPE_WORDS.get(h.get('claim_type'), 'claim not set')}"
    )
    return line + (f"; researcher's claim: {_how(h)}" if researcher_claim(h) else "")


def _detail_line(h: dict[str, Any]) -> str:
    """The rest of what is recorded of one selected hypothesis, as labelled fields."""
    ws = current_workspace()
    fields = []
    if researcher_claim(h) and (
        h.get("statement_by") == "agent" and h.get("question_by") != "agent"
    ):
        said = (h.get("draft_estimand") or {}).get("student_quote")
        fields.append(f'your words: "{_clip(str(said), 160)}"')
        fields.append(f'written as: "{_clip(h["statement"], 240)}"')
    if trace := h.get("exploration"):
        fields.append(
            f"exploration scan: rows {trace['rows']}, pairs tested {trace['pairs_tested']}, "
            f"rank {trace['rank']}"
        )
    if problems := hypothesis_problems(h, ws):
        fields.append(f"failed checks: {_clip('; '.join(problems), _STUDENT_PROBLEMS)}")
    label = map_label(ws, h)
    fields.append(f"map label: {label.value if label else 'not judged'}")
    if cell := _cell(ws, h["exposure"], h["outcome"]):
        cell = cell_for_columns(cell, h.get("variables"))
        fields.append(
            f"earlier studies: {cell.study_count}; certainty: {cell.certainty or 'none'}; "
            f"directions: {', '.join(f'{k} {v}' for k, v in cell.directions.items()) or 'none'}"
        )
        if cell.direction_unclear:
            fields.append("direction unclear: yes")
        if label is MapLabel.no_prior and (
            why := not_read(cell_for_columns(cell, h.get("variables")))
        ):
            fields.append(f"search coverage: {why}")
    fields.extend(f"risk: {_clip(risk, 100)}" for risk in h.get("risks") or [])
    line = f"- {h['id']}: " + "; ".join(fields)
    return line + rivals.line(
        rivals.as_records_stand((ws.get(rivals.RIVALS) or {}).get(h["id"]), h, ledger.held(ws))
    )


def outcome_needs(ws: Workspace) -> list[dict[str, Any]]:
    """One entry per outcome requirement of the question map: the columns that can answer it, and
    whether the researcher chose it. The map comes from the agent of the dataset stage; only the
    column the researcher defined there is theirs, and it alone answers its requirement. Any column
    answers another requirement."""
    needs: dict[str, dict[str, Any]] = {}
    for row in (ws.get("snapshot") or {}).get("question_map") or []:
        if row.get("kind") != "outcome" or not row.get("column"):
            continue
        column = str(row["column"])
        need = needs.setdefault(
            str(row.get("requirement") or column), {"columns": [], "approved": False}
        )
        if row.get("defined_outcome"):
            need.update(columns=[column], approved=True)
        elif not need["approved"] and column not in need["columns"]:
            need["columns"].append(column)
    return list(needs.values())


def _named(need: dict[str, Any]) -> str:
    return " or ".join(need["columns"])


def _whose(need: dict[str, Any], one: bool, approved: str) -> str:
    """The outcome said by whose it is: only a defined outcome is the researcher's."""
    if not need["approved"]:
        return "an outcome the question names"
    return f"{'the outcome' if one else 'an outcome'} {approved}"


def _reads(h: dict[str, Any], column: str) -> bool:
    return column in h["variables"]["outcome"]


def _outcome_is_testable(ws: Workspace, column: str) -> bool:
    """A testable target on the outcome exists: a proposed hypothesis that reads it, or a cell of
    the protocol whose outcome concept lists the column and whose exposure concept lists one."""
    if any(_reads(h, column) for h in _hypotheses(ws)):
        return True
    raw = ws.get("protocol")
    if raw is None:
        return False
    protocol = Protocol.model_validate(raw)
    return any(
        column in outcome.columns
        for _, outcome in cells_to_search(protocol.exposures, protocol.outcomes, True)
    )


def unread_outcomes(ws: Workspace, ids: list[str]) -> list[dict[str, Any]]:
    """Each outcome requirement with a testable target that no selected hypothesis reads, and each
    outcome the researcher approved whether or not a cell tests it. Words the researcher typed
    about the selection rule over them, so then none."""
    if ws.researcher_words(SELECT_SET):
        return []
    chosen = [h for h in _hypotheses(ws) if h["id"] in ids]
    found = []
    for need in outcome_needs(ws):
        # an outcome the researcher approved is named even when no concept lists it: a concept is
        # the agent's map of the question, and it cannot make the researcher's outcome disappear
        testable = (
            need["columns"]
            if need["approved"]
            else [c for c in need["columns"] if _outcome_is_testable(ws, c)]
        )
        if testable and not any(_reads(h, c) for h in chosen for c in testable):
            found.append({**need, "columns": testable})
    return found


EXPOSURE_LISTING = "exposure_listing"


def listing_of(ws: Workspace, ids: list[str]) -> list[dict[str, str]]:
    """The state of every dictionary column that could be an exposure, given the selected ``ids``.
    Empty without a dataset snapshot."""
    snapshot = ws.get("snapshot")
    if snapshot is None:
        return []
    chosen = [h for h in _hypotheses(ws) if h["id"] in ids]
    outcomes = {c for need in outcome_needs(ws) for c in need["columns"]}
    return exposure_listing.build(snapshot, chosen, outcomes)


def describe_selection(args: SelectArgs) -> str:
    """The selection in plain words for the researcher who approves it: each selected hypothesis
    from its stored fields (exposure, outcome, expected direction, claim kind, covariates, prior
    art label) with at most one short model sentence, then each one left out with the agent's
    reason, what the researcher's earlier runs on this file found for each selected claim and the
    earlier answers code used, then the targets the review did not study and the columns code
    lists as candidates or leaves out. A selection that reads none of the outcome the researcher
    approved says so first. Long text is cut so the question stays short."""
    from logos_hypothesis import candidates, exploration  # these views also read the hypotheses

    ws = current_workspace()
    by_id = {h["id"]: h for h in _hypotheses(ws)}
    reasons = {d.id: d.reason for d in args.dropped}
    ids, _, advice = with_pairs(
        ws, with_student(ws, list(args.ids)), [d.model_dump() for d in args.dropped]
    )
    left_out = [i for i in by_id if i not in ids]
    kept = [
        f"- {a['id']}: kept; agent's reason to leave it out: {_clip(a['reason'], 100)}"
        for a in advice
    ]
    entries = _with_not_proposed(ws, [n.model_dump() for n in args.not_studied], ids)
    mismatch = unread_outcomes(ws, ids)
    one = len(outcome_needs(ws)) == 1
    note = (
        [
            f"Read by no selected hypothesis: {_whose(need, one, 'you chose')} ({_named(need)})"
            for need in mismatch
        ]
        if mismatch
        else []
    )
    seen = earlier.selection_lines(ws, [by_id[i] for i in ids if i in by_id])
    carried = earlier.carried_lines(ws)
    said = " ".join(args.explanation.split())
    asked = question_pin.review_lines(ws)
    # the agent's words carry the reading; code lists the facts under static labels
    chosen = [
        _chosen_line(by_id[i], i == args.primary) if i in by_id else f"- {i}: not a hypothesis"
        for i in ids
    ]
    details = [_detail_line(by_id[i]) for i in ids if i in by_id]
    studied_rows, studied_head = coverage.question_rows(ws, entries, ids, 200)
    listed = exposure_listing.question_lines(listing_of(ws, ids), 0)
    scanned = exploration.question_lines(ws, ids)
    readiness = [
        f"- {row['kind']}: {', '.join(row['hypotheses']) or _clip(row['reason'], 150)}"
        for row in candidates.readiness(ws, ids)
    ]
    shown, shown_studied = len(left_out), len(studied_rows)
    while True:
        rows = [
            f"- {i}: {_columns(by_id[i], 'exposure')} -> {_columns(by_id[i], 'outcome')}; "
            f"agent's reason: {_clip(reasons.get(i) or 'none given', 100)}"
            for i in left_out[:shown]
        ]
        if more := len(left_out) - shown:
            rows.append(f"- and {more} more left out, not shown here")
        studied = studied_rows[:shown_studied]
        if more := len(studied_rows) - shown_studied:
            studied.append(f"- and {more} more not studied, not shown here")
        text = "\n".join(
            [
                *asked,
                *([show_marks(said)] if asked and said else []),
                f"Selected ({len(ids)}), primary {args.primary}:",
                *note,
                *chosen,
                *readiness,
                *details,
                *kept,
                *seen,
                *carried,
                *([f"Left out ({len(left_out)}):", *rows] if left_out else []),
                *([studied_head, *studied] if studied_rows else []),
                *listed,
                *scanned,
            ]
        )
        if len(text) <= _QUESTION_LIMIT or shown == shown_studied == 0:
            break
        if shown_studied >= shown:
            shown_studied -= 1
        else:
            shown -= 1
    return f"{show_marks(said)}\n\n{text}" if said and not asked else text


def _outcome_refusal(ws: Workspace, ids: list[str]) -> str | None:
    """The first ``MAX_REFUSALS`` times a selection reads none of an outcome, the plain
    words that send the agent back. After that the selection stands and the gaps record the
    risk."""
    unread = unread_outcomes(ws, ids)
    count = ws.get(OUTCOME_REFUSALS) or 0
    if not unread or count >= MAX_REFUSALS:
        return None
    ws.put(OUTCOME_REFUSALS, count + 1, Actor.code)
    the = "the outcome" if len(outcome_needs(ws)) == 1 else "an outcome"
    parts = []
    for need in unread:
        named = _named(need)
        readers = [h["id"] for h in _hypotheses(ws) if any(_reads(h, c) for c in need["columns"])]
        fix = (
            f"select {', '.join(readers)}, which read it, beside the others"
            if readers
            else f"propose a hypothesis with basis question whose outcome column is {named}, then "
            "pick it"
        )
        says = (
            f"the researcher approved {named} as {the} in the dataset stage"
            if need["approved"]
            else f"the question names {named} as an outcome"
        )
        parts.append(f"{says}, and no selected hypothesis reads it; {fix}")
    return "; ".join(parts) + ". A hypothesis on another outcome may stay beside it"


#: The reason a target has no hypothesis when code made the selection.
_NOT_PROPOSED = "no hypothesis was proposed on it, and the set holds every pair that was"


def _with_not_proposed(
    ws: Workspace, entries: list[dict[str, Any]], ids: list[str]
) -> list[dict[str, Any]]:
    """``entries`` and one more for every testable target with no hypothesis and no entry: code
    accounts for the targets, and an agent's entry only adds its reason."""
    resolved, _ = coverage.resolve(ws, entries, ids)
    done = {r["target"] for r in resolved}
    targets = [t.name for t in coverage.universe(ws, ids) if not t.proposed and t.name not in done]
    return [*entries, {"target": targets, "reason": _NOT_PROPOSED}] if targets else entries


#: The workspace object that lists the sets put to the researcher, each as its ids and primary.
SETS_ASKED = "sets_asked"


def _answers(ws: Workspace) -> int:
    """How many questions about the set were answered, as the decision log holds them."""
    return sum(1 for e in ws.decision_entries() if e.action == SELECT_SET and e.chosen)


def _was_asked(ws: Workspace, ids: Sequence[str], primary: str) -> bool:
    """Whether this very set was already put to the researcher and answered. A set that was not
    approved and drew no words from them stays answered: code does not put it again. A question
    the run stopped on before any answer was not answered, so the set is put again on resume."""
    key = {"ids": sorted(ids), "primary": primary}
    answered = _answers(ws)
    return any(
        {"ids": held.get("ids"), "primary": held.get("primary")} == key
        and answered > held.get("answers_before", -1)
        for held in ws.get(SETS_ASKED) or []
    )


def _note_asked(ws: Workspace, ids: Sequence[str], primary: str) -> None:
    key = {"ids": sorted(ids), "primary": primary}
    held = [
        entry
        for entry in ws.get(SETS_ASKED) or []
        if {"ids": entry.get("ids"), "primary": entry.get("primary")} != key
        or "answers_before" not in entry
        or _answers(ws) > entry["answers_before"]
    ]
    if any({"ids": e.get("ids"), "primary": e.get("primary")} == key for e in held):
        return
    ws.put(SETS_ASKED, [*held, {**key, "answers_before": _answers(ws)}], Actor.code)


def selection_call(ws: Workspace) -> tuple[str, SelectArgs] | None:
    """The selection code makes itself when the agent has no choice left: the pool is valid and
    holds no more hypotheses than the least a selection holds, so every one stays. The
    researcher still approves it. ``None`` while the pool is short, after a selection, or once
    the researcher has written about the selection."""
    found = _hypotheses(ws)
    if (
        not found
        or ws.get("selected_set") is not None
        or ws.researcher_words(SELECT_SET)
        or not check_hypotheses(ws).ok
        or len(found) > _min_set(ws)
    ):
        return None
    ids = [h["id"] for h in found]
    not_studied = [NotStudied(**entry) for entry in _with_not_proposed(ws, [], ids)]
    primary = (student_ids(ws) or ids)[0]
    if _was_asked(ws, ids, primary):
        return None
    return SELECT_SET_TOOL, SelectArgs(
        ids=ids,
        primary=primary,
        not_studied=not_studied,
        explanation=_recorded_explanation(ws),
    )


def selection_at_limit(ws: Workspace) -> tuple[str, SelectArgs] | None:
    """The selection put to the researcher when the stage ends on its time limit: every
    hypothesis held, completed like the hand-over (``handover_selection``), asked once on the
    evidence held. ``None`` with no hypothesis, after a selection, or once the researcher has
    written about it."""
    if ws.get("selected_set") is not None or ws.researcher_words(SELECT_SET):
        return None
    held = handover_selection(ws)
    if held is None or _was_asked(ws, held["ids"], held["primary"]):
        return None
    not_studied = [NotStudied(**entry) for entry in _with_not_proposed(ws, [], held["ids"])]
    return SELECT_SET_TOOL, SelectArgs(
        ids=held["ids"],
        primary=held["primary"],
        not_studied=not_studied,
        explanation=_recorded_explanation(ws),
    )


def _kept_dropped(ws: Workspace, dropped: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """``dropped`` without the claim of the student, since no step drops it."""
    held = student_ids(ws)
    return [d for d in dropped if d.get("id") not in held]


def requests_open(ws: Workspace) -> str | None:
    """Why the set is not offered while the researcher has an open request: what they asked for,
    a hypothesis or a rival of their own among it, is answered before they approve (S4)."""
    if not (waiting := asked.open_of(ws)):
        return None
    return (
        f"the set is not offered: {len(waiting)} request(s) of the researcher are open "
        f"({', '.join(r['id'] for r in waiting)}). Close each with answer_request: a hypothesis "
        "they asked for is stored as theirs with propose_hypothesis and the request's id, a rival "
        "they asked for with add_rival and the request's id, "
        "anything else is done by a tool that changed the work, or declined with a reason they "
        "read. Then call select_set again"
    )


#: The last explanation the agent wrote at the selection gate, with the hypotheses it was about.
SELECTION_EXPLANATION = "selection_explanation"


def _recorded_explanation(ws: Workspace) -> str:
    """The agent's last explanation of the pool as it stands now; empty when it wrote none or the
    pool has changed since."""
    kept = ws.get(SELECTION_EXPLANATION) or {}
    pool = [h["id"] for h in _hypotheses(ws)]
    return str(kept.get("text") or "") if kept.get("pool") == pool else ""


def _explanation_problems(ws: Workspace, said: str) -> str | None:
    """Why the agent's words at the selection gate may not go out (S1: a number it writes is one
    the workspace holds or sits in a ``{{ref}}``; the words are in the run's language and short
    enough for the gate). Code does not weigh what the words conclude."""
    if not said.strip():
        return None
    if len(said) > EXPLANATION_REFUSED_OVER:
        return (
            f"the explanation has {len(said)} characters; write at most {EXPLANATION_MAX} "
            f"(over {EXPLANATION_REFUSED_OVER} it is sent back)"
        )
    held = [
        json.dumps(ws.get(name), ensure_ascii=False, default=str)
        for name in (
            "hypotheses", "evidence_map", "cards", "appraisals", "rivals", PRIOR_SUPPORT,
            "snapshot", "protocol",
        )
    ]  # fmt: skip
    found = agent_text_problems(
        [said],
        held,
        language=getattr(ws.ctx, "language", None),
        cite_ids={*citable_ids(ws), *ledger.readable_refs(ws)},
    )
    return "; ".join(found) if found else None


def select_guard(action: ActionType, args: dict[str, Any]) -> str | None:
    """A selection that ``check_selected_set`` would refuse is refused before the researcher is
    asked, with the words of that check: a person never approves what code already refuses. A
    selection that reads none of an outcome is sent back the first ``MAX_REFUSALS``
    times."""
    if action.name != SELECT_SET:
        return None
    ws = current_workspace()
    if refusal := requests_open(ws):
        return refusal
    said = str(args.get("explanation") or "")
    if refusal := _explanation_problems(ws, said):
        return refusal
    if said.strip():
        # kept for a selection code puts to the researcher with no agent turn left
        pool = [h["id"] for h in _hypotheses(ws)]
        ws.put(SELECTION_EXPLANATION, {"text": said, "pool": pool}, Actor.agent)
    ids, dropped, _ = with_pairs(
        ws,
        with_student(ws, list(args.get("ids") or [])),
        _kept_dropped(ws, list(args.get("dropped") or [])),
    )
    primary = str(args.get("primary") or "")
    entries = _with_not_proposed(ws, list(args.get("not_studied") or []), ids)
    problems = _set_problems(ws, ids, primary, dropped, entries)
    if problems:
        return "; ".join(problems)
    if refusal := _outcome_refusal(current_workspace(), ids):
        return refusal
    _note_asked(ws, ids, primary)
    return None


GUARDS = [select_guard]


def _select_set(ctx: RunContext, args: SelectArgs) -> dict[str, Any]:
    ws = current_workspace()
    if args.asked_under != question_pin.held_question(ws):
        return {
            "error": "the question changed after this set was put to the researcher, so their "
            "answer is not about the question the run holds now; select the set again"
        }
    ids, dropped, advice = with_pairs(
        ws,
        with_student(ws, list(args.ids)),
        _kept_dropped(ws, [d.model_dump() for d in args.dropped]),
    )
    entries = _with_not_proposed(ws, [n.model_dump() for n in args.not_studied], ids)
    if problems := _set_problems(ws, ids, args.primary, dropped, entries):
        return {"error": "; ".join(problems)}
    left_out, _ = coverage.resolve(ws, entries, ids)
    chosen: dict[str, Any] = {"ids": ids, "primary": args.primary, "dropped": dropped}
    if answered_by() == "researcher" and (ref := answer_ref()).startswith("gate:"):
        chosen.update(approved_by="researcher", gate_id=ref.removeprefix("gate:"))
    if advice:
        chosen["agent_advice"] = advice
    if left_out:
        chosen["not_studied"] = left_out
    ws.put("selected_set", chosen, Actor.agent)
    live_events.emit_hypothesis_selected(getattr(ws, "ctx", None), ids)
    ws.put(EXPOSURE_LISTING, listing_of(ws, ids), Actor.code)
    known_gaps(ws)
    # imported here: the story reads the gaps and the literature, whose modules read this one
    from logos_hypothesis.story import build_story

    said = keep_visuals(ws, args.visuals, build_story)
    return {"ok": True, "ids": ids, "primary": args.primary, **said}


SET_HANDED_LINE = "Hypothesis set handed over, not approved: {ids}; primary: {primary}."
add_templates(
    "vi",
    [(SET_HANDED_LINE, "Bộ giả thuyết chuyển đi, chưa duyệt: {ids}; chính: {primary}.")],
)


def handed_over(ws: Workspace) -> dict[str, Any] | None:
    """The selection every hand-off publishes: the valid selection, or else the best set the stage
    holds (see ``handover_selection``); ``None`` with no hypothesis."""
    return ws.get("selected_set") if check_selected_set(ws).ok else handover_selection(ws)


def handed_set_lines(ws: Workspace) -> list[str]:
    """The line that names the set the stage hands over while no selection of the researcher's
    approval is held: each id, the primary marked. Also shows an upstream audit gap."""
    if (held := ws.get("selected_set")) and held.get("approved_by") == "researcher":
        return []
    chosen = ws.get("selected_set") if check_selected_set(ws).ok else handover_selection(ws)
    if chosen is None:
        return []
    audit = (ws.get("snapshot") or {}).get("dataset_review") or {}
    return [
        *review_failure_lines(ws.ctx, audit.get("gaps") or {}),
        *question_pin.review_lines(ws),
        SET_HANDED_LINE.format(ids=", ".join(chosen["ids"]), primary=chosen["primary"]),
    ]


def set_awaits_approval(ws: Workspace) -> bool:
    """Whether the stage hands over a set the researcher never approved: no valid selection is
    stored (``select_set`` stores one only after the researcher approved it at its question) and
    a best set exists. The review question comes again while this holds."""
    return handover_selection(ws) is not None and not check_selected_set(ws).ok


SET_BY_POLICY = "Hypothesis set handed over as chosen by the policy, not approved by you"
add_templates(
    "vi", [(SET_BY_POLICY, "bộ giả thuyết chuyển đi do chính sách tự chọn, chưa được bạn duyệt")]
)


def assume_handed_set(ctx: RunContext, ws: Workspace) -> None:
    """In an auto run the stage hands over its best set with no researcher's approval: one
    assumption says so. A light run asks the researcher at its review question instead."""
    if ctx.mode is not InteractionMode.auto or handover_selection(ws) is None:
        return
    if (held := ws.get("selected_set")) and held.get("approved_by") == "researcher":
        return
    ctx.assume(
        SET_BY_POLICY, ["policy"], "policy", "an auto run has no researcher to approve the set"
    )


def approve_handed_set(ws: Workspace, gate_id: str) -> None:
    """The researcher accepted the stage at its review question: the set it hands over (the
    selection held when that holds, else ``handover_selection``) is stored as a selection the
    researcher approved, with the gate as its source. Nothing is stored when the set would still
    fail the checks of a selection, or when a selection the researcher approved is held."""
    if (held := ws.get("selected_set")) and held.get("approved_by") == "researcher":
        return
    chosen = ws.get("selected_set") if check_selected_set(ws).ok else handover_selection(ws)
    if chosen is None or _set_problems(
        ws,
        chosen["ids"],
        chosen["primary"],
        chosen.get("dropped") or [],
        chosen.get("not_studied") or [],
    ):
        return
    ws.put(
        "selected_set",
        {**chosen, "approved_by": "researcher", "gate_id": gate_id},
        Actor.user,
        answer_ref=f"gate:{gate_id}",
    )
    ws.put(EXPOSURE_LISTING, listing_of(ws, chosen["ids"]), Actor.code)
    known_gaps(ws)


def check_selected_set(ws: Workspace) -> CheckResult:
    selected = ws.get("selected_set")
    if selected is None:
        return CheckResult(False, "no set of hypotheses is selected; call select_set")
    problems = _set_problems(
        ws,
        selected["ids"],
        selected["primary"],
        selected.get("dropped") or [],
        selected.get("not_studied") or [],
    )
    return CheckResult(False, "; ".join(problems)) if problems else CheckResult(True)


class _NoArgs(BaseModel):
    pass


def _dictionary_columns(ctx: RunContext, args: _NoArgs) -> dict[str, Any]:
    """Every dictionary column in one answer: its name, type, time and role, never a value."""
    ws = current_workspace()
    snapshot = ws.get("snapshot")
    if snapshot is None:
        return {"error": "the run has no dataset, so there is no dictionary"}
    rows = snapshot_view.dictionary_rows(snapshot, snapshot_view.current_timeline(ws, snapshot))
    return {"columns": rows, "count": len(rows)}


def hypothesis_tools(literature: Callable[[RunContext], LiteraturePort]) -> list[HarnessTool]:
    propose = Tool(
        "propose_hypothesis",
        "Propose a hypothesis with a basis: gap (a chosen gap cell), question (an exposure or "
        "outcome column the question names; it may sit outside the chosen gaps) or theory (a "
        "mechanism; it may sit outside the chosen gaps or off the map). Use question or theory "
        "for a draft while the map and gap choice are open. Cite cards that inform the direction, "
        "mechanism or a rival, and explain how they bear on the claim. For a direct prior, use "
        "effects about the claim's pair. Code sets the id, claim key, falsification, contribution "
        "type, smallest effect of interest and prior effect range. It checks cited effects "
        "against your prediction and checks each quote against your "
        "claim. The contribution type is search_limited when every cited quote contradicts the "
        "claim, and the prior effect range holds only quotes that support it. It is refused when "
        "the chosen basis, cards, dataset columns or confounders do not hold. A claim per "
        "pair of columns: proposing again on the columns of your own hypothesis revises it under "
        "the same id (after a review finding or evidence against it); the researcher's own "
        "hypothesis is never replaced. Name in "
        "variables.covariates every column the statement adjusts for or holds fixed, and in "
        "variables.stratifiers every column it uses for separate subgroup effects. The hand-off "
        "carries both, and the "
        "design stage chooses its own set and records those it does not use. A column that a "
        "confirmed tier puts after the outcome is refused as a covariate.",
        ProposeArgs,
        _propose,
        mutates=True,
    )
    prior_art = Tool(
        "check_prior_art",
        "Search the literature for a paper that already tests the hypothesis's exposure and "
        "outcome in the same population. A confirmed paper makes the hypothesis a replication; "
        "the hypothesis stays.",
        PriorArtArgs,
        _prior_art(literature),
        mutates=True,
    )
    select = Tool(
        SELECT_SET_TOOL,
        "Select the hypotheses to hand to experiment design and name the primary one. The claim "
        "the student stated (origin student), or the one the review proposed and they approved, "
        "is always selected by code and counts as one hypothesis; it is never dropped. How many "
        "hypotheses to keep is yours to propose and "
        "the researcher's to approve; code adds none to reach a count. Every proposed "
        "hypothesis you do not select goes in dropped with a short reason. Code lists every "
        "testable target with no hypothesis as not studied; use not_studied only to give your "
        "reason for one: a protocol cell ('exposure "
        "label x outcome label') or a dataset column that is in no concept; one entry may list "
        "many targets. Code also lists "
        "every dictionary column that could be an exposure as named, not tested or left out with "
        "a reason, shows the list to the researcher and publishes it; you cannot remove a column "
        "from it, and you may propose a hypothesis on a listed column.",
        SelectArgs,
        _select_set,
        mutates=True,
    )
    support = Tool(
        "judge_prior_support",
        "Say whether the earlier studies of a hypothesis's columns support it, with a reason that "
        "cites cards. Code gives the facts (study count, certainty, population match, direction "
        "of the studies, card ids) in the map; the judgement is yours. The map label "
        "supported_prior is set only by a judgement of supported; without one it is never set. "
        "The result returns the counted facts and each card's appraisal beside the label.",
        SupportArgs,
        _judge_support,
        mutates=True,
    )
    columns = Tool(
        "dictionary_columns",
        "Every column of the dataset dictionary in one answer: column, type, role, meaning, "
        "time_tier and time_status (confirmed, proposed or unknown; only a confirmed tier orders "
        "columns). Call it first when the run has a dataset, before you choose exposures and "
        "outcomes. It shows no data row.",
        _NoArgs,
        _dictionary_columns,
    )
    return [
        HarnessTool(columns, DICTIONARY_COLUMNS.name),
        HarnessTool(propose, PROPOSE.name),
        HarnessTool(prior_art, CHECK_PRIOR_ART.name),
        HarnessTool(support, JUDGE_PRIOR_SUPPORT.name),
        # code writes the selection within its own length, so the question shows every line whole
        HarnessTool(select, SELECT_SET, describe=describe_selection, preserve_prompt=True),
    ]
