"""Hypotheses of the review: proposed with a basis (a chosen gap, the question, or a theory),
checked by code against the map, the cards and the dataset, checked for prior art, and chosen as
a set. Where a hypothesis sits on the evidence map is a label code computes, never a reason to
drop it.

Code sets every id, key and number. A model supplies the statement, the draft estimand, the
falsification and the confounders; the guards below refuse what the cards or the dictionary do
not back."""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable
from typing import Any, Literal

from logos_contract.actions import ActionGroup, ActionType
from logos_contract.artifacts.evidence import claim_key
from logos_contract.artifacts.hypothesis import Construct, Falsify, HypothesisVariables
from logos_contract.handoff import ContributionType, HypothesisBasis, MapLabel
from logos_contract.handoff_dataset import Timeline
from logos_engine import Finish, Tool, run_call
from logos_engine.agent import Trace
from logos_engine.context import RunContext
from logos_engine.harness import Actor, CheckResult, HarnessTool, Workspace, current_workspace
from logos_engine.harness.actions import MAX_REFUSALS
from logos_engine.quotes import MIN_QUOTE_WORDS, normalise_quote
from pydantic import BaseModel, Field

from logos_hypothesis import column_logic, coverage, exposure_listing, gaps, time_order
from logos_hypothesis.evidence.claim_support import (
    all_refuted,
    cited_effects,
    claim_of,
    judge_cited,
    sentence,
    support_summary,
    supported_effects,
)
from logos_hypothesis.evidence.evidence_map import (
    cell_sentence,
    contribution_type,
    prior_effect_range,
)
from logos_hypothesis.evidence.models import GapType, MapCell, Protocol
from logos_hypothesis.evidence.protocol import cells_to_search
from logos_hypothesis.framing import RULE, frame, nonce_for
from logos_hypothesis.literature.models import LiteraturePort, make_paper_id
from logos_hypothesis.settings import HypothesisSettings

PROPOSE = ActionType(name="hypothesis.propose", group=ActionGroup.object_drafting)
CHECK_PRIOR_ART = ActionType(name="hypothesis.check_prior_art", group=ActionGroup.read_compute)
DICTIONARY_COLUMNS = ActionType(
    name="hypothesis.dictionary_columns", group=ActionGroup.read_compute
)
SELECT_SET = "hypothesis.select_set"
#: The origin of the claim the student stated before the review. No step drops it.
STUDENT = "student"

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
    name: str
    #: The cards that report this confounder for the cell.
    card_ids: list[str] = Field(default_factory=list)


class Estimand(BaseModel):
    population: str
    exposure_contrast: str
    outcome: str
    summary_measure: str


class ProposeArgs(BaseModel):
    statement: str = Field(
        description="The claim in one or two plain sentences: what is tested and the expected "
        "direction. No analysis steps, data audits or split plans; the estimand and the "
        "falsification hold those."
    )
    claim_type: Literal["association", "causal", "prediction"]
    basis: HypothesisBasis = Field(
        default=HypothesisBasis.gap,
        description="gap: the cell is a gap the researcher chose. question: an exposure or "
        "outcome column is one the question or the researcher named. theory: a mechanism and a "
        "falsification text that names the exposure and outcome columns. Only gap must sit on a "
        "chosen gap.",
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
        description="Dataset columns for the exposure and the outcome. Leave covariates empty: "
        "code chooses them in the design stage and ignores any named here."
    )
    draft_estimand: Estimand
    prediction: Literal["> 0", "< 0", "!= 0", "≈ 0"]
    falsify: Falsify
    confounders: list[Confounder] = Field(default_factory=list)
    constructs: list[Construct] = Field(default_factory=list)


class PriorArtArgs(BaseModel):
    hypothesis_id: str


class Dropped(BaseModel):
    id: str
    reason: str = Field(description="Why this hypothesis is left out, in one short plain sentence.")


class NotStudied(BaseModel):
    target: str | list[str] = Field(
        description="A cell as 'exposure label x outcome label', or a dataset column; a list "
        "names many targets that share the reason."
    )
    reason: str = Field(description="Why the review does not study it, in one short sentence.")


class SelectArgs(BaseModel):
    ids: list[str]
    primary: str
    dropped: list[Dropped] = Field(
        default_factory=list,
        description="Every proposed hypothesis you do not select, each with a short reason.",
    )
    not_studied: list[NotStudied] = Field(
        default_factory=list,
        description="Every testable target with no hypothesis (a protocol cell, or a dataset "
        "column that is in no concept), each with a short reason.",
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


#: The bases whose hypothesis may name a pair that is not a cell of the map.
_OFF_MAP = (HypothesisBasis.question.value, HypothesisBasis.theory.value)
_OFF_MAP_HINT = "; a hypothesis off the map needs basis question or theory"


def map_label(ws: Workspace, h: dict[str, Any]) -> MapLabel:
    """Where the hypothesis sits on the evidence map, from its cell: no cell, a cell with no study,
    a cell whose studies disagree, or a cell whose studies agree. A label only."""
    cell = _cell(ws, h["exposure"], h["outcome"])
    if cell is None:
        return MapLabel.unmapped
    if not cell.study_count:
        return MapLabel.no_prior
    if GapType.conflicting in cell.gaps:
        return MapLabel.contested
    return MapLabel.supported_prior


def _names(text: str, column: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(column)}(?!\w)", text) is not None


def question_columns(ws: Workspace) -> dict[str, set[str]]:
    """The columns the question map of the snapshot names as an exposure and as an outcome (the
    outcome the researcher defined in the dataset stage among them)."""
    found: dict[str, set[str]] = {"exposure": set(), "outcome": set()}
    for row in (ws.get("snapshot") or {}).get("question_map") or []:
        if row.get("kind") in found and row.get("column"):
            found[str(row["kind"])].add(str(row["column"]))
    return found


def basis_problems(h: dict[str, Any], ws: Workspace) -> list[str]:
    """Why the basis of a hypothesis does not hold. question: an exposure column the question
    names as an exposure, an outcome column it names as an outcome, or a column the researcher
    typed about the selection. theory: a mechanism, and a falsification text that names an
    exposure column and an outcome column of the hypothesis."""
    variables = h["variables"]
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
    if h.get("basis") == HypothesisBasis.theory:
        problems = []
        if not str(h.get("mechanism") or "").strip():
            problems.append(
                "basis theory needs a mechanism: one sentence on how the exposure would change "
                "the outcome"
            )
        text = h["falsify"]["text"]
        sides = ("exposure", "outcome")
        if missing := [s for s in sides if not any(_names(text, c) for c in variables[s])]:
            problems.append(
                "basis theory needs a falsification text that names the "
                f"{' and the '.join(missing)} column, so it says which result would refute it"
            )
        return problems
    return []


def _dictionary(snapshot: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The dictionary rows by column name, in dictionary order."""
    return {str(row["column"]): row for row in snapshot.get("dictionary") or [] if "column" in row}


def _pair(h: dict[str, Any]) -> tuple[str, str]:
    return h["exposure"], h["outcome"]


def student_ids(ws: Workspace) -> list[str]:
    """The ids of the claims the student stated."""
    return [h["id"] for h in _hypotheses(ws) if h.get("origin") == STUDENT]


def with_student(ws: Workspace, ids: list[str]) -> list[str]:
    """``ids`` with each claim of the student in front when it is missing: the claim is selected
    before the agent chooses."""
    return [*(i for i in student_ids(ws) if i not in ids), *ids]


def with_pairs(
    ws: Workspace, ids: list[str], dropped: list[dict[str, Any]]
) -> tuple[list[str], list[dict[str, Any]], list[dict[str, str]]]:
    """``ids`` completed by code so that no floor of the selection is a dead end: for each outcome
    of the question that no id reads, the first proposed hypothesis that reads it; then, while
    the selection holds fewer distinct pairs than its floor, the next proposed hypothesis on a new
    pair. Above the floor the agent may still leave a pair out with a reason. When the researcher
    refused a selection with words, those words rule and ``ids`` stand as given. Returns the ids,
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
    held = {_pair(by_id[i]) for i in [*chosen, *added]}
    floor = _selection_floor(ws)
    for h in found:
        if len(held) >= floor:
            break
        if _pair(h) not in held:
            held.add(_pair(h))
            added.append(h["id"])
    reasons = {str(d.get("id")): str(d.get("reason") or "") for d in dropped}
    left = [d for d in dropped if str(d.get("id")) not in added]
    advice = [{"id": i, "reason": reasons[i]} for i in added if reasons.get(i)]
    return [*ids, *added], left, advice


def known_gaps(ws: Workspace) -> None:
    """Write on each claim of the student the checks it fails. Such a claim is kept; the failed
    checks stay on its record, in the question and in the gaps of the stage."""
    found = _hypotheses(ws)
    if not any(h.get("origin") == STUDENT for h in found):
        return
    updated = [
        {**h, "known_gaps": hypothesis_problems(h, ws)} if h.get("origin") == STUDENT else h
        for h in found
    ]
    if updated != found:
        ws.put("hypotheses", updated, Actor.code)


def _offered_pairs(ws: Workspace) -> int:
    """How many exposure-outcome pairs of the map the dataset can test (all of them without a
    dataset), among the gaps the researcher chose when they chose some."""
    cells = (ws.get("evidence_map") or {}).get("cells") or []
    chosen = gaps.chosen_cells(ws)
    return sum(
        1
        for c in cells
        if c.get("testable") is not False
        and (chosen is None or (c["exposure"], c["outcome"]) in chosen)
    )


def _wanted_pairs(ws: Workspace) -> int:
    """``hypotheses_min``. It falls to the smallest set when the researcher refused a selection
    with words: the researcher's words rule, and the breadth they gave up is a recorded gap."""
    limits = ws.get("limits") or {}
    asked = limits.get("hypotheses_min", HypothesisSettings().hypotheses_min)
    return MIN_SET if ws.researcher_words(SELECT_SET) else asked


def _min_set(ws: Workspace) -> int:
    """The least number of hypotheses: ``MIN_SET``, capped by the pairs the chosen cells offer
    (one claim per pair), and never below one."""
    return max(1, min(MIN_SET, _offered_pairs(ws)))


def _pool_floor(ws: Workspace) -> int:
    """The least number of distinct pairs the pool holds: ``hypotheses_min``, capped by the pairs
    the dictionary offers."""
    return min(_wanted_pairs(ws), _offered_pairs(ws))


def _selection_floor(ws: Workspace) -> int:
    """The least number of distinct pairs a selection holds: ``hypotheses_min``, capped by the
    pairs of the pool."""
    return min(_wanted_pairs(ws), len({_pair(h) for h in _hypotheses(ws)}))


def breadth_gaps(ws: Workspace) -> list[str]:
    """A selection that holds fewer pairs than ``hypotheses_min`` because the researcher refused
    a selection with words is a gap that quotes them."""
    words = ws.researcher_words(SELECT_SET)
    selected = ws.get("selected_set")
    if not words or selected is None:
        return []
    asked = (ws.get("limits") or {}).get("hypotheses_min", HypothesisSettings().hypotheses_min)
    by_id = {h["id"]: h for h in _hypotheses(ws)}
    held = len({_pair(by_id[i]) for i in selected["ids"] if i in by_id})
    floor = min(asked, _offered_pairs(ws))
    if held >= floor:
        return []
    return [
        f"the selection holds {held} exposure-outcome pairs, fewer than the {floor} that "
        f'hypotheses_min asks, because the researcher wrote: "{words[-1]}"'
    ]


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
    return [
        f"{h['id']}: the claim you stated is kept although it fails this check: {problem}"
        for h in _hypotheses(ws)
        if h.get("origin") == STUDENT and h["id"] in selected["ids"]
        for problem in hypothesis_problems(h, ws)
    ]


def handover_selection(ws: Workspace) -> dict[str, Any] | None:
    """The selection the stage hands over when no valid one exists: the stored ids that exist (all
    hypotheses when none is stored or none exists), the claims of the student first and always
    in, completed like a selection (``with_pairs``), one hypothesis per claim key. The primary
    is the student's claim, else the stored primary when it is in the set, else the first.
    ``None`` when there is no hypothesis."""
    by_id = {h["id"]: h for h in _hypotheses(ws)}
    if not by_id:
        return None
    stored = ws.get("selected_set") or {}
    wanted = list(dict.fromkeys(i for i in stored.get("ids") or [] if i in by_id)) or list(by_id)
    ids: list[str] = []
    keys: set[str] = set()
    wanted, _, _ = with_pairs(ws, with_student(ws, wanted), [])
    for i in wanted:
        if by_id[i]["claim_key"] not in keys:
            keys.add(by_id[i]["claim_key"])
            ids.append(i)
    held = student_ids(ws)
    if held:
        primary = held[0]
    else:
        primary = stored.get("primary") if stored.get("primary") in ids else ids[0]
    return {**stored, "ids": ids, "primary": primary}


def handover_gaps(ws: Workspace) -> list[str]:
    """Every check the selection fails when the stage hands over its best set instead."""
    if not _hypotheses(ws) or (check := check_selected_set(ws)).ok:
        return []
    return [f"the hypothesis set was handed over without a valid selection: {check.reason}"]


def selection_gaps(ws: Workspace) -> list[str]:
    return (
        handover_gaps(ws) + breadth_gaps(ws) + outcome_gaps(ws) + risk_gaps(ws) + student_gaps(ws)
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


def hypothesis_problems(h: dict[str, Any], ws: Workspace) -> list[str]:
    """Why a stored hypothesis is not backed by the map, the cards or the dataset (empty when it
    is)."""
    problems: list[str] = []
    cell = _cell(ws, h["exposure"], h["outcome"])
    off_map = h.get("basis") in _OFF_MAP
    if cell is None and not off_map:
        return [f"the evidence map has no cell {h['exposure']} x {h['outcome']}{_OFF_MAP_HINT}"]
    cards = {c["card_id"] for c in ws.get("cards") or []}
    if cell is not None:
        if outside := [i for i in h["card_ids"] if i not in cell.card_ids]:
            problems.append(
                f"these cards are not in the cell {cell.exposure} x {cell.outcome}: {outside}"
            )
    elif missing := [i for i in h["card_ids"] if i not in cards]:
        problems.append(f"these cards are not stored: {missing}")
    snapshot = ws.get("snapshot")
    if snapshot is not None:
        dictionary = _dictionary(snapshot)
        variables = h["variables"]
        named = {c for key in ("exposure", "outcome", "covariates") for c in variables[key]}
        if unknown := sorted(named - set(dictionary)):
            problems.append(f"these variables are not in the dataset dictionary: {unknown}")
        timeline = Timeline.of_snapshot(snapshot)
        problems += _after_outcome(h, dictionary, timeline)
        problems += column_logic.refusals(variables, dictionary, timeline)
        problems += column_logic.table_refusals(variables, dictionary)
        copies = exposure_listing.near_copies(snapshot, variables["outcome"])
        if near := [f"{c} and {copies[c]}" for c in variables["exposure"] if c in copies]:
            problems.append(
                "these exposure and outcome columns move almost together, so one may be derived "
                f"from the other and the table cannot test the claim: {near}"
            )
        if not variables["exposure"] or not variables["outcome"]:
            problems.append("list the dataset columns of the exposure and of the outcome")
        # a question or theory hypothesis is tested on its own columns, checked above
        if cell is not None and not off_map and not cell.testable:
            problems.append(
                f"the cell {cell.exposure} x {cell.outcome} is not testable with the dataset"
            )
    if not h["confounders"]:
        problems.append(
            "a causal claim holds only as an effect under stated assumptions: name at least one "
            "confounder, a cause of both exposure and outcome that the claim assumes away or "
            "adjusts for"
            if h["claim_type"] == "causal"
            else "name at least one confounder"
        )
    for confounder in h["confounders"]:
        missing = [i for i in confounder["card_ids"] if i not in cards]
        if not confounder["card_ids"] or missing:
            problems.append(
                f"confounder {confounder['name']!r} must cite existing cards"
                + (f"; not found: {missing}" if missing else "")
            )
    falsify = h["falsify"]
    if not falsify["text"].strip():
        problems.append("the falsification text is empty")
    if not falsify["unit"].strip():
        problems.append("the falsification unit is empty")
    if len(falsify["zone"]) != 2:
        problems.append("the falsification zone must have two values")
    empty = [k for k, v in h["draft_estimand"].items() if not str(v).strip()]
    if empty:
        problems.append(f"the draft estimand has empty fields: {empty}")
    return problems + basis_problems(h, ws)


def check_hypotheses(ws: Workspace) -> CheckResult:
    """At least two hypotheses, on as many distinct exposure-outcome pairs as the floor asks,
    each backed, with distinct claims."""
    found = _hypotheses(ws)
    if len(found) < (least := _min_set(ws)):
        return CheckResult(False, f"{len(found)} hypotheses; propose at least {least}")
    problems: list[str] = []
    pairs = {_pair(h) for h in found}
    if len(pairs) < (floor := _pool_floor(ws)):
        problems.append(
            f"{len(pairs)} distinct exposure-outcome pairs; propose hypotheses on at least "
            f"{floor} (hypotheses_min {_wanted_pairs(ws)}, {_offered_pairs(ws)} pairs the "
            "dictionary can test), or call cannot_repair when the question names one exposure"
        )
    keys = [h["claim_key"] for h in found]
    if repeated := sorted({k for k in keys if keys.count(k) > 1}):
        problems.append(f"claim keys are not distinct: {repeated}")
    for h in found:
        if h.get("origin") == STUDENT:
            continue  # the student keeps the claim; its failed checks are known gaps
        problems += [f"{h['id']}: {p}" for p in hypothesis_problems(h, ws)]
    if not problems:
        return CheckResult(True)
    more = len(problems) - _SHOWN_PROBLEMS
    shown = "; ".join(problems[:_SHOWN_PROBLEMS]) + (f"; and {more} more" if more > 0 else "")
    return CheckResult(False, shown)


#: The claims whose column risks were already sent back once, as ``claim_key:kind``. It is kept in
#: the workspace because a guard sees no decision log.
RISKS_SENT_BACK = "risks_sent_back"


def _column_risks(ws: Workspace, stored: dict[str, Any], user: bool) -> str | None:
    """Write the column risks of a hypothesis on it. The first time an agent proposes a claim with
    a risk the proposal is sent back with the reason; the same claim again is kept with the risk
    shown to the researcher. A hypothesis the researcher adds is never sent back."""
    snapshot = ws.get("snapshot")
    if snapshot is None:
        stored["risks"] = []
        return None
    found = column_logic.risks(
        stored["variables"], _dictionary(snapshot), coverage.leaking(snapshot)
    ) + time_order.ceiling_risks(
        stored["variables"], stored["claim_type"], snapshot.get("pair_fitness") or []
    )
    stored["risks"] = [text for _, text in found]
    sent: list[str] = ws.get(RISKS_SENT_BACK) or []
    fresh = [(kind, text) for kind, text in found if f"{stored['claim_key']}:{kind}" not in sent]
    if user or not fresh:
        return None
    ws.put(
        RISKS_SENT_BACK,
        [*sent, *(f"{stored['claim_key']}:{kind}" for kind, _ in fresh)],
        Actor.code,
    )
    return (
        "; ".join(text for _, text in fresh)
        + ". Propose a different exposure or outcome, or propose the same claim again to keep it "
        "with this risk shown to the researcher"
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
    if ws.get("evidence_map") is None:
        return {"error": "the evidence map is not built; call build_map first"}
    cell = _cell(ws, args.exposure, args.outcome)
    if cell is None and args.basis not in _OFF_MAP:
        return {
            "error": f"the evidence map has no cell {args.exposure} x {args.outcome}{_OFF_MAP_HINT}"
        }
    user = actor is Actor.user
    gap = args.basis == HypothesisBasis.gap
    if not user and gap and (refusal := gaps.outside_refusal(ws, args.exposure, args.outcome)):
        return {"error": refusal}
    found = _hypotheses(ws)
    cards = ws.get("cards") or []
    effects = cited_effects(cards, list(args.card_ids), args.exposure, args.outcome)
    support = support_summary(effects, args.prediction, verdicts)
    # a pair off the map was never searched as a cell, so no search shows that it is a gap
    label = contribution_type(cell) if cell is not None else ContributionType.search_limited
    if all_refuted(support) and label in _FROM_CARDS:
        # Every cited effect is answered no, so the cards do not back this claim: the cell's
        # label would describe other claims of the same concept.
        label = ContributionType.search_limited
    stored: dict[str, Any] = {
        "id": f"H{len(found) + 1}",
        "origin": "user" if user else "literature",
        "statement": args.statement,
        "claim_type": args.claim_type,
        "basis": args.basis.value,
        **({"mechanism": mechanism} if (mechanism := args.mechanism.strip()) else {}),
        "exposure": args.exposure,
        "outcome": args.outcome,
        "card_ids": list(args.card_ids),
        "variables": args.variables.model_dump(mode="json"),
        "draft_estimand": args.draft_estimand.model_dump(mode="json"),
        "prediction": args.prediction,
        "falsify": args.falsify.model_dump(mode="json"),
        "confounders": [c.model_dump(mode="json") for c in args.confounders],
        "constructs": [c.model_dump(mode="json") for c in args.constructs],
        "contribution_type": (ContributionType.user_defined if user else label).value,
        "claim_key": claim_key([args.exposure], [args.outcome], args.prediction),
        "prior_effect_range": prior_effect_range(
            cards,
            list(args.card_ids),
            args.exposure,
            args.outcome,
            supported_effects(support),
        ),
        "evidence_support": support,
        "evidence_trail": [
            {
                "cell": {"exposure": args.exposure, "outcome": args.outcome},
                "card_ids": list(args.card_ids),
            }
        ],
        "prior_art": None,
    }
    if problems := hypothesis_problems(stored, ws):
        return {"error": "; ".join(problems)}
    if refusal := _column_risks(ws, stored, user):
        return {"error": refusal}
    same = next((h["id"] for h in found if h["claim_key"] == stored["claim_key"]), None)
    if same:
        return {"error": f"{same} already makes the claim {stored['claim_key']}; propose another"}
    return stored


def record_hypothesis(
    ws: Workspace,
    args: ProposeArgs,
    actor: Actor = Actor.agent,
    verdicts: list[dict[str, Any]] | str | None = None,
) -> dict[str, Any]:
    """Store a hypothesis for a cell of the map, or return the plain reason it is refused. The
    researcher adds one the same way with ``Actor.user``. Without ``verdicts`` no cited effect is
    known to support the claim, so the prior effect range stays empty."""
    stored = _draft(ws, args, actor, verdicts)
    if "error" in stored:
        return stored
    ws.put("hypotheses", [*_hypotheses(ws), stored], actor)
    return {"id": stored["id"], "claim_key": stored["claim_key"]}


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
    return record_hypothesis(ws, args, verdicts=verdicts)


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
    keys = [by_id[i]["claim_key"] for i in dict.fromkeys(ids) if i in by_id]
    if len(set(keys)) != len(keys):
        problems.append("the selected hypotheses must make distinct claims")
    pairs = {_pair(by_id[i]) for i in ids if i in by_id}
    if len(pairs) < (floor := _selection_floor(ws)):
        problems.append(
            f"the selection holds {len(pairs)} distinct exposure-outcome pairs; select "
            f"hypotheses on at least {floor} (every pair proposed, unless the researcher drops one)"
        )
    if primary not in ids:
        problems.append(f"the primary hypothesis {primary!r} must be one of the selected ones")
    return problems + coverage.problems(ws, not_studied, ids)


DIRECTION_WORDS = {
    "> 0": "higher exposure, higher outcome",
    "< 0": "higher exposure, lower outcome",
    "!= 0": "a difference in either direction",
    "≈ 0": "no meaningful difference",
}
#: The most characters of the question the selection words may fill.
_QUESTION_LIMIT = 1800
_PRIOR_ART_TITLE = 60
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


def _why(h: dict[str, Any], limit: int) -> str:
    """The first sentence of the statement when it ends within ``limit`` characters, else empty:
    a sentence is never cut in the middle, and a later sentence (a plan for the analysis) is never
    shown."""
    text = " ".join(str(h.get("statement") or "").split())
    end = re.search(r"[.!?](?:\s|$)", text)
    sentence = text[: end.end()].strip() if end else ""
    return sentence if sentence and len(sentence) <= limit else ""


def _prior_art_label(h: dict[str, Any]) -> str:
    art = h.get("prior_art")
    if art:
        return f"a paper tests it ({_clip(str(art.get('title') or ''), _PRIOR_ART_TITLE)})"
    return str(h.get("contribution_type") or "not set").replace("_", " ")


#: The basis said in a few words; a gap basis is not said, since the chosen gaps say it.
BASIS_WORDS = {
    HypothesisBasis.question: "named in the question",
    HypothesisBasis.theory: "a stated theory",
}
MAP_WORDS = {
    MapLabel.supported_prior: "prior studies agree",
    MapLabel.contested: "prior studies disagree",
    MapLabel.no_prior: "no prior study",
    MapLabel.unmapped: "off the map",
}

#: What the selection says of the covariates: the design stage's code chooses them, whatever this
#: stage's agent named, so the selection never reads an empty list as a fact about the analysis.
COVARIATES_WORDS = "covariates chosen by code at design"


def _chosen_line(h: dict[str, Any], primary: bool, why_limit: int) -> str:
    """One selected hypothesis from its stored fields, by code. The only model words are the first
    sentence of its statement, when that sentence is short."""
    line = (
        f"- {h['id']}{' (primary)' if primary else ''}: {_columns(h, 'exposure')} -> "
        f"{_columns(h, 'outcome')}; expects "
        f"{DIRECTION_WORDS.get(h['prediction'], h['prediction'])}; "
        f"{h.get('claim_type') or 'claim'}; {COVARIATES_WORDS}; prior art: {_prior_art_label(h)}."
    )
    if h.get("origin") == STUDENT:
        line += " This is the claim you stated; it is always selected."
        if problems := hypothesis_problems(h, current_workspace()):
            line += (
                f" It fails these checks: {_clip('; '.join(problems), _STUDENT_PROBLEMS)}. "
                "Approving keeps it with these gaps."
            )
    if support := h.get("evidence_support"):
        line += f" Evidence: {sentence(support)}."
    if basis := BASIS_WORDS.get(h.get("basis")):
        line += f" Basis: {basis}."
    line += f" Map: {MAP_WORDS[map_label(current_workspace(), h)]}."
    if cell := _cell(current_workspace(), h["exposure"], h["outcome"]):
        line += f" Cell: {cell_sentence(cell)}."
    for risk in h.get("risks") or []:
        line += f" Risk: {risk}."
    why = _why(h, why_limit)
    return f"{line} Why: {why}" if why else line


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
    """Each outcome requirement with a testable target that no selected hypothesis reads. Words the
    researcher typed about the selection rule over them, so then none."""
    if ws.researcher_words(SELECT_SET):
        return []
    chosen = [h for h in _hypotheses(ws) if h["id"] in ids]
    found = []
    for need in outcome_needs(ws):
        testable = [c for c in need["columns"] if _outcome_is_testable(ws, c)]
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
    reason, then the targets the review did not study and the columns code lists as candidates or
    leaves out. A selection that reads none of the outcome
    the researcher approved says so first. Long text is cut so the question stays short."""
    ws = current_workspace()
    by_id = {h["id"]: h for h in _hypotheses(ws)}
    reasons = {d.id: d.reason for d in args.dropped}
    ids, _, advice = with_pairs(
        ws, with_student(ws, list(args.ids)), [d.model_dump() for d in args.dropped]
    )
    left_out = [i for i in by_id if i not in ids]
    kept = [
        f"- {a['id']}: kept, because every proposed pair stays unless you drop it. The agent "
        f"would leave it out because: {_clip(a['reason'], 100)}"
        for a in advice
    ]
    entries = [n.model_dump() for n in args.not_studied]
    mismatch = unread_outcomes(ws, ids)
    one = len(outcome_needs(ws)) == 1
    note = (
        [
            f"None of these reads {_whose(need, one, 'you chose')} ({_named(need)})."
            for need in mismatch
        ]
        if mismatch
        else []
    )
    text = ""
    for limit in (140, 80, 0):
        chosen = [
            _chosen_line(by_id[i], i == args.primary, limit)
            if i in by_id
            else f"- {i}: not a proposed hypothesis"
            for i in ids
        ]
        studied_rows, studied_head = coverage.question_rows(ws, entries, ids, 200)
        listed = exposure_listing.question_lines(listing_of(ws, ids), limit * 2)
        shown, shown_studied = len(left_out), len(studied_rows)
        while True:
            rows = [
                f"- {i}: {_columns(by_id[i], 'exposure')} -> {_columns(by_id[i], 'outcome')}. "
                f"Left out because: {_clip(reasons.get(i) or 'no reason given', 100)}"
                for i in left_out[:shown]
            ]
            if more := len(left_out) - shown:
                rows.append(f"- and {more} more left out, not shown here")
            studied = studied_rows[:shown_studied]
            if more := len(studied_rows) - shown_studied:
                studied.append(f"- and {more} more not studied, not shown here")
            text = "\n".join(
                [
                    f"Selected ({len(ids)}), primary {args.primary}:",
                    *note,
                    *chosen,
                    *kept,
                    *([f"Left out ({len(left_out)}):", *rows] if left_out else []),
                    *([studied_head, *studied] if studied_rows else []),
                    *listed,
                ]
            )
            if len(text) <= _QUESTION_LIMIT or shown == shown_studied == 0:
                break
            if shown_studied >= shown:
                shown_studied -= 1
            else:
                shown -= 1
        if len(text) <= _QUESTION_LIMIT:
            break
    return text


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


def _kept_dropped(ws: Workspace, dropped: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """``dropped`` without the claim of the student: no step drops it."""
    held = student_ids(ws)
    return [d for d in dropped if d.get("id") not in held]


def select_guard(action: ActionType, args: dict[str, Any]) -> str | None:
    """A selection that ``check_selected_set`` would refuse is refused before the researcher is
    asked, with the words of that check: a person never approves what code already refuses. A
    selection that reads none of an outcome is sent back the first ``MAX_REFUSALS``
    times."""
    if action.name != SELECT_SET:
        return None
    ws = current_workspace()
    ids, dropped, _ = with_pairs(
        ws,
        with_student(ws, list(args.get("ids") or [])),
        _kept_dropped(ws, list(args.get("dropped") or [])),
    )
    primary = str(args.get("primary") or "")
    problems = _set_problems(ws, ids, primary, dropped, list(args.get("not_studied") or []))
    if problems:
        return "; ".join(problems)
    return _outcome_refusal(current_workspace(), ids)


GUARDS = [select_guard]


def _select_set(ctx: RunContext, args: SelectArgs) -> dict[str, Any]:
    ws = current_workspace()
    ids, dropped, advice = with_pairs(
        ws,
        with_student(ws, list(args.ids)),
        _kept_dropped(ws, [d.model_dump() for d in args.dropped]),
    )
    entries = [n.model_dump() for n in args.not_studied]
    if problems := _set_problems(ws, ids, args.primary, dropped, entries):
        return {"error": "; ".join(problems)}
    left_out, _ = coverage.resolve(ws, entries, ids)
    chosen: dict[str, Any] = {"ids": ids, "primary": args.primary, "dropped": dropped}
    if advice:
        chosen["agent_advice"] = advice
    if left_out:
        chosen["not_studied"] = left_out
    ws.put("selected_set", chosen, Actor.agent)
    ws.put(EXPOSURE_LISTING, listing_of(ws, ids), Actor.code)
    known_gaps(ws)
    return {"ok": True, "ids": ids, "primary": args.primary}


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
    snapshot = current_workspace().get("snapshot")
    if snapshot is None:
        return {"error": "the run has no dataset, so there is no dictionary"}
    timeline = Timeline.of_snapshot(snapshot)
    rows = [
        {k: v for k, v in time_order.column_fields(row, timeline).items() if v is not None}
        for row in _dictionary(snapshot).values()
    ]
    return {"columns": rows, "count": len(rows)}


def hypothesis_tools(literature: Callable[[RunContext], LiteraturePort]) -> list[HarnessTool]:
    propose = Tool(
        "propose_hypothesis",
        "Propose a hypothesis with a basis: gap (a chosen gap cell), question (an exposure or "
        "outcome column the question names; it may sit outside the chosen gaps) or theory (a "
        "mechanism and a falsification text that names its exposure and outcome columns; it "
        "may sit outside the chosen gaps or off the map). Code labels where it sits on the map "
        "and never drops it for that. Code sets the id, the claim key, "
        "the contribution type and the prior effect range. A cell groups several columns, so cite "
        "only cards whose effect is about your own exposure and outcome columns: code counts the "
        "cited effects by direction against your prediction and checks each quote against your "
        "claim. The contribution type is search_limited when every cited quote contradicts the "
        "claim, and the prior effect range holds only quotes that support it. It is refused when "
        "the cell, the cards, the dataset columns, the confounders or the falsification do not "
        "hold. Name no "
        "covariates: code chooses them in the design stage and ignores any named here; a column "
        "measured after the outcome is refused as a covariate.",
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
        "select_set",
        "Select the hypotheses to hand to experiment design and name the primary one. The claim "
        "the student stated (origin student) is always selected by code and counts as one "
        "hypothesis; it is never dropped. The selection holds at least hypotheses_min distinct "
        "exposure-outcome pairs, or every pair proposed when there are fewer. Every proposed "
        "hypothesis you do not select goes in "
        "dropped with a short reason. Every testable target with no hypothesis goes in "
        "not_studied with a short reason: a protocol cell ('exposure label x outcome label') or "
        "a dataset column that is in no concept; one entry may list many targets. Code also lists "
        "every dictionary column that could be an exposure as named, not tested or left out with "
        "a reason, shows the list to the researcher and publishes it; you cannot remove a column "
        "from it, and you may propose a hypothesis on a listed column.",
        SelectArgs,
        _select_set,
        mutates=True,
    )
    columns = Tool(
        "dictionary_columns",
        "Every column of the dataset dictionary in one answer, without paging: column, type, "
        "time (the time axis the dictionary gives, or on a snapshot with a timeline the tier "
        "and whether it is confirmed, proposed or unknown) and role. "
        "Call it first when the run has a dataset, before you choose exposures and outcomes. It "
        "shows no data row.",
        _NoArgs,
        _dictionary_columns,
    )
    return [
        HarnessTool(columns, DICTIONARY_COLUMNS.name),
        HarnessTool(propose, PROPOSE.name),
        HarnessTool(prior_art, CHECK_PRIOR_ART.name),
        HarnessTool(select, SELECT_SET, describe=describe_selection),
    ]
