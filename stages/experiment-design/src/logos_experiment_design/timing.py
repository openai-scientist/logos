"""Whether the timing of the planned set of a hypothesis is confirmed, and the words the plan prints
for it.

Only ``Timeline.precedes`` orders two columns, the order of each exposure and outcome the timeline
leaves open is asked too, and an order nobody confirms holds the claim at an association
(``claim_ceiling``). A tier a model proposed stays a proposal even with a quote; only the
researcher's recorded reply (``tools.timing``) settles the order."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations, product
from typing import Any, NamedTuple

from logos_analysis.finding import agent_expectation
from logos_contract.artifacts import IndexedExperiment
from logos_contract.handoff_dataset import ASSOCIATION, CAUSAL, DESCRIPTIVE, INTERNAL_DIMENSIONS
from logos_contract.handoff_decisions import (
    COLUMN_TIME,
    TIME_TIERS,
    Decision,
    grounded_time,
    in_force,
    settled_order,
)
from logos_engine.decisions import researcher_answer
from logos_engine.harness import Workspace

from logos_experiment_design import adjustment, covariates, ledger, premises, programs
from logos_experiment_design.earlier import carried as carried_answer
from logos_experiment_design.families import ADJUSTING, measures
from logos_experiment_design.workspace import (
    TIMING,
    dataset_timeline,
    dated_before,
    hypotheses_of,
    hypothesis_of,
    mapping,
    timeline_of,
    variables_of,
)

#: The workspace object that holds the researcher's reply.
KEY = TIMING
#: The sources of ``timing_source`` in the plan.
RESEARCHER, NOT_CONFIRMED = "researcher", "not_confirmed"
TIMELINE = "timeline"
#: What the plan says when the timing is not confirmed; a limitation of every verdict that adjusts.
UNCONFIRMED_NOTE = (
    "The timing of the columns is not confirmed. The plan adjusts only for the columns the "
    "timeline orders before the exposure, and the data cannot tell a confounder from a mediator "
    "or a collider, so a verdict that adjusts rests on that order."
)
CONFIRMED_NOTES = {
    RESEARCHER: (
        "The researcher confirmed which columns of the planned set came before the exposure."
    ),
    TIMELINE: "The confirmed timeline orders every column of the planned set before the exposure.",
}
#: The word of a recorded reply that places a column, or an exposure, first.
BEFORE = "before"
#: The word of a recorded reply that places a column after the exposure: the exposure could have
#: changed it.
AFTER = "after"
#: Another word for ``AFTER`` that a reply may still carry; it is read as ``AFTER``, never stored
#: or shown.
CHANGED = "changed"
#: Ranks the order of an exposure and outcome above every column: a p value is never below it.
ORDER_RANK = -1.0
#: What must hold in a pair, beside its time order, for a causal ceiling.
_HOLDING = tuple(name for name in INTERNAL_DIMENSIONS if name != "timing")
CEILING_WORDS = {
    CAUSAL: "The order of the exposure and the outcome is confirmed, so a causal claim is open.",
    ASSOCIATION: (
        "The claim stands as an association at most: the order of the exposure, the outcome and "
        "the columns that matter is not confirmed, or the table limits the pair."
    ),
    DESCRIPTIVE: "The table can only describe this pair; it cannot test an association.",
}


def adjusting_ids(ws: Workspace) -> list[str]:
    """The hypotheses whose program adjusts for covariates: only their verdict depends on timing."""
    programs = mapping(ws, "programs")
    return [
        h["id"]
        for h in hypotheses_of(ws)
        if (programs.get(h["id"]) or {}).get("family") in {f.value for f in ADJUSTING}
    ]


def planned_set(ws: Workspace, hid: str) -> list[str]:
    """The covariates of the main program of ``hid``."""
    return list((mapping(ws, "programs").get(hid) or {}).get("covariates") or [])


class DecisionKind(NamedTuple):
    """A kind of decision the stage takes. ``domain`` is fixed here, never set by a model: a domain
    decision belongs to the researcher and may be asked; a method decision belongs to code and is
    only listed. ``expert_view`` is the sentence a question of this kind prints."""

    domain: bool
    expert_view: str


DECISION_KINDS: dict[str, DecisionKind] = {
    "timing_label": DecisionKind(
        True,
        "Practitioners ask when each column was measured relative to the exposure, and keep out "
        "any column the exposure could have changed.",
    ),
    "family": DecisionKind(False, "The method family follows from the outcome and the estimand."),
    "forks": DecisionKind(False, "Code adds the comparison forks; they are never the verdict."),
    "holm": DecisionKind(False, "The correction for several tests follows from the family."),
    "diagnosis": DecisionKind(False, "The diagnosis runs on the stand-in data by fixed rules."),
}
#: Prefix of the name of a fork that code adds for one column whose timing is not confirmed; a fork
#: of the agent may not take it.
TIMING_FORK = "timing_"
#: The kinds of stored line on a column that no answer settled.
KEPT_KINDS = ("over_limit", "no_answer", "unknown")
#: The kinds of stored line on columns code left out without asking, and the words of the decision.
LEFT_OUT_KINDS = ("untested", "not_tested", "under_bar")
LEFT_OUT = "Left out of the planned set, because the timeline does not place them"
#: The fork that adds every unconfirmed impact column at once, and the kind execution reads it by.
UNCONFIRMED_FORK = f"{TIMING_FORK}unconfirmed_set"
UNCONFIRMED_KIND = "unconfirmed_timing"
#: The kind of the fork that moves one column whose timing is not confirmed; it names the column.
COLUMN_KIND = "unconfirmed_timing_column"
#: The kind of a fork that adds some of those columns, named in its ``columns``.
SUBSET_KIND = "unconfirmed_timing_subset"
#: What the researcher does to reopen a decision code kept; the answer is a typed reply to the lock
#: question.
REOPEN = (
    "To reopen it, answer the lock question with no and type what you know about when the column "
    "was measured; the agent revises the plan."
)


def _given(ws: Workspace, hid: str, name: str) -> bool:
    """Whether some ground already places ``name`` relative to the exposure of ``hid``.

    That ground can be the published timeline, an independently checked passage, or the
    researcher's earlier tier or causal role. Answers given at this stage's timing question
    are tracked separately.
    """
    held = ledger.records(ws)
    if ledger.implied_time(held, name) is not None or _owner_confirmed(held, name):
        return True
    exposure = (hypothesis_of(ws, hid) or {}).get("exposure") or []
    document = grounded_time(held, name)
    if (
        document is not None
        and document.status == "standing"
        and document.value in (BEFORE, AFTER)
        and exposure
        and set(exposure).issubset(exposures_for(ws, name))
    ):
        return True
    timeline = dataset_timeline(ws)
    return bool(exposure) and all(
        timeline.precedes(name, e) or timeline.precedes(e, name) for e in exposure
    )


#: The stages before this one in a run: the dataset stage owns when a column was recorded, and
#: the hypothesis stage records the orders the researcher states in their own words.
_EARLIER_STAGES = ("dataset", "hypothesis")


def _owner_confirmed(held: list[Decision], name: str) -> bool:
    """Whether the order in force of ``name`` is a tier the researcher confirmed in an earlier
    stage of this run. This stage's own answers are the timing question's (it is asked once),
    and an answer of the researcher in an earlier stage is theirs whether the Platform handed it
    on as carried from this run or from an earlier one: asking the same column again is what the
    researcher already answered upstream. A "cannot tell" places nothing, so it gives no column
    (``answered_cannot_tell`` keeps it out of the question instead)."""
    found = in_force(held, COLUMN_TIME, name)
    return (
        found is not None
        and (found.by, found.status) == ("researcher", "confirmed")
        and found.stage in _EARLIER_STAGES
        and found.value in TIME_TIERS
    )


def answered_cannot_tell(held: list[Decision], name: str) -> bool:
    """Whether the researcher answered that they cannot tell when ``name`` was recorded, in any
    stage or an earlier run. The column is not asked again; its order stays whatever is in force,
    an agent's proposal at most, so the claim stays held at its ceiling (``cannot_tell``)."""
    found = researcher_answer(held, COLUMN_TIME, name)
    return found is not None and found.value not in TIME_TIERS


def cannot_tell(ws: Workspace, hid: str) -> list[str]:
    """The columns of ``hid`` whose order is a premise of the claim (``impact_of``) and that the
    researcher said they cannot place: a stated limit of the plan."""
    held = ledger.records(ws)
    return [n for n in impact_of(ws, hid) if answered_cannot_tell(held, n)]


def p_values(ws: Workspace, hid: str) -> dict[str, float]:
    """The p value of the relation of each screened column with the exposure of ``hid``."""
    record = covariates.record_of(ws, hid)
    return {**(record.get("not_before_tested") or {}), **(record.get("tested") or {})}


def _listed(ws: Workspace, h: dict[str, Any]) -> set[str]:
    """The columns a hypothesis lists besides its ends: its covariates, the columns of the rivals
    the hypothesis stage named and the columns the screen of its exposure tested."""
    rivals = (h.get("inquiry") or {}).get("rivals") or []
    return {
        *(h.get("covariates") or []),
        *(c for r in rivals for c in r.get("columns") or []),
        *p_values(ws, h["id"]),
    }


def exposure_groups(ws: Workspace, column: str) -> list[list[str]]:
    """The exposures an order of ``column`` is read against, one group for each hypothesis that
    lists it (or has it as its outcome). A record of an order names no exposure. When no
    hypothesis lists the column, the one exposure of the plan if it has only one; else none, and
    the order stays open (``orders_unread`` says why)."""
    hypotheses = [h for h in hypotheses_of(ws) if h.get("exposure")]
    found = {
        tuple(sorted(h["exposure"]))
        for h in hypotheses
        if column not in h["exposure"]
        and (column in _listed(ws, h) or column in (h.get("outcome") or []))
    }
    if not found:
        every = {tuple(sorted(h["exposure"])) for h in hypotheses}
        found = {e for e in every if column not in e} if len(every) == 1 else set()
    return [list(e) for e in sorted(found)]


def exposures_for(ws: Workspace, column: str) -> list[str]:
    """The exposures an order of ``column`` is read against (``exposure_groups``), flat."""
    return list(dict.fromkeys(e for group in exposure_groups(ws, column) for e in group))


def column_orders(ws: Workspace) -> tuple[list[list[str]], list[list[str]]]:
    """The orders the records settle for the columns on a ground a reader can see, as pairs
    ``[column, exposure]`` (the column came before the exposure) and ``[exposure, column]`` (the
    exposure could have changed it), each against the exposures it is read against."""
    held = ledger.records(ws)
    before: list[list[str]] = []
    after: list[list[str]] = []
    for column in dict.fromkeys(r.subject for r in held if r.kind == COLUMN_TIME):
        found = grounded_time(held, column) or ledger.implied_time(held, column)
        if found is None:
            continue
        for exposure in exposures_for(ws, column):
            if found.value == "before":
                before.append([column, exposure])
            elif found.value == "after":
                after.append([exposure, column])
    return before, after


def orders_unread(ws: Workspace) -> dict[str, str]:
    """The columns with an order the records settle that no exposure reads it against, each with
    why. The order is kept and stays open until it is said against which exposure it holds."""
    held = ledger.records(ws)
    ends = {
        c
        for h in hypotheses_of(ws)
        for c in (*(h.get("exposure") or []), *(h.get("outcome") or []))
    }
    return {
        column: (
            f"your answer on when {column} was recorded names no exposure, and no hypothesis "
            f"lists {column}, so it is read against none of the exposures of this plan"
        )
        for column in dict.fromkeys(r.subject for r in held if r.kind == COLUMN_TIME)
        if column not in ends
        and (grounded_time(held, column) or ledger.implied_time(held, column)) is not None
        and not exposures_for(ws, column)
    }


def candidates_of(ws: Workspace, hid: str) -> list[str]:
    """The columns of the wide set of ``hid`` that the published timeline does not place."""
    program = mapping(ws, "programs").get(hid)
    if program is None:
        return []
    return [name for name in adjustment.wide_set(ws, program) if not _given(ws, hid, name)]


def impact_of(ws: Workspace, hid: str) -> dict[str, float]:
    """The open columns of ``hid``: the candidates whose order with the exposure is a premise of
    the claim by an agent's judgment of their role (``ledger.bears_on_both``: the parts tie the
    column to both ends, or the role is contested or cannot tell) or by the ground the exploration
    rows give it (``premises``), each with the p value of its relation with the exposure, which
    ranks the question and is shown as evidence (1.0 when no screen tested it). A p value picks no
    column. A column the main program adjusts for on an order only an agent proposed, with no
    ground a reader can see, is open too: the adjustment rests on that order, so the answer
    under each order is locked beside it, whatever role the agent gave the column."""
    seen = p_values(ws, hid)
    entered = premises.entering(ws, hid)
    proposed = _agent_ordered(ws, hid)
    return {
        n: seen.get(n, 1.0)
        for n in candidates_of(ws, hid)
        if n in entered or n in proposed or ledger.bears_on_both(ws, hid, n)
    }


def adjusting_family_fits(ws: Workspace, hid: str) -> bool:
    """Whether some family that adjusts for covariates fits the outcome and the exposure of
    ``hid`` in the dictionary (an ordinal outcome also through a score). None does when the program
    compares three or more exposure levels: the release check refuses covariates there."""
    if covariates.compares_many_levels(ws, hid):
        return False
    hypothesis = hypothesis_of(ws, hid) or {}
    rows = variables_of(ws)
    outcome = rows.get((hypothesis.get("outcome") or [None])[0])
    exposure = rows.get((hypothesis.get("exposure") or [None])[0])
    return any(
        entry["adjusts_for_covariates"]
        for found in measures(outcome, exposure).values()
        for entry in found
    )


def unadjusted_columns(ws: Workspace, hid: str) -> list[str]:
    """The columns related to the exposure of ``hid`` that the timeline does not place and that a
    program whose family does not adjust leaves unadjusted; empty with a family that adjusts."""
    program = mapping(ws, "programs").get(hid)
    if program is None or program.get("family") in {f.value for f in ADJUSTING}:
        return []
    return list(impact_of(ws, hid))


def unadjusted_notes(ws: Workspace, hid: str) -> list[str]:
    """What the plan says of the columns related to the exposure that a timeline does not place
    when the family of ``hid`` does not adjust. The estimate is not adjusted for them and the claim
    stays an association. When a family that adjusts fits, the note proposes it: a statistical
    relation does not say whether a column is a confounder, a mediator or a collider, so the agent
    or the researcher decides. Empty with a family that adjusts, or without such columns."""
    program = mapping(ws, "programs").get(hid)
    if not (impact := unadjusted_columns(ws, hid)) or program is None:
        return []
    proposal = (
        f" A family that adjusts ({', '.join(sorted(f.value for f in ADJUSTING))}) fits these "
        "variables and is proposed if the agent or the researcher judges the columns to be "
        "common causes; the relation alone does not say so."
        if adjusting_family_fits(ws, hid)
        else ""
    )
    return [
        f"The estimate is not adjusted for {', '.join(impact)}: they are related to "
        f"{', '.join(program.get('exposure') or [])}, the timeline does not place them, and the "
        f"family {program.get('family')} does not adjust, so the claim stays an association."
        + proposal
    ]


def untested_columns(ws: Workspace, hid: str) -> dict[str, str]:
    """The candidates of ``hid`` whose relation with the exposure no screen gave because it could
    not run, each with why. They are neither related nor unrelated: nobody knows."""
    record = covariates.record_of(ws, hid)
    failed, late = record.get("failed"), record.get("not_before_failed") or {}
    seen = p_values(ws, hid)
    return {
        name: late.get(name) or failed
        for name in candidates_of(ws, hid)
        if name not in seen and (name in late or failed)
    }


def unscreened_columns(ws: Workspace, hid: str) -> dict[str, str]:
    """The candidates of ``hid`` that no screen tested although none failed, each with why. Nobody
    knows whether they relate to the exposure, and they could not adjust either way, so they do
    not hold the claim at an association."""
    seen, failed = p_values(ws, hid), untested_columns(ws, hid)
    return {
        name: covariates.not_tested_reason(ws, hid, name)
        for name in candidates_of(ws, hid)
        if name not in seen and name not in failed
    }


def words_of(ws: Workspace, hid: str) -> dict[str, str]:
    """The word the researcher gave for each column other than an end of ``hid``, ``before`` or
    ``after``, from the order in force of the column when it is the researcher's: wherever they
    said it, at this question, at the lock or in their own words. Whether the plan matches it is
    read from the plan (``settled``)."""
    hypothesis = hypothesis_of(ws, hid) or {}
    ends = {*(hypothesis.get("exposure") or []), *(hypothesis.get("outcome") or [])}
    columns = dict.fromkeys(r.subject for r in ledger.records(ws) if r.kind == COLUMN_TIME)
    return {
        c: word
        for c in columns
        if c not in ends and (word := ledger.researcher_tier(ws, c)) is not None
    }


def settled(ws: Workspace, hid: str) -> set[str]:
    """The columns of ``hid`` whose recorded answer the plan matches as it stands now: a column
    placed before the exposure is in the set the plan adjusts for, and a column the exposure could
    have changed is outside it. The set is the program's covariates and, for a causal claim with
    a diagram, the adjustment set of that diagram too. A drawing or a program that moves a column
    changes the result; the answer itself never changes."""
    planned = set(planned_set(ws, hid))
    dag = mapping(ws, "dags").get(hid)
    drawn = set(dag.get("adjustment_set") or []) if dag else planned
    return {
        name
        for name, word in words_of(ws, hid).items()
        if (name in planned & drawn if word == BEFORE else name not in planned | drawn)
    }


def held_in_plan(ws: Workspace, hid: str, name: str) -> bool:
    """Whether the plan of ``hid`` adjusts for ``name`` now: its program, or its diagram."""
    dag = mapping(ws, "dags").get(hid) or {}
    return name in planned_set(ws, hid) or name in (dag.get("adjustment_set") or [])


def unsettled(ws: Workspace, hid: str) -> list[str]:
    """The columns related to the exposure of an adjusting ``hid`` that no recorded answer settles
    now, strongest relation first. Before the question is put, only the columns that entered the
    main design as stated premises (``premises``): the design without each is locked whether or
    not anyone was asked."""
    if hid not in adjusting_ids(ws):
        return []
    impact, done = impact_of(ws, hid), settled(ws, hid)
    if ws.get(KEY) is None:
        entered = {*premises.entering(ws, hid), *_agent_ordered(ws, hid)}
        impact = {n: p for n, p in impact.items() if n in entered}
    return sorted((n for n in impact if n not in done), key=lambda n: (impact[n], n))


def unconfirmed_columns(ws: Workspace, hid: str) -> list[str]:
    """The columns that the wide set of ``hid`` adds over its planned set, whose timing the
    student has not settled (unknown, only proposed in the timeline, or an answer the plan does not
    match) and that the screen found related to the exposure. They are the columns whose
    adjustment can flip the verdict."""
    planned = set(planned_set(ws, hid))
    done = settled(ws, hid)
    return [name for name in impact_of(ws, hid) if name not in planned and name not in done]


class Ranked(NamedTuple):
    column: str
    p_value: float  # the smallest across the hypotheses; ranks the question, never printed
    hypotheses: list[str]


def order_key(exposure: str, outcome: str) -> str:
    """The name of the line that asks the order of one exposure and outcome."""
    return f"{exposure} before {outcome}"


def open_orders(ws: Workspace) -> list[Ranked]:
    """One entry per exposure and outcome of a selected hypothesis that neither the timeline nor
    a decision record in force orders on a ground a reader can see (``settled_order``: the
    researcher's word, or a passage an independent reading agrees with). An order settled once is
    not asked again."""
    timeline = dataset_timeline(ws)
    held = ledger.records(ws)
    found: dict[str, Ranked] = {}
    for h in hypotheses_of(ws):
        for exposure, outcome in product(h["exposure"], h["outcome"]):
            if timeline.precedes(exposure, outcome) or timeline.precedes(outcome, exposure):
                continue
            if settled_order(held, exposure, outcome) is not None:
                continue
            key = order_key(exposure, outcome)
            old = found.get(key)
            found[key] = Ranked(key, ORDER_RANK, [*(old.hypotheses if old else []), h["id"]])
    return sorted(found.values(), key=lambda r: r.column)


def told_dataset_cannot_tell(ws: Workspace, first: str, second: str) -> bool:
    """Whether the researcher said at the data step that they cannot tell which of the two columns
    was recorded first (the timeline holds their ``unknown`` for the pair, whichever column the
    question was put against). It is an answer: the order stays open, a stated limit, and the
    columns are not asked again."""
    claim = dataset_timeline(ws).relative_time(first, second)
    return claim is not None and claim.source == "researcher" and claim.status == "unknown"


def cannot_place_orders(ws: Workspace) -> set[str]:
    """The open orders whose outcome the researcher said they cannot place, in this stage or at
    the data step: each stays open, a stated limit, and is not asked again."""
    held = ledger.records(ws)
    return {
        order_key(exposure, outcome)
        for h in hypotheses_of(ws)
        for exposure, outcome in product(h["exposure"], h["outcome"])
        if answered_cannot_tell(held, outcome) or told_dataset_cannot_tell(ws, exposure, outcome)
    }


def ranked_columns(ws: Workspace) -> list[Ranked]:
    """The lines of the question: every open order of an exposure and outcome first, then one entry
    per column with impact on some adjusting hypothesis, lowest p value first. Code computes the
    rank; a model plays no part in it. A column the researcher said they cannot place is not
    asked again: it stays open, a stated limit (``cannot_tell``)."""
    found: dict[str, Ranked] = {}
    held = ledger.records(ws)
    adjusting = adjusting_ids(ws)
    for hid in adjusting:
        # a column the plan adjusts for on nobody's confirmed order is asked too, after the ones
        # the screen ranks: ``1.0`` is no p value, it only puts them last
        unconfirmed = dict.fromkeys(_agent_ordered(ws, hid), 1.0)
        exposure = hypothesis_of(ws, hid)["exposure"]
        for name, p in {**unconfirmed, **impact_of(ws, hid)}.items():
            if answered_cannot_tell(held, name) or any(
                told_dataset_cannot_tell(ws, name, e) for e in exposure
            ):
                continue
            old = found.get(name)
            found[name] = Ranked(
                name, min(p, old.p_value) if old else p, [*(old.hypotheses if old else []), hid]
            )
    # a hypothesis whose family does not adjust is asked too when its exposure is related to a
    # column nobody placed that no adjusting hypothesis asks: the answer may change the family
    asked = set(found)
    for h in hypotheses_of(ws):
        if h["id"] in adjusting:
            continue
        for name, p in impact_of(ws, h["id"]).items():
            if (
                name in asked
                or answered_cannot_tell(held, name)
                or any(told_dataset_cannot_tell(ws, name, e) for e in h["exposure"])
            ):
                continue
            old = found.get(name)
            held_by = [*(old.hypotheses if old else []), h["id"]]
            found[name] = Ranked(name, min(p, old.p_value) if old else p, held_by)
    unplaced = cannot_place_orders(ws)
    orders = [item for item in open_orders(ws) if item.column not in unplaced]
    return [*orders, *sorted(found.values(), key=lambda r: (r.p_value, r.column))]


def timing_of(ws: Workspace, hid: str) -> tuple[bool, str]:
    """Whether the timing of the planned set of ``hid`` is confirmed, and by whom. It is confirmed
    when the researcher answered every column of the wide set that the screen found related to the
    exposure and the timeline does not place (a column the plan does not match is named apart by
    ``plan_differs``, so an answer is never read as not given); or when the timeline places every
    column of a planned set that is not empty. A tier a model proposed confirms nothing."""
    impact = impact_of(ws, hid)
    if impact:
        answered = set(words_of(ws, hid))
        return (True, RESEARCHER) if set(impact) <= answered else (False, NOT_CONFIRMED)
    planned = planned_set(ws, hid)
    if planned and all(_given(ws, hid, name) for name in planned):
        return True, TIMELINE
    return False, NOT_CONFIRMED


def plan_differs(ws: Workspace, hid: str) -> list[str]:
    """The columns related to the exposure of ``hid`` that the researcher answered and that the
    plan does not match as it stands: a column placed before the exposure that the plan does not
    adjust for, or one the exposure could have changed that it still adjusts for."""
    done = settled(ws, hid)
    return sorted(c for c in impact_of(ws, hid) if c in words_of(ws, hid) and c not in done)


def _order_confirmed(ws: Workspace, hypothesis: dict[str, Any]) -> bool:
    """Whether every exposure of the hypothesis came before every outcome: on the timeline, or by
    the researcher's recorded reply."""
    timeline = timeline_of(ws)
    pairs = list(product(hypothesis["exposure"], hypothesis["outcome"]))
    return bool(pairs) and all(timeline.precedes(e, o) for e, o in pairs)


def claim_ceiling(ws: Workspace, hid: str) -> str | None:
    """How far the claim of ``hid`` can go. A snapshot that states no pair lowers nothing when the
    order of exposure and outcome is confirmed (None) and holds the claim at an association when
    it is not. A pair the dataset stage can only describe stays there. Otherwise the claim is
    causal only when the order
    of exposure and outcome is confirmed, every column the question listed is settled, the screens
    of the columns that matter ran and the other dimensions of the pair hold; anything else, a
    not-knowing above all, is an association. A hypothesis whose family does not adjust is never
    asked about its columns, so a column related to its exposure that no one placed keeps it at an
    association (the program is refused unless no family that adjusts fits its variables)."""
    hypothesis = hypothesis_of(ws, hid)
    rows = (ws.get("snapshot") or {}).get("pair_fitness") or []
    if hypothesis is None:
        return None
    if not rows:
        return None if _order_confirmed(ws, hypothesis) else ASSOCIATION
    pairs = [
        p
        for p in rows
        if p["exposure"] in hypothesis["exposure"] and p["outcome"] in hypothesis["outcome"]
    ]
    if any(p["claim_ceiling"] == DESCRIPTIVE for p in pairs):
        return DESCRIPTIVE
    record = covariates.record_of(ws, hid)
    if (
        pairs
        and _order_confirmed(ws, hypothesis)
        and not record.get("failed")
        and not record.get("not_before_failed")
        and set(impact_of(ws, hid)) <= settled(ws, hid)
        and all(p[name]["status"] == "ok" for p in pairs for name in _HOLDING)
    ):
        return CAUSAL
    return ASSOCIATION


def ceiling_words(ceiling: str) -> str:
    """The sentence the plan prints for the ceiling of one hypothesis."""
    return CEILING_WORDS[ceiling]


def timing_forks(ws: Workspace, hid: str) -> list[dict[str, Any]]:
    """The comparison forks of ``hid`` for its columns of open order: each moved alone
    (``single_forks``), all added (``unconfirmed_fork``) and the other placements
    (``subset_forks``)."""
    return [*single_forks(ws, hid), *unconfirmed_fork(ws, hid), *subset_forks(ws, hid)]


def single_forks(ws: Workspace, hid: str) -> list[dict[str, Any]]:
    """The comparison forks of ``hid`` for the columns it keeps at the code default without the
    researcher's confirmation: the planned set with that one column moved. A set equal to the
    main program's or to another comparison is left out."""
    program = mapping(ws, "programs").get(hid)
    if program is None:
        return []
    columns = unsettled(ws, hid)
    main = list(program.get("covariates") or [])
    seen = [main, *(f["program"].covariates for f in adjustment.comparison_forks(ws, hid))]
    found: list[dict[str, Any]] = []
    taken: list[list[str]] = []
    for name in columns:
        moved = [c for c in main if c != name] if name in main else [*main, name]
        # a column taken out is kept even when another comparison has the same set (the planned
        # set with only that column, against no adjustment): execution finds it by its kind
        others = [main, *taken] if name in main else seen
        if any(sorted(moved) == sorted(other) for other in others):
            continue
        seen.append(moved)
        taken.append(moved)
        change = (
            f"Comparison added by code: {name} taken out of the planned set."
            if name in main
            else f"Comparison added by code: {name} added to the planned set."
        )
        row = {
            **program,
            "experiment_id": f"{hid}-fork-{TIMING_FORK}{name}",
            "plan_section": f"Hypothesis {hid} robustness",
            "role": "exploratory",
            "covariates": moved,
        }
        fork = programs.with_rule(row, mapping(ws, "decision_rules").get(hid))
        found.append(
            {
                "name": f"{TIMING_FORK}{name}",
                "change": change,
                "program": IndexedExperiment.model_validate(fork),
                adjustment.COMPARISON: COLUMN_KIND,
                "column": name,
            }
        )
    return found


#: Up to this many columns of open order, every set of them has its locked comparison (at most
#: eight programs with the main one); above it, the set the agent's proposals expect, each set
#: one column away from it, all of them and the plan with no adjustment, and the finding names
#: the reply sets that select no locked answer.
EVERY_SUBSET_UP_TO = 3


def _expected_before(ws: Workspace, hid: str, columns: list[str]) -> list[str]:
    """The columns the agent's proposals expect before the exposure: its role of each for the
    pair, else its tier (``logos_analysis.finding.agent_expectation``)."""
    hypothesis = hypothesis_of(ws, hid) or {}
    held = ledger.records(ws)
    exposure, outcome = hypothesis.get("exposure") or [], hypothesis.get("outcome") or []
    return [c for c in columns if agent_expectation(held, exposure, outcome, c)[0] == BEFORE]


def subset_forks(ws: Workspace, hid: str) -> list[dict[str, Any]]:
    """The comparison forks that place the open columns of ``hid`` (``unsettled``, in the planned
    set or out of it) other than the main program, one column alone and all of them added do, so
    that each set of replies about their order selects a locked answer: every placement up to
    ``EVERY_SUBSET_UP_TO`` columns; above it the placement the agent's proposals expect and each
    placement one column away from it. The singles and the full set are ``timing_forks`` and
    ``unconfirmed_fork``; the plan with no adjustment is a comparison of ``adjustment``. A column
    whose order stands as a stated premise (``ledger.standing_orders``) keeps its place here: its
    own single comparison moves it, so a placement never mixes it with an open order."""
    program = mapping(ws, "programs").get(hid)
    standing = set(ledger.standing_orders(ws, hid))
    opened = [c for c in unsettled(ws, hid) if c not in standing]
    if (
        program is None
        or len(opened) < 2
        or program.get("family") not in {f.value for f in ADJUSTING}
    ):
        return []
    main = list(program.get("covariates") or [])
    fixed = [c for c in main if c not in opened]
    if len(opened) <= EVERY_SUBSET_UP_TO:
        sizes = range(len(opened) + 1)
        placements = [list(s) for size in sizes for s in combinations(opened, size)]
    else:
        expected = _expected_before(ws, hid, opened)
        placements = [expected]
        for moved in opened:
            away = [c for c in expected if c != moved]
            placements.append(away if moved in expected else [*expected, moved])
    others = [*single_forks(ws, hid), *unconfirmed_fork(ws, hid)]
    taken = [sorted(main), *(sorted(f["program"].covariates) for f in others)]
    found = []
    for before in placements:
        covs = [*fixed, *(c for c in opened if c in before)]
        if sorted(covs) in taken:
            continue
        taken.append(sorted(covs))
        moved = sorted(set(covs) ^ set(main))
        name = f"{TIMING_FORK}set_{'_'.join(moved)}"
        row = {
            **program,
            "experiment_id": f"{hid}-fork-{name}",
            "plan_section": f"Hypothesis {hid} robustness",
            "role": "exploratory",
            "covariates": covs,
        }
        fork = programs.with_rule(row, mapping(ws, "decision_rules").get(hid))
        placed = ", ".join(c for c in opened if c in before) or "no column of open order"
        found.append(
            {
                "name": name,
                "change": f"Comparison added by code: {placed} adjusted for, the other columns "
                "of open order left out.",
                "program": IndexedExperiment.model_validate(fork),
                adjustment.COMPARISON: SUBSET_KIND,
                "columns": moved,
            }
        )
    return found


def unconfirmed_fork(ws: Workspace, hid: str) -> list[dict[str, Any]]:
    """The one comparison fork that adds every unconfirmed impact column of ``hid`` to its planned
    set (none when it has none). Execution judges it under the locked table and withholds a
    ``supported`` verdict that it does not bear out. It is kept even when its set equals another
    comparison's, because execution finds it by its kind."""
    program = mapping(ws, "programs").get(hid)
    columns = unconfirmed_columns(ws, hid)
    if program is None or not columns or program.get("family") not in {f.value for f in ADJUSTING}:
        return []  # a family that cannot adjust gains nothing from added covariates
    row = {
        **program,
        "experiment_id": f"{hid}-fork-{UNCONFIRMED_FORK}",
        "plan_section": f"Hypothesis {hid} robustness",
        "role": "exploratory",
        "covariates": [*(program.get("covariates") or []), *columns],
    }
    fork = programs.with_rule(row, mapping(ws, "decision_rules").get(hid))
    return [
        {
            "name": UNCONFIRMED_FORK,
            "change": (
                "Comparison added by code: every column whose timing is not confirmed and that "
                f"relates to the exposure is added to the planned set ({', '.join(columns)})."
            ),
            "program": IndexedExperiment.model_validate(fork),
            adjustment.COMPARISON: UNCONFIRMED_KIND,
        }
    ]


def code_forks(ws: Workspace, hid: str) -> list[dict[str, Any]]:
    """Every fork code adds to ``hid``, each set computed once: the wide comparison is left out
    when the fork of the unconfirmed columns adjusts for the same set, which execution finds by
    its kind."""
    timed = timing_forks(ws, hid)
    same = [sorted(f["program"].covariates) for f in timed if f["name"] == UNCONFIRMED_FORK]
    return [
        *(
            f
            for f in adjustment.code_forks(ws, hid)
            if f["name"] != adjustment.WIDE_ADJUSTMENT
            or sorted(f["program"].covariates) not in same
        ),
        *timed,
    ]


def _fork_names(ws: Workspace, hid: str) -> set[str]:
    return {fork["name"] for fork in timing_forks(ws, hid)}


def _comparison_words(name: str, forks: set[str]) -> str:
    """What the plan has for ``name`` among the comparison forks ``forks``, in words: the fork is
    left out when its set equals the main program's or another comparison's."""
    fork = f"{TIMING_FORK}{name}"
    return f"added the comparison {fork}" if fork in forks else "no separate comparison holds it"


def _unmatched_lines(ws: Workspace, hid: str) -> list[dict[str, str]]:
    """One line per column whose recorded answer the plan does not match now. Each is written when
    it is read, so that a line never outlives the diagram or the program it describes."""
    dag = mapping(ws, "dags").get(hid)
    nodes = {node["name"] for node in (dag or {}).get("nodes") or []}
    exposure = " or ".join((hypothesis_of(ws, hid) or {}).get("exposure") or []) or "the exposure"
    done = settled(ws, hid)
    forks = _fork_names(ws, hid)
    lines = []
    for name, word in words_of(ws, hid).items():
        if name in done:
            continue
        found = (
            f"The researcher placed {name} before {exposure}, and the plan does not adjust for it"
            if word == BEFORE
            else f"The researcher said {exposure} could have changed {name}, and the plan still "
            "adjusts for it"
        )
        if word == BEFORE and dag is not None and name not in nodes:
            reason = (
                "The claim is causal and its diagram has no node for the column; the diagram is "
                "drawn by the agent, so code does not add one."
            )
        else:
            reason = (
                "The agent's diagram or program holds the column on the other side of the answer, "
                "and code does not move it, so the plan does not follow the researcher's answer "
                "for it."
            )
        lines.append(
            {
                "kind": "diagram" if dag is not None else "program",
                "column": name,
                "decision": f"{found}; {_comparison_words(name, forks)}.",
                "reason": reason,
                "reopen": REOPEN,
            }
        )
    return lines


def _kept_words(ws: Workspace, hid: str, name: str, forks: set[str]) -> str:
    """The decision on a column no answer settled, read from the plan of ``hid`` as it stands."""
    where = "in" if held_in_plan(ws, hid, name) else "out of"
    return (
        f"Kept {name} {where} the planned set and {_comparison_words(name, forks)}; its timing is "
        "not confirmed."
    )


def _read_line(
    ws: Workspace, hid: str, line: dict[str, Any], forks: set[str]
) -> dict[str, str] | None:
    """A stored line as the plan of ``hid`` stands now; None when no column it describes is left.
    A column code left out and the plan adjusts for now (the researcher placed it, or the agent
    chose it) is no longer left out, so the line stops naming it."""
    row = {key: value for key, value in line.items() if key not in ("hypotheses", "names")}
    # the records of the researcher's answers own the timing: a line stored when the question was
    # asked stops naming a column or an order they have placed since
    if line["kind"] in KEPT_KINDS and ledger.researcher_tier(ws, line["column"]) is not None:
        return None
    if line["kind"] == "order":
        first, _, second = line["column"].partition(" before ")
        if timeline_of(ws).precedes(first, second):
            return None
    if line["kind"] in KEPT_KINDS:
        return {**row, "decision": _kept_words(ws, hid, line["column"], forks)}
    if line["kind"] in LEFT_OUT_KINDS and line.get("names"):
        out = [name for name in line["names"] if not held_in_plan(ws, hid, name)]
        if not out:
            return None
        if len(out) < len(line["names"]):
            listed = ", ".join(out)
            return {**row, "column": listed, "decision": f"{LEFT_OUT}: {listed}."}
    return row


def decided_by_code(ws: Workspace, hid: str) -> list[dict[str, str]]:
    """The decisions code kept for ``hid`` without asking, each with the reason and how to reopen
    it: the lines of the stored record that name ``hid``, then the answers the plan does not
    match now. A line on a column no answer settled stores only its reason, and its decision is
    written when it is read."""
    forks = _fork_names(ws, hid)
    return [
        *(
            read
            for line in (ws.get(KEY) or {}).get("decided_by_code") or []
            if hid in line["hypotheses"] and (read := _read_line(ws, hid, line, forks))
        ),
        *_unmatched_lines(ws, hid),
    ]


def timing_entry(ws: Workspace, hid: str) -> dict[str, Any]:
    """The fields the plan keeps in the robustness entry of ``hid``: the timing status and, when
    code kept a decision without asking, the list of them (left out otherwise, so a plan without
    one keeps its hash). ``timing_unconfirmed`` names the columns that the verdict rule of
    execution adds to the planned set, and ``timing_cannot_tell`` the columns the researcher said
    they cannot place; each is left out when there are none."""
    confirmed, source = timing_of(ws, hid)
    kept = decided_by_code(ws, hid)
    columns = unconfirmed_columns(ws, hid)
    ceiling = claim_ceiling(ws, hid)
    # the columns whose word is the researcher's earlier answer, used again without asking, with
    # where it was given: kept apart from an answer given in this run
    hypothesis = next((h for h in hypotheses_of(ws) if h["id"] == hid), {})
    mine = {*_researcher_words(ws, hid), *(hypothesis.get("outcome") or [])}
    carried = {
        column: used["where"] for column in sorted(mine) if (used := carried_answer(ws, column))
    }
    return {
        "timing_confirmed": confirmed,
        "timing_source": source,
        # absent when the plan matches every answer, so such a plan keeps its hash
        **({"timing_plan_differs": differs} if (differs := plan_differs(ws, hid)) else {}),
        **({"timing_carried": carried} if carried else {}),
        # the researcher's word for each column they placed against the exposure, so the next
        # stage reads their answer and not only the dictionary; left out when they gave none
        **({"timing_answers": said} if (said := _researcher_words(ws, hid)) else {}),
        **({"timing_unconfirmed": columns} if columns else {}),
        # a stated limit: the columns whose order the researcher said they cannot tell, so their
        # order stays unconfirmed and they are not asked again
        **({"timing_cannot_tell": unsure} if (unsure := cannot_tell(ws, hid)) else {}),
        # the columns the plan adjusts for on the agent's own reason for their order, with the
        # reason: the researcher did not confirm that order
        **({"timing_agent_order": ordered} if (ordered := _agent_ordered(ws, hid)) else {}),
        # the role of each adjusted column, who gave it, on what ground, and whether its order
        # with the exposure is confirmed
        **({"covariate_grounds": roles} if (roles := covariate_grounds(ws, hid)) else {}),
        # each column fixed before the exposure read against the criterion of a common cause,
        # with the method and its limit
        **({"premise_grounds": read} if (read := premises.plan_entry(ws, hid)) else {}),
        **({"code_decided": kept} if kept else {}),
        **({"claim_ceiling": ceiling} if ceiling else {}),
    }


def _agent_ordered(ws: Workspace, hid: str) -> dict[str, str]:
    """The columns of the planned set whose order with the exposure nobody confirmed: the agent's
    reason for each is the one it recorded for the order, else the reason of its role in the set.
    Read from the records on every call, so a column the researcher places leaves it."""
    from logos_experiment_design.workbench import state  # noqa: PLC0415

    timeline = timeline_of(ws)
    exposure = (hypothesis_of(ws, hid) or {}).get("exposure") or []
    roles = ((ws.get(state.ADJUSTMENT) or {}).get(hid) or {}).get("roles") or {}
    held = ledger.records(ws)
    drawn = (mapping(ws, "dags").get(hid) or {}).get("adjustment_set") or []
    found = {}
    for c in dict.fromkeys([*planned_set(ws, hid), *drawn]):
        if any(timeline.precedes(c, e) or timeline.precedes(e, c) for e in exposure):
            continue
        order = in_force(held, COLUMN_TIME, c)
        said = order.reason if order is not None and order.by == "agent" else ""
        found[c] = said or (roles.get(c) or {}).get("reason") or ""
    return found


def covariate_grounds(ws: Workspace, hid: str) -> dict[str, dict[str, str]]:
    """Each column the plan of ``hid`` adjusts for: the role it has, who gave it, the ground, and
    whether its place before the exposure is confirmed. ``confounder`` stands only for a column
    with a ground and a confirmed order; the agent's confounder with no confirmed order is a
    proposed one, and a column that only passed code's timeline default is adjusted for, not a
    confounder. The ground of a role is a reason somebody gave, never a test of the data."""
    from logos_experiment_design.workbench import state  # noqa: PLC0415

    exposure = (hypothesis_of(ws, hid) or {}).get("exposure") or []
    chosen = (ws.get(state.ADJUSTMENT) or {}).get(hid) or {}
    roles = chosen.get("roles") or {}
    causes = set(ledger.common_causes_of(ws, hid))
    named = set(covariates.named_confounders_in_plan(ws, hid))
    placed = timeline_of(ws)
    found = {}
    for c in planned_set(ws, hid):
        confirmed = dated_before(placed, c, exposure)
        timing = "confirmed" if confirmed or c in causes else "proposed (timing not confirmed)"
        if c in causes:
            row = ("confounder", "researcher", "the researcher called it a common cause")
        elif (given := roles.get(c)) and given.get("reason"):
            row = (
                ledger.role_words(ws, hid, c, given["role"]),
                chosen.get("by", "agent"),
                given["reason"],
            )
        elif c in named:
            row = (
                "confounder" if confirmed else ledger.PROPOSED_CONFOUNDER,
                "hypothesis stage",
                "the hypothesis stage named it as a confounder of this hypothesis",
            )
        else:
            row = (
                "adjusted",
                "code",
                "the timeline places it before the exposure"
                if confirmed
                else "code's default set holds it; its place before the exposure is not confirmed",
            )
        found[c] = dict(zip(("role", "by", "ground"), row, strict=True), timing=timing)
    return found


def _researcher_words(ws: Workspace, hid: str) -> dict[str, str]:
    """Each column the researcher placed before the exposure of ``hid`` or said the exposure could
    have changed, with the word of the order in force, which is theirs; a column they could not
    place is left out."""
    hypothesis = next((h for h in hypotheses_of(ws) if h["id"] == hid), {})
    exposure = set(hypothesis.get("exposure") or [])
    ends = exposure | set(hypothesis.get("outcome") or [])
    # the columns they answered for this exposure, a rival's column too, read from the records
    asked = {r.subject for r in ledger.records(ws) if r.kind == COLUMN_TIME}
    found = {
        c: word
        for c in asked
        if c not in ends
        and exposure & set(exposures_for(ws, c))
        and (word := ledger.researcher_tier(ws, c)) is not None
    }
    return dict(sorted(found.items()))


def timing_words(confirmed: bool, source: str, differs: Sequence[str] = ()) -> str:
    """The sentence the plan prints for the timing status of one hypothesis; ``differs`` are the
    answered columns the plan does not match."""
    note = CONFIRMED_NOTES[source] if confirmed and source in CONFIRMED_NOTES else UNCONFIRMED_NOTE
    if differs:
        note += (
            f" The plan does not match the researcher's answer for {', '.join(differs)}, so a "
            "comparison design holds it the researcher's way."
        )
    return note
