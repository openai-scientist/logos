"""The finding of each hypothesis, built by code from the bundle's computed results, the claim the
locked rule allows (``verdict.judge_claim``), the comparisons the lock fixed and the decision
records. The execution stage calls it when it publishes the bundle; a saved bundle without
findings is read through the same functions.

Every number of a finding is copied from a computed result; nothing here estimates. Plain dicts
in (the wire form of the plan, the bundle and the other objects), ``ResearchFinding`` out."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from itertools import product
from typing import Any

from logos_contract.handoff_decisions import (
    ADJUSTMENT_SET,
    ASSIGNMENT,
    COLUMN_TIME,
    COVARIATE_ROLE,
    DIRECTION,
    EXPLORATION_SEEN,
    EXPOSURE_FORM,
    FAMILY,
    MARGIN,
    QUESTION_KIND,
    QUESTION_KINDS,
    ROLE_PARTS,
    ROWS_KEPT,
    Decision,
    differing_parts,
    ground_words,
    in_force,
    part_words,
    role_of,
    role_subject,
)
from logos_contract.handoff_finding import (
    AnswerCombination,
    ColumnQuestion,
    DecisiveQuestion,
    FindingAcross,
    FindingAnswer,
    FindingBound,
    FindingComparability,
    FindingEstimate,
    FindingExposure,
    FindingLimit,
    FindingPremise,
    FindingProvenance,
    FindingReply,
    FindingReview,
    FindingStep,
    PracticalSize,
    ResearchFinding,
    ShapeLevel,
)

from logos_analysis.limits import limits_in_force
from logos_analysis.rivals import (
    LOWERS_KIND,
    assigned_at_random,
    closed_by,
    closed_by_assignment,
    closes_unmeasured,
    limit_words,
    unclosed,
)
from logos_analysis.verdict import (
    CONFIRMED,
    MARGIN_PLACE,
    OPEN,
    STANDING,
    UNCONFIRMED_COLUMN,
    UNCONFIRMED_KINDS,
    UNCONFIRMED_SET,
    UNCONFIRMED_SUBSET,
    RuledOut,
    claim_value,
    direction_of,
    rules_out,
    same_margin_claim,
)

#: The verdicts of a leading answer whose interval says what the data rule out.
_BOUNDED = ("inconclusive", "size_ruled_out", "contradicted")
#: The key that marks a fork of the plan as a comparison design.
COMPARISON = "comparison"
#: The chart keys of ``tables_and_figures`` a finding reads.
SHAPE_CHART = "exposure_shape"
#: The plan's own words for a design's premises, per record kind, in the order a reader needs.
DESIGN_KINDS = (ADJUSTMENT_SET, EXPOSURE_FORM, ROWS_KEPT, FAMILY, MARGIN)
#: The claim values that withhold the answer.
_WITHHELD = ("invalid", "inconclusive")
#: The end of the first sentence: a stop followed by a space, so a decimal point never ends it.
_SENTENCE_END = re.compile(r"(?<=[.!?])\s")
#: The order reply an agent's proposal implies: a common cause was fixed before the exposure, a
#: mediator or a collider after it; a tier recorded at the same time as the exposure may have been
#: changed by it. An expectation, shown as the agent's recommendation, never a premise.
REPLY_OF_ROLE = {"common_cause": "before", "mediator": "after", "collider": "after"}
REPLY_OF_TIER = {"before": "before", "concurrent": "after", "after": "after"}
#: The role of a column two readings of its parts disagree on: no order is expected.
CONTESTED = "contested"
#: The one rule of the main program, stated in every finding that rests on an open order.
MAIN_RULE = (
    "The main program adjusts for the columns whose order the researcher confirmed or a cited "
    "file states, and for each column the agent judged from its stated role parts, unless a "
    "second reading or the exploration rows contest that role or a part cannot tell; such an "
    "order stays the agent's proposal. Each order nobody ruled out is a comparison locked beside "
    "it, and the answer under each order is shown, not the main program's alone."
)
#: The limit of a claim that holds under every open order.
OPEN_SIZE = (
    "The claim holds under every order of the open columns that no record rules out; those "
    "orders change the size of the effect, within the range the locked answers give, not the "
    "claim."
)
#: How a claim over every open order is counted, stated with it.
ACROSS_RULE = (
    "A claim that holds under every open order is the intersection of answers all locked before "
    "the results were opened: requiring them to agree adds no test and needs no correction."
)


def _withheld_reason(assessment: Mapping[str, Any]) -> str:
    """Why a withheld claim is withheld: the first sentence of the assessment's reason, as the
    rule wrote it (the assessment carries no shorter form); empty for any other claim."""
    if assessment.get("value") not in _WITHHELD:
        return ""
    text = " ".join(str(assessment.get("reason") or "").split())
    first = _SENTENCE_END.split(text, maxsplit=1)[0]
    return first if not first or first[-1] in ".!?" else f"{first}."


_CODE_LIMITS = {
    "rivals_open": "A rival explanation the design does not tell apart is open, so the answer "
    "is an association, not an effect.",
    "adjustment_flips": "The answer changes when a column whose order an agent stated, and "
    "nobody confirmed, leaves the adjustment.",
    "adjustment_dependent": "The estimate depends on the choice of adjustment.",
    "deviated": "A deviation from the locked program is logged for this result.",
    "not_robust": "A planned robustness analysis places the effect elsewhere.",
    "bad_diagnostic": "A diagnostic of the main program is bad.",
    "permutation_disagrees": "The permutation test and the model disagree.",
    "negative_control_associated": "The negative control is associated with the outcome.",
    "fallback_used": "The main program fell back to its registered fallback.",
}


#: The kinds of a grade's bearing limits the finding states itself: a flag is one of the claim's
#: codes already, and a program's role is never a main finding's.
_BEARING_KINDS = ("must", "limitation", "weakness")


def _sentence(text: str) -> str:
    text = text.strip()
    text = text[:1].upper() + text[1:]
    return text if text.endswith((".", "!", "?")) else f"{text}."


def _list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _number(value: Any) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def records_of(objects: Sequence[Mapping[str, Any]]) -> list[Decision]:
    """The decision records of the newest object that carries any, as models."""
    for obj in objects:
        found = _list(_dict(obj).get("decisions"))
        if found:
            return [Decision.model_validate(d) for d in found]
    return []


def premise_states(
    entry: Mapping[str, Any], records: Sequence[Decision], columns: Sequence[str]
) -> dict[str, str]:
    """The state of the order of each column with the exposure: the record in force of its tier
    when the objects carry records (a researcher's word is confirmed, a record that stands on a
    checked ground is standing, anything else is open); else the plan's own fields: its
    researcher answers. An agent's order the plan kept with its reason alone
    (``timing_agent_order`` of a plan saved before the records) names no ground, so it is open."""
    if records:
        found: dict[str, str] = {}
        for column in columns:
            record = in_force(records, COLUMN_TIME, column)
            if record is None or record.value not in ("before", "concurrent", "after"):
                continue
            if record.status == "confirmed":
                found[column] = CONFIRMED
            elif record.status == "standing":
                found[column] = STANDING
        return found
    return {c: CONFIRMED for c in _dict(entry.get("timing_answers"))}


def _forks(plan: Mapping[str, Any], hid: str) -> list[dict[str, Any]]:
    return _list(_dict(_dict(plan.get("robustness")).get(hid)).get("forks"))


def moved_columns(entry: Mapping[str, Any], fork: Mapping[str, Any]) -> list[str]:
    """The columns of unconfirmed order an order comparison of the plan moves: every one the plan
    lists for the set comparison, the one it names, or the ones a subset comparison names."""
    kind = fork.get(COMPARISON)
    if kind == UNCONFIRMED_SET:
        found = _list(entry.get("timing_unconfirmed"))
    elif kind == UNCONFIRMED_SUBSET:
        found = _list(fork.get("columns"))
    elif kind == UNCONFIRMED_COLUMN:
        found = [fork.get("column")]
    else:
        found = []
    return [str(c) for c in found if c]


def _hypothesis(plan: Mapping[str, Any], hid: str) -> dict[str, Any]:
    return next((h for h in _list(plan.get("hypotheses")) if h.get("id") == hid), {})


def premise_orders(
    entry: Mapping[str, Any], records: Sequence[Decision], columns: Sequence[str]
) -> dict[str, str]:
    """The order each column's premise states (``before``, ``concurrent``, ``after``) where it
    rests on the researcher's word or on a passage of a document: the value of the record in
    force of its tier when the objects carry records; else the plan's researcher answers. Only
    such an order may overrule the planned set (``verdict.misfits``); an agent's order that
    stands on the exploration rows alone does not, since the design weighed it already."""
    if records:
        found: dict[str, str] = {}
        for column in columns:
            record = in_force(records, COLUMN_TIME, column)
            if record is None or record.value not in ("before", "concurrent", "after"):
                continue
            documented = any(ref.startswith("passage:") for ref in record.evidence_refs)
            if record.status == "confirmed" or (record.status == "standing" and documented):
                found[column] = str(record.value)
        return found
    return {
        str(c): str(v)
        for c, v in _dict(entry.get("timing_answers")).items()
        if v in ("before", "concurrent", "after")
    }


def _result_estimate(results: Mapping[str, Any], experiment_id: Any) -> dict[str, Any] | None:
    found = _dict(_dict(results.get(experiment_id)).get("estimate"))
    return found or None


def _result_second_path(results: Mapping[str, Any], experiment_id: Any) -> str | None:
    found = _dict(_dict(results.get(experiment_id)).get("second_path")).get("status")
    return None if found is None else str(found)


def claim_inputs(
    plan: Mapping[str, Any],
    hid: str,
    experiment_id: str,
    forks: Sequence[Mapping[str, Any]],
    records: Sequence[Decision] = (),
    results: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """What ``verdict.judge_claim`` reads of the locked plan and the fork verdicts for the main
    program ``experiment_id`` of hypothesis ``hid``: each comparison fork that moves columns of
    unconfirmed order, with its verdict, the columns it moves, its adjustment set, its estimate
    and the state of its second computation (from ``results``, by program) and its change as its
    premise; the state of each column's
    order (``premise_states``) and the order it states (``premise_orders``); the main program's
    set, its estimate and margin, and the exposure."""
    results = results or {}
    entry = _dict(_dict(plan.get("robustness")).get(hid))
    comparisons: list[dict[str, Any]] = []
    for fork in _forks(plan, hid):
        kind = fork.get(COMPARISON)
        if kind not in UNCONFIRMED_KINDS:
            continue
        columns = moved_columns(entry, fork)
        fork_id = _dict(fork.get("program")).get("experiment_id")
        found = next((v for v in forks if v.get("experiment_id") == fork_id), None)
        if found is None or not columns:
            continue
        comparisons.append(
            {
                "kind": kind,
                "columns": columns,
                "verdict": found["verdict"],
                "experiment_id": fork_id,
                "covariates": sorted(_covariates(_dict(fork.get("program")))),
                **({"premise": fork["change"]} if fork.get("change") else {}),
                **(
                    {"estimate": e} if (e := _result_estimate(results, fork_id)) is not None else {}
                ),
                **(
                    {"second_path": s}
                    if (s := _result_second_path(results, fork_id)) is not None
                    else {}
                ),
            }
        )
    named = list(dict.fromkeys(c for m in comparisons for c in m["columns"]))
    hypothesis = _hypothesis(plan, hid)
    program = _dict(hypothesis.get("program"))
    return {
        "comparisons": comparisons,
        "premises": premise_states(entry, records, named),
        "orders": premise_orders(entry, records, named),
        "experiment_id": experiment_id,
        "exposure": list(program.get("exposure") or []),
        "main_covariates": sorted(_covariates(program)),
        "estimate": _result_estimate(results, experiment_id),
        "sesoi": _number(_dict(hypothesis.get("decision_rule")).get("sesoi")),
        # a decision rule that states no smallest effect: the claim has no margin to clear
        "margin": not (
            "decision_rule" in hypothesis
            and _number(_dict(hypothesis.get("decision_rule")).get("sesoi")) is None
        ),
        "diagram": diagram_holds(plan, hid, records),
    }


#: The gaps of the plan that say a causal claim's diagram was not drawn or no longer holds.
DIAGRAM_GAPS = ("diagram_not_built", "diagram_not_valid")


def diagram_holds(plan: Mapping[str, Any], hid: str, records: Sequence[Decision] = ()) -> bool:
    """Whether the claim of ``hid`` may rest on its causal diagram: True for a claim that is not
    causal, and for one whose exposure the records hold as assigned at random (the total effect
    of an assigned exposure needs no diagram); for another causal one, False when the plan holds
    no diagram for it or a gap of the plan says its diagram was not drawn or does not hold."""
    hypothesis = _hypothesis(plan, hid)
    if hypothesis.get("claim_type") != "causal" or assigned_at_random(records, hid) is not None:
        return True
    if "dag" in hypothesis and hypothesis["dag"] is None:
        return False
    return not any(
        _dict(g).get("kind") in DIAGRAM_GAPS and _dict(g).get("field") == hid
        for g in _list(plan.get("open_gaps"))
    )


def _program(plan: Mapping[str, Any], hid: str, experiment_id: str | None) -> dict[str, Any]:
    main = _dict(_hypothesis(plan, hid).get("program"))
    if experiment_id in (None, main.get("experiment_id")):
        return main
    for fork in _forks(plan, hid):
        program = _dict(fork.get("program"))
        if program.get("experiment_id") == experiment_id:
            return program
    return {}


def _covariates(program: Mapping[str, Any]) -> frozenset[str]:
    return frozenset(
        str(c.get("variable") if isinstance(c, dict) else c)
        for c in _list(program.get("covariates"))
    )


def _estimate(bundle: Mapping[str, Any], experiment_id: str | None) -> dict[str, Any]:
    for result in [*_list(bundle.get("confirmatory_results")), *_list(bundle.get("robustness"))]:
        if result.get("experiment_id") == experiment_id and isinstance(
            result.get("estimate"), dict
        ):
            estimate = result["estimate"]
            return {
                "estimate": _number(estimate.get("value")),
                "ci_low": _number(estimate.get("ci_low")),
                "ci_high": _number(estimate.get("ci_high")),
                "ci90_low": _number(estimate.get("ci90_low")),
                "ci90_high": _number(estimate.get("ci90_high")),
                "rows": estimate.get("n_used") or result.get("n_used"),
            }
    return {}


def _replies(
    plan: Mapping[str, Any],
    hid: str,
    columns: Sequence[str],
    answers: Sequence[FindingAnswer],
    exposure: str,
) -> list[FindingReply]:
    """What each reply to the order question selects: the locked answer whose adjustment set is
    the planned set with the columns added (they were recorded before the exposure) or taken out
    (after it); None when no locked answer has that set."""
    main = _covariates(_program(plan, hid, None))
    sets = {a.experiment_id: _covariates(_program(plan, hid, a.experiment_id)) for a in answers}
    named = ", ".join(columns)
    replies = []
    for reply, wanted in (("before", main | set(columns)), ("after", main - set(columns))):
        selects = next((eid for eid, s in sets.items() if s == wanted), None)
        replies.append(
            FindingReply(
                reply=reply,
                words=f"{named} {'was' if len(columns) == 1 else 'were'} recorded {reply} "
                f"{exposure}",
                selects=selects,
            )
        )
    return replies


def agent_expectation(
    records: Sequence[Decision], exposure: Sequence[str], outcome: Sequence[str], column: str
) -> tuple[str | None, Decision | None]:
    """The order reply an agent's proposal for ``column`` implies, and the record it comes from:
    the role in force for a pair of the hypothesis (``REPLY_OF_ROLE``), else the tier in force
    (``REPLY_OF_TIER``); (None, None) when no agent proposed either. It is the agent's
    recommendation for the question, never a premise of the claim. A ``contested`` role expects
    no order: (None, the contested record)."""
    for e in exposure:
        for o in outcome:
            role = in_force(records, COVARIATE_ROLE, role_subject(e, o, column))
            if role is not None and role.by == "agent" and role.value == CONTESTED:
                return None, role
            if role is not None and role.by == "agent" and role.value in REPLY_OF_ROLE:
                return REPLY_OF_ROLE[role.value], role
    tier = in_force(records, COLUMN_TIME, column)
    if tier is not None and tier.by == "agent" and tier.value in REPLY_OF_TIER:
        return REPLY_OF_TIER[tier.value], tier
    return None, None


_READER = {"proposal": "The agent's proposal", "challenge": "An independent reading"}


def readings_words(column: str, record: Decision) -> list[str]:
    """The readings of a contested role, one sentence each: the role each gives and the parts on
    which they differ, with each reading's own words; then what the exploration rows say when
    they do not fit it (``Decision.refutations``), with the numbers."""
    rows = [f"The exploration rows: {f.words}" for f in record.refutations if f.fits is False]
    if not record.readings:
        return rows
    first, second = record.readings[0].parts, record.readings[-1].parts
    keys = differing_parts(first, second) or list(ROLE_PARTS)
    return [
        *(
            f"{_READER[r.by]} reads {column} as a {r.role.replace('_', ' ')}: "
            + "; ".join(part_words(k, getattr(r.parts, k)).rstrip(".") for k in keys)
            + "."
            for r in record.readings
        ),
        *rows,
    ]


def _questions(
    plan: Mapping[str, Any],
    hid: str,
    columns: Sequence[str],
    records: Sequence[Decision],
    exposure_words: str,
) -> list[ColumnQuestion]:
    """One order question per column the answer turns on, with the agent's expectation."""
    program = _dict(_hypothesis(plan, hid).get("program"))
    exposure, outcome = _list(program.get("exposure")), _list(program.get("outcome"))
    # a plan saved before the records keeps the agent's order with its reason alone
    legacy = _dict(_dict(_dict(plan.get("robustness")).get(hid)).get("timing_agent_order"))
    found = []
    for column in columns:
        reply, record = agent_expectation(records, exposure, outcome, column)
        said: dict[str, Any] = {}
        if record is not None and record.value == CONTESTED:
            said = {
                "proposal": CONTESTED,
                "reason": record.reason,
                "record_id": record.id,
                "readings": readings_words(column, record),
                "matters_most": True,
            }
        elif record is not None:
            said = {
                "expected": reply,
                "proposal": str(record.value),
                "reason": record.reason,
                "record_id": record.id,
            }
        elif column in legacy:
            said = {"expected": "before", "proposal": "before", "reason": str(legacy[column])}
        found.append(
            ColumnQuestion(
                column=column, question=f"Was {column} recorded before {exposure_words}?", **said
            )
        )
    return found


def _combinations(
    plan: Mapping[str, Any],
    hid: str,
    questions: Sequence[ColumnQuestion],
    answers: Sequence[FindingAnswer],
) -> list[AnswerCombination]:
    """Every set of before or after replies to ``questions`` and the locked answer it selects:
    the one whose adjustment set is the planned set with each column placed before added and
    each placed after taken out; none when no locked program has that set."""
    main = _covariates(_program(plan, hid, None))
    sets = {
        a.experiment_id: _covariates(_program(plan, hid, a.experiment_id))
        for a in answers
        if a.experiment_id
    }
    found = []
    for replies in product(("before", "after"), repeat=len(questions)):
        order = {q.column: r for q, r in zip(questions, replies, strict=True)}
        added = {c for c, r in order.items() if r == "before"}
        wanted = (main | added) - {c for c, r in order.items() if r == "after"}
        selects = next((eid for eid, s in sets.items() if s == wanted), None)
        found.append(
            AnswerCombination(
                order=order,
                selects=selects,
                expected=all(q.expected == order[q.column] for q in questions),
                missing=""
                if selects
                else f"no program adjusting for {', '.join(sorted(wanted)) or 'no column'} was "
                "locked; a new plan, locked before it reads rows not yet unsealed, would compute "
                "it",
            )
        )
    return found


def contested(
    records: Sequence[Decision], exposure: Sequence[str], outcome: Sequence[str], column: str
) -> bool:
    """Whether the role of ``column`` for a pair is contested: a role record says so (two
    readings of its parts disagree, or the exploration rows do not fit it, with power) and no
    researcher's record overrules it."""
    for e in exposure:
        for o in outcome:
            subject = role_subject(e, o, column)
            held = in_force(records, COVARIATE_ROLE, subject)
            if held is not None and held.by == "researcher":
                continue
            if any(
                r.kind == COVARIATE_ROLE
                and r.subject == subject
                and r.value == CONTESTED
                and not (r.status == "overruled" and held is not None and held.by == "researcher")
                for r in records
            ):
                return True
    return False


def on_parts(
    records: Sequence[Decision], exposure: Sequence[str], outcome: Sequence[str], column: str
) -> bool:
    """Whether an agent's role for ``column`` stands on stated parts that place it before the
    exposure as a common cause or no cause, with no part it cannot tell: the ground an agent's
    word needs to put a column in an adjustment set. A bare role word is no such ground."""
    for e in exposure:
        for o in outcome:
            role = in_force(records, COVARIATE_ROLE, role_subject(e, o, column))
            if role is None or role.parts is None:
                return False
            told = [getattr(role.parts, k).answer for k in ROLE_PARTS]
            if "cannot_tell" in told or role_of(role.parts) not in ("common_cause", "not_a_cause"):
                return False
    return bool(exposure) and bool(outcome)


def _sign(value: float | None) -> int | None:
    return None if value is None else (value > 0) - (value < 0)


def across_of(
    plan: Mapping[str, Any],
    hid: str,
    answers: Sequence[FindingAnswer],
    records: Sequence[Decision],
    columns: Sequence[str],
    combinations: Sequence[AnswerCombination],
) -> FindingAcross | None:
    """What holds across the locked answers of the open orders ``columns`` (``FindingAcross``),
    read from the answers alone; None when no order is open."""
    if not columns:
        return None
    program = _dict(_hypothesis(plan, hid).get("program"))
    exposure, outcome = _list(program.get("exposure")), _list(program.get("outcome"))
    disputed = {c for c in columns if contested(records, exposure, outcome, c)}
    computed = [a for a in answers if a.experiment_id and a.verdict != "not_computed"]
    voting = [a for a in computed if not set(a.columns) & disputed]
    shown = [a for a in computed if set(a.columns) & disputed]
    signs = {_sign(a.estimate) for a in voting if a.estimate is not None}
    same_sign = (
        len(signs) == 1 and {_sign(a.estimate) for a in shown if a.estimate is not None} <= signs
    )
    lead_verdict = voting[0].verdict if voting else None
    same_claim = lead_verdict is not None and all(
        same_margin_claim(a.verdict, lead_verdict) for a in [*voting, *shown]
    )
    estimates = [a.estimate for a in voting if a.estimate is not None]
    lows = [a.ci_low for a in voting if a.ci_low is not None]
    highs = [a.ci_high for a in voting if a.ci_high is not None]
    sets = {a.experiment_id: _covariates(_program(plan, hid, a.experiment_id)) for a in voting}
    separates: list[str] = []
    if not same_claim:
        for column in columns:
            places = {
                inside: {
                    _place(a.verdict) for a in voting if (column in sets[a.experiment_id]) is inside
                }
                for inside in (True, False)
            }
            if all(len(p) == 1 for p in places.values()) and places[True] != places[False]:
                separates.append(column)
        if not separates and lead_verdict is not None:
            separates = list(
                dict.fromkeys(
                    c
                    for a in voting
                    if not same_margin_claim(a.verdict, lead_verdict)
                    for c in a.columns
                )
            )
    lead, why = None, ""
    if same_claim and voting:
        lead, why = (
            voting[0].experiment_id,
            ("every answer under an open order makes this claim, so the main program leads"),
        )
    else:
        expected = next((c for c in combinations if c.expected), None)
        order = expected.order if expected else {}
        placed = [c for c, reply in order.items() if reply == "before"]
        if (
            expected is not None
            and expected.selects
            and not set(expected.order) & disputed
            and all(on_parts(records, exposure, outcome, c) for c in placed)
        ):
            lead, why = (
                expected.selects,
                (
                    "the answer under the agent's expected order, fixed from its stated role parts "
                    "before the lock; it rests on that unconfirmed expectation"
                ),
            )
    return FindingAcross(
        columns=list(columns),
        voting=[str(a.experiment_id) for a in voting],
        shown_only=[str(a.experiment_id) for a in shown],
        same_sign=same_sign if voting else None,
        same_claim=same_claim if voting else None,
        claim=voting[0].claim if same_claim and voting else None,
        estimate_low=min(estimates) if estimates else None,
        estimate_high=max(estimates) if estimates else None,
        ci_low=min(lows) if lows else None,
        ci_high=max(highs) if highs else None,
        separates=separates,
        lead=lead,
        lead_why=why,
    )


def _place(verdict: str) -> str:
    return MARGIN_PLACE.get(verdict, verdict)


def bound_of(
    hypothesis: Mapping[str, Any], answer: FindingAnswer | None, computations: str = "agreed"
) -> FindingBound | None:
    """What the interval of ``answer``, the inconclusive, size-ruled-out or contradicted answer a
    finding leads with, rules out (``rules_out``). ``computations`` is ``computation_state`` of the
    result: with fewer than two agreeing computations the bound says so (S5)."""
    if answer is None or answer.verdict not in _BOUNDED:
        return None
    rule = _dict(hypothesis.get("decision_rule"))
    found = rules_out(
        direction_of(rule),
        _number(rule.get("sesoi")),
        (answer.ci90_low, answer.ci90_high),
    )
    return None if found is None else bound_from(found, computations)


def bound_from(found: RuledOut, computations: str = "agreed") -> FindingBound:
    """What ``rules_out`` found, as the contract's bound."""
    weaker = computations if computations in ("computed once", "differs") else None
    return FindingBound(
        below=found.below,
        above=found.above,
        margin=found.margin,
        ruled_out=list(found.sides),
        predicted=found.predicted,
        computations=weaker,  # type: ignore[arg-type]
    )


def _claim_of(verdict: str, hypothesis: Mapping[str, Any]) -> str:
    """The claim value a verdict of a comparison allows under the hypothesis's own margin rule; a
    program that computed nothing is inconclusive."""
    if verdict == "not_computed":
        return "inconclusive"
    return claim_value(verdict)


def _unit(hypothesis: Mapping[str, Any]) -> str:
    rule = _dict(hypothesis.get("decision_rule"))
    if rule.get("sesoi_unit"):
        return str(rule["sesoi_unit"])
    return str(rule.get("metric") or "").replace("_", " ")


def _answers(
    plan: Mapping[str, Any],
    bundle: Mapping[str, Any],
    hid: str,
    verdict: Mapping[str, Any],
    assessment: Mapping[str, Any],
    open_columns: Sequence[str] = (),
) -> list[FindingAnswer]:
    hypothesis = _hypothesis(plan, hid)
    unit = _unit(hypothesis)
    conditional = _dict(assessment.get("conditional"))
    if not conditional and open_columns:
        # the claim holds under every open order: each answer under one is listed beside the main
        entry = _dict(_dict(plan.get("robustness")).get(hid))
        verdicts = {v.get("experiment_id"): v for v in _list(bundle.get("verdicts"))}
        main = FindingAnswer(
            premise="the plan as locked",
            experiment_id=verdict.get("experiment_id"),
            verdict=str(verdict.get("verdict")),
            claim=str(assessment.get("value")),
            unit=unit,
            **_estimate(bundle, verdict.get("experiment_id")),
        )
        found = [main]
        for fork in _forks(plan, hid):
            if fork.get(COMPARISON) not in UNCONFIRMED_KINDS:
                continue
            fork_id = _dict(fork.get("program")).get("experiment_id")
            word = _dict(verdicts.get(fork_id)).get("verdict")
            moved = moved_columns(entry, fork)
            if word is None or not set(moved) & set(open_columns):
                continue
            found.append(
                FindingAnswer(
                    premise=str(fork.get("change") or ""),
                    columns=moved,
                    experiment_id=fork_id,
                    verdict=str(word),
                    claim=_claim_of(str(word), hypothesis),
                    unit=unit,
                    **_estimate(bundle, fork_id),
                )
            )
        return found
    if conditional:
        entry = _dict(_dict(plan.get("robustness")).get(hid))
        timed = [f for f in _forks(plan, hid) if f.get(COMPARISON) in UNCONFIRMED_KINDS]
        moved = {
            _dict(f.get("program")).get("experiment_id"): moved_columns(entry, f) for f in timed
        }
        found = [
            FindingAnswer(
                premise=str(a.get("premise") or ""),
                columns=moved.get(a.get("experiment_id")) or [],
                experiment_id=a.get("experiment_id"),
                verdict=str(a.get("verdict")),
                claim=str(a.get("claim")),
                unit=unit,
                **_estimate(bundle, a.get("experiment_id")),
            )
            for a in _list(conditional.get("answers"))
        ]
        # every other order comparison of the open columns was locked and computed too: a set of
        # replies may select one whose place against the margin is the main answer's
        listed = {a.experiment_id for a in found}
        open_ = set(_list(conditional.get("columns")))
        verdicts = {v.get("experiment_id"): v for v in _list(bundle.get("verdicts"))}
        for fork in timed:
            fork_id = _dict(fork.get("program")).get("experiment_id")
            word = _dict(verdicts.get(fork_id)).get("verdict")
            if fork_id in listed or word is None or not open_ & set(moved[fork_id]):
                continue
            found.append(
                FindingAnswer(
                    premise=str(fork.get("change") or ""),
                    columns=moved[fork_id],
                    experiment_id=fork_id,
                    verdict=str(word),
                    claim=_claim_of(str(word), hypothesis),
                    unit=unit,
                    **_estimate(bundle, fork_id),
                )
            )
        return found
    return [
        FindingAnswer(
            premise="the plan as locked",
            experiment_id=verdict.get("experiment_id"),
            verdict=str(verdict.get("verdict")),
            claim=str(assessment.get("value")),
            unit=unit,
            **_estimate(bundle, verdict.get("experiment_id")),
        )
    ]


def _premises(
    plan: Mapping[str, Any],
    hid: str,
    records: Sequence[Decision],
    columns: Sequence[str],
    assumes: Sequence[str],
) -> list[FindingPremise]:
    """The design records of the hypothesis, then the order of each column the answer turns on
    or rests on; for objects without records, the plan's own fields."""
    entry = _dict(_dict(plan.get("robustness")).get(hid))
    found: list[FindingPremise] = []
    if records:
        for kind in DESIGN_KINDS:
            if (r := in_force(records, kind, hid)) is not None:
                found.append(_from_record(r))
    order = list(dict.fromkeys([*columns, *assumes]))
    states = premise_states(entry, records, order)
    for column in order:
        record = in_force(records, COLUMN_TIME, column) if records else None
        if record is not None:
            premise = _from_record(record)
            if states.get(column) is None:
                premise = premise.model_copy(update={"state": OPEN})
            found.append(premise)
            continue
        state = states.get(column, OPEN)
        # the plan's fields: an answer holds the tier, an agent's order holds its reason
        answer = _dict(entry.get("timing_answers")).get(column)
        reason = _dict(entry.get("timing_agent_order")).get(column)
        found.append(
            FindingPremise(
                kind=COLUMN_TIME,
                subject=column,
                value=answer if state == CONFIRMED else "before" if state == STANDING else None,
                state=state,
                by={CONFIRMED: "researcher", STANDING: "agent"}.get(state),
                reason=str(reason or "") if state == STANDING else "",
            )
        )
    return found


def _from_record(record: Decision) -> FindingPremise:
    state = record.status if record.status != "overruled" else "open"
    return FindingPremise(
        kind=record.kind,
        subject=record.subject,
        value=record.value,
        state=state,
        by=record.by,
        reason=record.reason,
        record_id=record.id,
    )


def shape_of(bundle: Mapping[str, Any], hid: str) -> dict[str, Any]:
    """The shape check of the main program of ``hid``; empty when the bundle holds none."""
    for entry in _list(bundle.get("tables_and_figures")):
        if _dict(entry).get("chart_key") == SHAPE_CHART:
            return _dict(_dict(_dict(entry.get("data")).get("hypotheses")).get(hid))
    return {}


def _sizes(bundle: Mapping[str, Any], hid: str, experiment_id: str | None) -> list[PracticalSize]:
    """The size on a scale a reader can use: when code rejected a straight line, the adjusted
    mean outcome at the lowest, the highest and the peak level of the exposure from the shape
    check, and no slope rescaled; else each contrast the stage computed from the estimate."""
    shape = shape_of(bundle, hid)
    if _dict(shape.get("straight_line")).get("departs"):
        parts = [p for p in _list(shape.get("parts")) if _number(p.get("mean")) is not None]
        if parts:
            peak = max(parts, key=lambda p: p["mean"])
            picked = list({id(p): p for p in (parts[0], peak, parts[-1])}.values())
            picked.sort(key=lambda p: p.get("part") or 0)
            return [
                PracticalSize(
                    basis="shape",
                    experiment_id=shape.get("experiment_id"),
                    label=f"the adjusted mean of {shape.get('outcome')} at levels of "
                    f"{shape.get('exposure')}",
                    levels=[
                        ShapeLevel(
                            label=_level_words(p),
                            exposure=_number(p.get("exposure_mean")),
                            mean=_number(p.get("mean")),
                            ci_low=_number(p.get("ci_low")),
                            ci_high=_number(p.get("ci_high")),
                            rows=p.get("n"),
                        )
                        for p in picked
                    ],
                    derived_from="the shape check of the planned model on the confirmation "
                    "rows, which rejected a straight line",
                )
            ]
    for result in _list(bundle.get("confirmatory_results")):
        if result.get("experiment_id") != experiment_id:
            continue
        scale = _dict(result.get("practical_scale"))
        return [
            PracticalSize(
                basis="line",
                experiment_id=experiment_id,
                label=str(c.get("label") or c.get("id")),
                value=_number(c.get("value")),
                ci_low=_number(c.get("ci_low")),
                ci_high=_number(c.get("ci_high")),
                derived_from=str(scale.get("derived_from") or ""),
            )
            for c in _list(scale.get("contrasts"))
            if _number(c.get("value")) is not None
        ]
    return []


def _level_words(part: Mapping[str, Any]) -> str:
    above, up_to = part.get("above"), part.get("up_to")
    if above is None:
        return f"fifth {part.get('part')}: up to {up_to}"
    if up_to is None:
        return f"fifth {part.get('part')}: above {above}"
    return f"fifth {part.get('part')}: above {above} up to {up_to}"


def _limits(
    plan: Mapping[str, Any],
    bundle: Mapping[str, Any],
    snapshot: Mapping[str, Any],
    hid: str,
    codes: Sequence[str],
    computations: str,
    bearing: Sequence[Mapping[str, Any]] = (),
) -> list[FindingLimit]:
    """Each limit once, most consequential first: the computation, the claim's own codes and the
    other limits the stage's grade lists as bearing on the claim (``bearing``; its flags are the
    claim's codes already), which change the claim; then the shape, who the rows speak for and
    the table, which do not. Why a withheld claim is withheld is the finding's ``reason``, not a
    limit."""
    found: list[FindingLimit] = []
    if computations == "computed once":
        found.append(
            FindingLimit(
                text="Computed once: the second, independent computation did not run.",
                source="computation",
                changes_claim=True,
            )
        )
    elif computations == "differs":
        found.append(
            FindingLimit(
                text="The two independent computations differ.",
                source="computation",
                changes_claim=True,
            )
        )
    for code in codes:
        if code in _CODE_LIMITS:
            found.append(FindingLimit(text=_CODE_LIMITS[code], source="claim", changes_claim=True))
    for entry in bearing:
        if _dict(entry).get("kind") in _BEARING_KINDS and entry.get("text"):
            found.append(
                FindingLimit(text=_sentence(str(entry["text"])), source="claim", changes_claim=True)
            )
    line = _dict(shape_of(bundle, hid).get("straight_line"))
    if line.get("departs"):
        found.append(
            FindingLimit(
                text=f"A straight line is a poor description of the relation (p "
                f"{line.get('p_value'):.3g}); the slope is an average over a curved relation.",
                source="shape",
            )
        )
    hypothesis = _hypothesis(plan, hid)
    for rival in _list(hypothesis.get("rivals")):
        # a rival that cannot produce the relation by itself never lowers the claim: it is a limit
        if text := limit_words(_dict(rival)):
            found.append(FindingLimit(text=text, source="plan"))
    for text in _list(hypothesis.get("population_limitations")):
        found.append(FindingLimit(text=str(text), source="rows"))
    for text, record in limits_in_force(
        snapshot, plan, [hid], [str(t) for t in _list(snapshot.get("table_limits"))]
    ):
        found.append(
            FindingLimit(
                text=text,
                source="table",
                subject=record["subject"] if record else None,
                settled_by=record["settled_by"] if record else None,
            )
        )
    seen: set[str] = set()
    return [x for x in found if not (x.text in seen or seen.add(x.text))]


def computation_state(result: Mapping[str, Any] | None) -> str:
    """How many independent computations stand behind a result: ``agreed`` (the second path,
    a separate implementation from the raw file, gave the same number), ``differs``, ``computed
    once`` (the second path did not run or the result carries none) or ``not computed`` (no
    estimate). S5: only ``agreed`` is two computations."""
    result = _dict(result)
    if not result.get("estimate"):
        return "not computed"
    status = str(_dict(result.get("second_path")).get("status"))
    return {"equal": "agreed", "differs": "differs"}.get(status, "computed once")


def _computations(result: Mapping[str, Any]) -> tuple[str, int | None, int | None]:
    state = computation_state(result)
    if state == "not computed":
        return state, None, None
    fields = _list(_dict(result.get("second_path")).get("fields"))
    matched = len([f for f in fields if _dict(f).get("status") == "match"])
    return state, (matched if fields else None), (len(fields) if fields else None)


def _question(
    snapshot: Mapping[str, Any], hypothesis: Mapping[str, Any], given: str | None
) -> tuple[str, str]:
    """The researcher's question: the words the run was started with, else the question the
    snapshot's question map holds; the hypothesis statement only when neither is held."""
    asked = given or next(
        (q.get("question") for q in _list(snapshot.get("question_map")) if q.get("question")), None
    )
    if asked:
        return str(asked), "researcher"
    return str(hypothesis.get("statement") or ""), "model"


def _reading(bundle: Mapping[str, Any], hid: str) -> tuple[dict[str, Any] | None, str]:
    interpretation = _dict(bundle.get("interpretation"))
    for reading in _list(interpretation.get("readings")):
        if _dict(reading).get("hypothesis_id") in (hid, None):
            return reading, ""
    if interpretation:
        return None, "the model reading held nothing usable for this hypothesis"
    return None, "no model reading was made"


def _stated(
    plan: Mapping[str, Any],
    bundle: Mapping[str, Any],
    hid: str,
    experiment_id: str,
    records: Sequence[Decision],
) -> list[str]:
    """The columns of the plan's order comparisons whose order somebody stated (confirmed or
    standing): the answer rests on them."""
    inputs = claim_inputs(plan, hid, experiment_id, _list(bundle.get("verdicts")), records)
    return [
        c
        for c in dict.fromkeys(c for m in inputs["comparisons"] for c in m["columns"])
        if inputs["premises"].get(c) in (CONFIRMED, STANDING)
    ]


def unanswered_challenges(
    records: Sequence[Decision], rests_on: set[str | None]
) -> list[FindingReview]:
    """Each challenge of a review nobody answered, on a record the finding rests on; and each
    test on the exploration rows that the record does not fit, put beside a record that is not
    contested (a researcher's, or an agent's one beside a test it chose)."""
    return [
        *(
            FindingReview(
                stage=c.stage,
                finding_id=c.id,
                severity=c.severity or "major",
                issue=c.issue,
                outcome="open",
                action="the deciding agent did not answer it; the record stands as it was",
                record_id=r.id,
            )
            for r in records
            if r.id in rests_on
            for c in r.challenges
            if c.state == "open"
        ),
        *(
            FindingReview(
                stage=f.stage,
                finding_id=f.id,
                severity="major",
                issue=f"The data on the exploration rows do not fit this answer: {f.words}",
                outcome="open",
                action="the record stands as it was; whoever stated it decides",
                record_id=r.id,
            )
            for r in records
            if r.id in rests_on and r.value != CONTESTED
            for f in r.refutations
            if f.fits is False
        ),
    ]


def exposure_of(
    verdict: Mapping[str, Any], records: Sequence[Decision], hid: str
) -> FindingExposure:
    """What the rows and the hypothesis had been through: the verdict's ``not_fresh`` label (the
    earlier runs that unsealed the claim on these rows) and the hypothesis stage's
    ``EXPLORATION_SEEN`` record of it (the exploration reads served to the agent before it formed
    the hypothesis). A hypothesis the researcher stated has a ``DIRECTION`` record by them."""
    label = _dict(verdict.get("not_fresh"))
    # the rows were seen when any earlier run on this file unsealed, whatever its claim key
    earlier = int(label.get("seen_runs") or label.get("earlier_runs") or 0)
    same_question = bool(label.get("earlier_runs")) if earlier else None
    seen = in_force(records, EXPLORATION_SEEN, hid) if records else None
    reads = [str(r) for r in _list(seen.value)] if seen is not None else []
    if seen is not None:
        formation = "after_exploration_reads" if reads else "before_exploration_reads"
    elif records and any(
        r.kind == DIRECTION and r.subject == hid and r.by == "researcher" for r in records
    ):
        formation = "stated_by_researcher"
    else:
        formation = "not_recorded"
    state = (
        "second_look"
        if earlier
        else "formed_after_exploration"
        if formation == "after_exploration_reads"
        else "fresh"
    )
    return FindingExposure(
        state=state,  # type: ignore[arg-type]
        rows="second_look" if earlier else "fresh",
        earlier_runs=earlier,
        run_ids=[str(r) for r in _list(label.get("seen_run_ids") or label.get("run_ids"))],
        formation=formation,  # type: ignore[arg-type]
        reads=reads,
        same_question=same_question,
    )


#: The parts of a program that, beside its covariates, fix what it estimates.
_ESTIMAND_PARTS = ("exposure", "outcome", "family", "transforms", "filters", "population")


def comparability_of(
    plan: Mapping[str, Any], hid: str, answers: Sequence[FindingAnswer]
) -> FindingComparability:
    """Whether the locked answers estimate the same quantity: each answer's program against the
    main program, part by part (``_ESTIMAND_PARTS``), and the columns each adjusts for."""
    main = _program(plan, hid, None)
    differs: list[str] = []
    sets: dict[str, list[str]] = {}
    for answer in answers:
        program = _program(plan, hid, answer.experiment_id)
        sets[str(answer.experiment_id)] = sorted(_covariates(program))
        differs += [p for p in _ESTIMAND_PARTS if program and program.get(p) != main.get(p)]
    if len({a.unit for a in answers}) > 1:
        differs.append("metric")
    return FindingComparability(
        answers=len(answers),
        same_estimand=None if len(answers) < 2 else not differs,
        differs=list(dict.fromkeys(differs)),
        adjustment_sets=sets,
    )


_SETTLED_HOW = {"changed": "repaired", "kept": "kept"}


def stage_reviews(
    records: Sequence[Decision], others: set[str], rests_on: set[str | None]
) -> list[FindingReview]:
    """Each confirmed review finding the records carry from any stage, with what was done: each
    challenge the deciding agent answered, on any record that is not about another hypothesis
    (``others``: their ids), changed (``repaired``) or kept with its answer (``kept``). Every
    confirmed finding names a record, so there is no other kind. The challenges nobody answered
    are ``unanswered_challenges``'."""
    found: list[FindingReview] = []
    for r in records:
        about_other = r.subject in others or r.subject.split(":")[0] in others
        if about_other and r.id not in rests_on:
            continue
        for c in r.challenges:
            if c.state not in _SETTLED_HOW:
                continue
            found.append(
                FindingReview(
                    stage=c.stage,
                    finding_id=c.id,
                    severity=c.severity or "major",
                    issue=c.issue,
                    outcome=_SETTLED_HOW[c.state],  # type: ignore[arg-type]
                    action=f"the deciding agent {c.state} the record: {c.answer}".rstrip(": "),
                    record_id=r.id,
                )
            )
    return found


#: The next-step kinds an action follows: the PI sends the plan back (``revise_plan``), the
#: Platform proposes and the PI guards a test on new data (``replicate``), the researcher answers
#: the decisive question (``confirm_order``). ``collect_more_data`` asks for new rows, which is
#: what ``replicate`` does; ``write_paper`` and ``explore_signal`` only chose a sentence. The wire
#: enum keeps those three for saved objects; no code produces them.
LIVE_STEPS = {
    "revise_plan": "revise_plan",
    "replicate": "replicate",
    "confirm_order": "confirm_order",
    "collect_more_data": "replicate",
}


def live_step(kind: Any) -> str | None:
    """The kind of ``LIVE_STEPS`` a step maps to; None for a step no action follows."""
    return LIVE_STEPS.get(str(kind)) if kind else None


def settling_step(
    computation: str,
    decisive: DecisiveQuestion | None,
    verdict: Mapping[str, Any],
    claim: str,
) -> FindingStep | None:
    """The one fact or computation that would settle the finding, and who owns it, read from
    its dimensions top-down: a computation that is not two agreeing ones is code's to finish
    (none computed: the plan is the researcher's to revise); an open order is the researcher's
    fact to state; otherwise the step the locked rule chose from the table, the flags and the
    failed requirements (``verdict.judge_claim``), when an action follows it: a plan to revise
    or new data to test on. None when nothing the finding holds would change its claim."""
    step = live_step(verdict.get("next_step"))
    why = str(verdict.get("next_step_note") or "")
    if computation == "not computed":
        return FindingStep(
            what="plan",
            owner="researcher",
            kind="revise_plan",
            subject="a plan whose program computes",
            why=why or "the locked program gave no estimate",
        )
    if computation in ("computed once", "differs"):
        return FindingStep(
            what="computation",
            owner="code",
            subject="the second, independent computation of the estimate",
            why="only two computations that agree confirm a number"
            if computation == "computed once"
            else "the two computations gave different numbers, so neither stands",
        )
    if decisive is not None and claim == "conditional":
        verb = "was" if len(decisive.columns) == 1 else "were"
        return FindingStep(
            what="fact",
            owner="researcher",
            kind="confirm_order",
            subject=f"when {', '.join(decisive.columns)} {verb} recorded",
            why="the answers under each order were locked and computed before the unseal",
        )
    if step == "revise_plan":
        return FindingStep(
            what="plan",
            owner="researcher",
            kind=step,
            subject="a revised plan",
            why=why or "the locked rule calls for a revised plan",
        )
    if step == "replicate":
        return FindingStep(
            what="data",
            owner="researcher",
            kind=step,
            subject="a test on rows this claim has not seen",
            why=why or "only new data can settle the claim",
        )
    return None


#: The chart key of the summaries of the confirmation rows by exposure group.
TABLE_ONE = "table_one"
#: The claim kind each question kind makes before an effect is identified.
_CLAIM_OF_KIND = {"describe": "describes", "compare": "compares", "associate": "associates"}


def question_kind(records: Sequence[Decision], hypothesis: Mapping[str, Any]) -> tuple[str, Any]:
    """The kind of the question of ``hypothesis`` and the record it comes from: the
    ``question_kind`` record in force, else the hypothesis's claim type (``causal`` asks for an
    effect, anything else for an association), with no record."""
    record = in_force(records, QUESTION_KIND, str(hypothesis.get("id"))) if records else None
    if record is not None and record.value in QUESTION_KINDS:
        return str(record.value), record
    return ("effect" if hypothesis.get("claim_type") == "causal" else "associate"), None


#: The confirmation power under which a confirmation part cannot carry an effect claim.
POWER_FLOOR = 0.5


def weak_confirmation(hypothesis: Mapping[str, Any]) -> str | None:
    """Why the confirmation part cannot carry an effect claim, or None. The researcher looked at
    the data before the lock (the plan's ``prior_knowledge`` is recorded), chose every row with no
    confirmation part, or the measured confirmation power (``split_choice.power``) is under
    ``POWER_FLOOR``. The finding's claim kind then goes no higher than an association."""
    prior = _dict(hypothesis.get("prior_knowledge"))
    choice = _dict(hypothesis.get("split_choice"))
    power = _number(choice.get("power"))
    if choice.get("kind") == "exploratory_all":
        return "The researcher used every row with no confirmation part"
    if prior.get("status") == "recorded":
        return "The researcher looked at this data before the lock"
    if power is not None and power < POWER_FLOOR:
        return f"The confirmation part has a power of {power:.2f}, under {POWER_FLOOR}"
    return None


def sensitivity_of(bundle: Mapping[str, Any], hid: str) -> dict[str, Any] | None:
    """The E-value of the main estimate of ``hid`` and the benchmark of its strongest measured
    covariate, copied from the computed results of the bundle; None when the E-value was not
    computed (a gap, a family it is not given for, no entry). ``benchmark`` is None when no
    covariate benchmark was computed."""
    entry = next(
        (
            _dict(e)
            for e in _list(bundle.get("robustness"))
            if _dict(e).get("kind") == "confounding_evalue" and e.get("hypothesis_id") == hid
        ),
        None,
    )
    if (
        entry is None
        or _number(entry.get("point")) is None
        or _number(entry.get("interval")) is None
    ):
        return None
    benchmark = None
    for verdict in _list(bundle.get("verdicts")):
        if verdict.get("hypothesis_id") != hid:
            continue
        block = _dict(_dict(verdict.get("confounding_sensitivity")).get("benchmark_evalue"))
        largest = _dict(block.get("largest"))
        if block.get("status") == "computed" and _number(largest.get("evalue")) is not None:
            benchmark = {"covariate": largest.get("covariate"), "evalue": largest["evalue"]}
            break
    return {
        "point": float(entry["point"]),
        "interval": float(entry["interval"]),
        "contrast": entry.get("contrast"),
        "benchmark": benchmark,
    }


def assumption_limit(sensitivity: Mapping[str, Any]) -> str:
    """The limit an effect that rests on the researcher's word about the assignment states: the
    assumption of no unmeasured common cause, the E-value and the benchmark."""
    benchmark = _dict(sensitivity.get("benchmark"))
    against = (
        f"; the strongest measured covariate, {benchmark.get('covariate')}, has an E-value of "
        f"{float(benchmark['evalue']):.2f}"
        if _number(benchmark.get("evalue")) is not None
        else "; no benchmark of a measured covariate was computed"
    )
    return (
        "This is an effect under the assumption that no unmeasured cause of both the exposure and "
        "the outcome exists: such a cause would need a risk ratio of "
        f"{sensitivity['interval']:.2f} with both to bring the interval to no effect "
        f"(or {sensitivity['point']:.2f} to bring the estimate there){against}."
    )


def _closed_unmeasured(record: Decision) -> str:
    said = f" (said: {record.reason.strip()})" if record.reason.strip() else ""
    return (
        "closed confounder (unmeasured): the researcher stated the exposure was set only by "
        f"measured causes{said}"
    )


def _by_measured(
    records: Sequence[Decision],
    hypothesis: Mapping[str, Any],
    still_open: Sequence[Mapping[str, Any]],
    open_columns: Sequence[str],
    conditional: bool,
    sensitivity: Mapping[str, Any] | None,
) -> Decision | None:
    """The researcher's record that closes the last open rival (``closes_unmeasured``), and only
    when the orders are settled."""
    if conditional or open_columns:
        return None
    program = _dict(hypothesis.get("program"))
    pairs = list(product(_list(program.get("exposure")), _list(program.get("outcome"))))
    return closes_unmeasured(
        records, str(hypothesis.get("id")), still_open, pairs, sensitivity is not None
    )


def claim_kind_of(
    records: Sequence[Decision],
    hypothesis: Mapping[str, Any],
    codes: Sequence[str],
    open_columns: Sequence[str],
    conditional: bool,
    sensitivity: Mapping[str, Any] | None = None,
) -> tuple[str, str]:
    """The kind of claim a finding makes and why, in words. A describing or comparing question
    makes that claim and no other. An effect is claimed only on an identification the records
    state: a random assignment of the exposure (``logos_analysis.rivals``: the researcher
    confirmed it, or it stands on a passage code found in a document), which rules out a common
    cause and the reverse order; or an adjustment with no open order and no rival left open, a
    cause that no column measures included: that rival is closed only by a decision the records
    hold, never by the adjustment. An agent's reading of an assignment with no such passage is not
    an identification. Otherwise the claim is an association, and the words say what is
    missing."""
    kind, _ = question_kind(records, hypothesis)
    if kind in _CLAIM_OF_KIND:
        return _CLAIM_OF_KIND[kind], ""
    if kind != "effect":
        return "associates", ""
    if weak := weak_confirmation(hypothesis):
        return "associates", f"{weak}, so the claim stays an association with its interval."
    hid = str(hypothesis.get("id"))
    all_rivals = [_dict(r) for r in _list(hypothesis.get("rivals"))]
    assigned = assigned_at_random(records, hid)
    rivals = unclosed(records, hid, all_rivals)
    proposed = in_force(records, ASSIGNMENT, hid) if records else None
    read = (
        "An agent reads the exposure as assigned at random, but no passage code found in a "
        "document backs it and the researcher has not confirmed it, so it identifies nothing. "
        if assigned is None and proposed is not None and proposed.status == "proposed"
        else ""
    )
    if assigned is not None:
        if not rivals:
            where = ", ".join(ref for ref in assigned.evidence_refs if "passage:" in ref)
            return "effect", (
                f"Identified by assignment: {_sentence(assigned.reason)[:-1]}"
                + (f" ({where})" if where else "")
                + ", so no common cause of the exposure and not the outcome chose it."
            )
        return "associates", (
            "The exposure was assigned at random, but "
            + "; ".join(str(r.get("statement") or r.get("kind")) for r in rivals)
            + " stays open, so the claim stays an association."
        )
    if conditional or open_columns:
        return "associates", read + (
            "An effect would rest on an adjustment, and the order of "
            f"{', '.join(open_columns) or 'a column'} with the exposure is open, so the claim "
            "stays an association."
        )
    by_measured = _by_measured(records, hypothesis, rivals, open_columns, conditional, sensitivity)
    if rivals and by_measured is None:  # an unmeasured cause: adjustment cannot remove it
        return "associates", read + (
            "An effect would rest on an adjustment, and these rivals stay open: "
            + "; ".join(str(r.get("statement") or r.get("kind")) for r in rivals)
            + "."
        )
    if "no_diagram" in codes:
        return "associates", read + (
            "An effect would rest on an adjustment, and the causal diagram is missing or does not "
            "hold, so the claim stays an association."
        )
    if "not_computed" in codes:
        return "associates", read + "The answer was not computed twice, so no effect is claimed."
    if by_measured is not None:
        return "effect", read + (
            "An effect under the assumption of no unmeasured common cause: "
            f"{_closed_unmeasured(by_measured)}; every order the adjustment rests on is stated "
            "and the other rivals are closed."
        )
    return "effect", read + (
        "Identified by adjustment: every order the adjustment rests on is stated and no rival "
        "stays open."
    )


def decided_by_of(
    records: Sequence[Decision],
    hypothesis: Mapping[str, Any],
    codes: Sequence[str],
    open_columns: Sequence[str],
    conditional: bool,
    sensitivity: Mapping[str, Any] | None = None,
) -> list[str]:
    """What decided the claim kind of ``claim_kind_of``, one line each, from the same records and
    the one rule of ``logos_analysis.rivals``: the question kind when it limits the claim to
    describing, comparing or associating; the random assignment an effect stands on; each rival
    that lowers the kind, closed with the ground that closed it or open by kind and columns; the
    open order or the missing second computation that keeps an association."""
    kind, record = question_kind(records, hypothesis)
    if kind != "effect":
        said = f"question kind {kind}"
        return [
            f"{said}: {ground_words(record)}"
            if record is not None
            else f"{said}: the hypothesis does not claim a cause"
        ]
    if weak := weak_confirmation(hypothesis):
        return [weak]
    hid = str(hypothesis.get("id"))
    all_rivals = [_dict(r) for r in _list(hypothesis.get("rivals"))]
    assigned = assigned_at_random(records, hid)
    still_open = unclosed(records, hid, all_rivals)
    by_measured = (
        _by_measured(records, hypothesis, still_open, open_columns, conditional, sensitivity)
        if assigned is None
        else None
    )
    found: list[str] = []
    if assigned is not None:
        where = ", ".join(ref for ref in assigned.evidence_refs if "passage:" in ref)
        found.append(
            f"assignment at random: {ground_words(assigned)}" + (f" ({where})" if where else "")
        )
    for rival in all_rivals:
        if rival.get("kind") not in LOWERS_KIND:
            continue
        columns = [str(c) for c in _list(rival.get("columns"))]
        name = f"{rival['kind']} on {', '.join(columns)}" if columns else str(rival["kind"])
        if by_measured is not None and any(rival is r for r in still_open):
            found.append(_closed_unmeasured(by_measured))
            continue
        if any(rival is r for r in still_open):
            found.append(f"open {name}: {str(rival.get('statement') or '').strip()}".rstrip(": "))
            continue
        if closed_by_assignment(records, hid, rival):
            ground = "ruled out by the random assignment"
        else:
            ground = closed_by(records, hid, rival)[1] or str(rival.get("settled_by") or "")
        if not ground:
            ground = "the columns are adjusted" if columns else "the plan handled it"
        found.append(f"closed {name}: {ground}")
    if assigned is None:
        if conditional or open_columns:
            found.append(f"open order of {', '.join(open_columns) or 'a column'} with the exposure")
        elif (not still_open or by_measured is not None) and "no_diagram" in codes:
            found.append("the causal diagram is missing or does not hold")
        elif (not still_open or by_measured is not None) and "not_computed" in codes:
            found.append("the answer was not computed twice")
    return found


def _mean(entry: Mapping[str, Any]) -> float | None:
    mean = _dict(entry.get("mean"))
    if _number(mean.get("abs")) is None:
        return None
    return -float(mean["abs"]) if mean.get("negative") else float(mean["abs"])


def group_estimates(bundle: Mapping[str, Any], hid: str, outcome: str) -> list[FindingEstimate]:
    """The mean of the outcome in each exposure group of the confirmation rows, with its 95%
    interval from Student's t (mean ± t(0.975, n − 1) · sd / √n), read from the bundle's table
    of the groups. One computation stands behind each: the table is computed once."""
    from scipy import stats  # noqa: PLC0415

    found: list[FindingEstimate] = []
    for entry in _list(bundle.get("tables_and_figures")):
        if _dict(entry).get("chart_key") != TABLE_ONE:
            continue
        held = _dict(_dict(_dict(entry.get("data")).get("hypotheses")).get(hid))
        for group in _list(held.get("groups")):
            column = next(
                (c for c in _list(group.get("columns")) if c.get("column") == outcome), None
            )
            if column is None or (value := _mean(column)) is None:
                continue
            n, sd = int(column.get("n") or 0), _number(column.get("sd"))
            half = (
                float(stats.t.ppf(0.975, n - 1)) * sd / n**0.5 if sd is not None and n > 1 else None
            )
            found.append(
                FindingEstimate(
                    label=str(group.get("label")),
                    statistic="mean",
                    value=value,
                    ci_low=None if half is None else value - half,
                    ci_high=None if half is None else value + half,
                    n=n,
                )
            )
    return found


def _with_lead(
    plan: Mapping[str, Any],
    bundle: Mapping[str, Any],
    hid: str,
    verdict: Mapping[str, Any],
    assessment: Mapping[str, Any],
    answers: list[FindingAnswer],
) -> list[FindingAnswer]:
    """The answers with the one the claim follows first (``led_by``) and the planned set's
    answer kept beside it with the claim its own verdict allows."""
    led, hypothesis = assessment.get("led_by"), _hypothesis(plan, hid)
    main_id = verdict.get("experiment_id")
    verdicts = {v.get("experiment_id"): v for v in _list(bundle.get("verdicts"))}
    lead = next((a for a in answers if a.experiment_id == led), None)
    if lead is None:
        fork = next(
            (f for f in _forks(plan, hid) if _dict(f.get("program")).get("experiment_id") == led),
            {},
        )
        lead = FindingAnswer(
            premise=str(fork.get("change") or ""),
            columns=moved_columns(_dict(_dict(plan.get("robustness")).get(hid)), fork),
            experiment_id=led,
            verdict=str(_dict(verdicts.get(led)).get("verdict")),
            claim=str(assessment.get("value")),
            unit=_unit(hypothesis),
            **_estimate(bundle, led),
        )
    main_word = str(verdict.get("verdict"))
    main = FindingAnswer(
        premise="the plan as locked",
        experiment_id=main_id,
        verdict=main_word,
        claim=_claim_of(main_word, hypothesis),
        unit=_unit(hypothesis),
        **_estimate(bundle, main_id),
    )
    rest = [a for a in answers if a.experiment_id not in (led, main_id)]
    return [lead, main, *rest]


def build_findings(
    plan: Mapping[str, Any],
    bundle: Mapping[str, Any],
    *,
    snapshot: Mapping[str, Any] | None = None,
    lock: Mapping[str, Any] | None = None,
    reviews: Sequence[FindingReview] = (),
    records: Sequence[Decision] = (),
    question: str | None = None,
) -> list[ResearchFinding]:
    """One finding per hypothesis of the plan whose main program has a verdict in ``bundle``. The
    claim, its codes and its next step are the main verdict's ``assessment`` and ``next_step``;
    ``records`` are the decision records the premises come from (empty for objects saved before
    them)."""
    snapshot, lock = snapshot or {}, lock or {}
    found: list[ResearchFinding] = []
    programs = {
        p.get("experiment_id"): p.get("program_sha256")
        for p in _list(_dict(bundle.get("replication_package")).get("programs"))
    }
    for hypothesis in _list(plan.get("hypotheses")):
        hid = str(hypothesis.get("id"))
        experiment_id = _dict(hypothesis.get("program")).get("experiment_id") or f"{hid}-main"
        verdict = next(
            (v for v in _list(bundle.get("verdicts")) if v.get("experiment_id") == experiment_id),
            None,
        )
        if verdict is None or not verdict.get("assessment"):
            continue
        assessment = _dict(verdict.get("assessment"))
        inputs = claim_inputs(plan, hid, experiment_id, _list(bundle.get("verdicts")), records)
        open_columns = [
            c
            for c in dict.fromkeys(c for m in inputs["comparisons"] for c in m["columns"])
            if inputs["premises"].get(c, OPEN) == OPEN
        ]
        # the claim holds under every open order only when it was computed and judged
        if assessment.get("value") == "invalid" or "not_computed" in _list(assessment.get("codes")):
            open_columns = []
        answers = _answers(plan, bundle, hid, verdict, assessment, open_columns)
        if assessment.get("led_by"):
            answers = _with_lead(plan, bundle, hid, verdict, assessment, answers)
        conditional = _dict(assessment.get("conditional"))
        exposure = " or ".join(_list(_dict(hypothesis.get("program")).get("exposure"))) or (
            "the exposure"
        )
        decisive, questions, combinations = None, [], []
        if conditional:
            columns = [str(c) for c in _list(conditional.get("columns"))]
            decisive = DecisiveQuestion(
                question=str(conditional.get("question")),
                columns=columns,
                replies=_replies(plan, hid, columns, answers, exposure),
            )
            questions = _questions(plan, hid, columns, records, exposure)
            combinations = _combinations(plan, hid, questions, answers)
        result = next(
            (
                r
                for r in _list(bundle.get("confirmatory_results"))
                if r.get("experiment_id") == experiment_id
            ),
            {},
        )
        state, matched, compared = _computations(result)
        codes = [str(c) for c in _list(assessment.get("codes"))]
        reading, missing = _reading(bundle, hid)
        cited = [a.experiment_id for a in answers if a.experiment_id]
        premises = _premises(
            plan,
            hid,
            records,
            decisive.columns if decisive else open_columns,
            _stated(plan, bundle, hid, experiment_id, records),
        )
        rests_on = {p.record_id for p in premises} | {q.record_id for q in questions}
        graded = _dict(_dict(bundle.get("grade")).get(hid))
        # a grade saved before its bearing limits were listed names its failed requirements
        bearing = _list(graded.get("bearing")) or [
            {
                "kind": "must",
                "text": f"required step not met ({m.get('kind')}, {m.get('source')}): "
                f"{m.get('reason')}",
            }
            for m in _list(graded.get("failed_musts"))
        ]
        claim = str(assessment.get("value"))
        held_open = list(conditional.get("columns") or []) if conditional else open_columns
        across = across_of(plan, hid, answers, records, held_open, combinations)
        lead = answers[0].experiment_id if answers else None
        if across is not None:
            lead = across.lead
        led = next((a for a in answers if a.experiment_id == lead), None)
        rules_out = bound_of(hypothesis, led, state)
        settles = settling_step(state, decisive, verdict, claim)
        sensitivity = sensitivity_of(bundle, hid)
        kind, identification = claim_kind_of(
            records, hypothesis, codes, held_open, bool(conditional), sensitivity
        )
        stands_on_word = (
            kind == "effect"
            and sensitivity is not None
            and assigned_at_random(records, hid) is None
            and _by_measured(
                records,
                hypothesis,
                unclosed(records, hid, [_dict(r) for r in _list(hypothesis.get("rivals"))]),
                held_open,
                bool(conditional),
                sensitivity,
            )
            is not None
        )
        outcome = (_list(_dict(hypothesis.get("program")).get("outcome")) or [""])[0]
        estimates = (
            group_estimates(bundle, hid, str(outcome)) if kind in ("describes", "compares") else []
        )
        others = {str(h.get("id")) for h in _list(plan.get("hypotheses"))} - {hid}
        found.append(
            ResearchFinding(
                hypothesis_id=hid,
                question=_question(snapshot, hypothesis, question)[0],
                question_by=_question(snapshot, hypothesis, question)[1],  # type: ignore[arg-type]
                claim=claim,
                codes=codes,
                reason=_withheld_reason(assessment),
                next_step=settles.kind if settles else None,
                settles=settles,
                exposure=exposure_of(verdict, records, hid),
                comparability=comparability_of(plan, hid, answers),
                answers=answers,
                decisive=decisive,
                questions=questions,
                combinations=combinations,
                premises=premises,
                across=across,
                rules_out=rules_out,
                sizes=_sizes(bundle, hid, experiment_id),
                limits=[
                    *_limits(plan, bundle, snapshot, hid, codes, state, bearing),
                    *(
                        [
                            FindingLimit(
                                text=assumption_limit(sensitivity or {}),
                                source="claim",
                                changes_claim=True,
                            )
                        ]
                        if stands_on_word
                        else []
                    ),
                    *([FindingLimit(text=MAIN_RULE, source="plan")] if across else []),
                    *(
                        [FindingLimit(text=OPEN_SIZE, source="plan")]
                        if across is not None and across.same_claim and not conditional
                        else []
                    ),
                    *(
                        [FindingLimit(text=ACROSS_RULE, source="plan")]
                        if across is not None and len(across.voting) > 1
                        else []
                    ),
                ],
                reviews=[
                    *reviews,
                    # a design finding the plan left open at the lock is among ``reviews`` already
                    *(
                        r
                        for r in stage_reviews(records, others, rests_on - {None})
                        if (r.stage, r.issue) not in {(x.stage, x.issue) for x in reviews}
                    ),
                    *unanswered_challenges(records, rests_on - {None}),
                ],
                provenance=FindingProvenance(
                    spec_hash=lock.get("spec_hash"),
                    program_hash=lock.get("program_hash"),
                    split_digest=lock.get("split_digest"),
                    programs=[
                        {"experiment_id": e, "program_sha256": programs.get(e)} for e in cited
                    ],
                    computations=state,
                    fields_matched=matched,
                    fields_compared=compared,
                ),
                reading=reading,
                reading_missing=missing,
                claim_kind=kind,  # type: ignore[arg-type]
                identification=identification,
                decided_by=decided_by_of(
                    records, hypothesis, codes, held_open, bool(conditional), sensitivity
                ),
                estimates=estimates,
            )
        )
    return found
