"""The finding of each hypothesis, built by code from the bundle's computed results, the claim the
locked rule allows (``verdict.judge_claim``), the comparisons the lock fixed and the decision
records. The execution stage calls it when it publishes the bundle; a saved bundle without
findings is read through the same functions.

Every number of a finding is copied from a computed result; nothing here estimates. Plain dicts
in (the wire form of the plan, the bundle and the other objects), ``ResearchFinding`` out."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from logos_contract.handoff_decisions import (
    ADJUSTMENT_SET,
    COLUMN_TIME,
    EXPOSURE_FORM,
    FAMILY,
    MARGIN,
    ROWS_KEPT,
    Decision,
    in_force,
)
from logos_contract.handoff_finding import (
    DecisiveQuestion,
    FindingAnswer,
    FindingLimit,
    FindingPremise,
    FindingProvenance,
    FindingReply,
    FindingReview,
    PracticalSize,
    ResearchFinding,
    ShapeLevel,
)

from logos_analysis.verdict import (
    CONFIRMED,
    OPEN,
    STANDING,
    UNCONFIRMED_COLUMN,
    UNCONFIRMED_SET,
)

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
    "not_fresh": "Earlier runs already unsealed this claim on these rows: this is a second look "
    "at seen rows, not a new test.",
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
    when the objects carry records (a researcher's word is confirmed, a record an agent or code
    stands behind is standing, anything else is open); else the plan's own fields (its
    researcher answers and the agent's stated orders)."""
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
    return {
        **{c: STANDING for c in _dict(entry.get("timing_agent_order"))},
        **{c: CONFIRMED for c in _dict(entry.get("timing_answers"))},
    }


def _forks(plan: Mapping[str, Any], hid: str) -> list[dict[str, Any]]:
    return _list(_dict(_dict(plan.get("robustness")).get(hid)).get("forks"))


def _hypothesis(plan: Mapping[str, Any], hid: str) -> dict[str, Any]:
    return next((h for h in _list(plan.get("hypotheses")) if h.get("id") == hid), {})


def claim_inputs(
    plan: Mapping[str, Any],
    hid: str,
    experiment_id: str,
    forks: Sequence[Mapping[str, Any]],
    records: Sequence[Decision] = (),
) -> dict[str, Any]:
    """What ``verdict.judge_claim`` reads of the locked plan and the fork verdicts for the main
    program ``experiment_id`` of hypothesis ``hid``: each comparison fork that moves columns of
    unconfirmed order, with its verdict, the columns it moves and its change as its premise; the
    state of each column's order (``premise_states``); the main program and the exposure."""
    entry = _dict(_dict(plan.get("robustness")).get(hid))
    comparisons: list[dict[str, Any]] = []
    for fork in _forks(plan, hid):
        kind = fork.get(COMPARISON)
        if kind not in (UNCONFIRMED_SET, UNCONFIRMED_COLUMN):
            continue
        columns = (
            entry.get("timing_unconfirmed") if kind == UNCONFIRMED_SET else [fork.get("column")]
        )
        fork_id = _dict(fork.get("program")).get("experiment_id")
        found = next((v for v in forks if v.get("experiment_id") == fork_id), None)
        if found is None or not columns:
            continue
        comparisons.append(
            {
                "kind": kind,
                "columns": [c for c in columns if c],
                "verdict": found["verdict"],
                "experiment_id": fork_id,
                **({"premise": fork["change"]} if fork.get("change") else {}),
            }
        )
    named = list(dict.fromkeys(c for m in comparisons for c in m["columns"]))
    program = _dict(_hypothesis(plan, hid).get("program"))
    return {
        "comparisons": comparisons,
        "premises": premise_states(entry, records, named),
        "experiment_id": experiment_id,
        "exposure": list(program.get("exposure") or []),
    }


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
) -> list[FindingAnswer]:
    unit = _unit(_hypothesis(plan, hid))
    conditional = _dict(assessment.get("conditional"))
    if conditional:
        moved = {
            _dict(f.get("program")).get("experiment_id"): (
                _list(_dict(_dict(plan.get("robustness")).get(hid)).get("timing_unconfirmed"))
                if f.get(COMPARISON) == UNCONFIRMED_SET
                else [f.get("column")]
            )
            for f in _forks(plan, hid)
        }
        return [
            FindingAnswer(
                premise=str(a.get("premise") or ""),
                columns=[str(c) for c in moved.get(a.get("experiment_id")) or [] if c],
                experiment_id=a.get("experiment_id"),
                verdict=str(a.get("verdict")),
                claim=str(a.get("claim")),
                unit=unit,
                **_estimate(bundle, a.get("experiment_id")),
            )
            for a in _list(conditional.get("answers"))
        ]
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
) -> list[FindingLimit]:
    """Each limit once, most consequential first: the computation, the claim's own codes, the
    shape, who the rows speak for, then the table. Why a withheld claim is withheld is the
    finding's ``reason``, not a limit."""
    found: list[FindingLimit] = []
    if computations == "computed once":
        found.append(
            FindingLimit(
                text="Computed once: the second, independent computation did not run.",
                source="computation",
            )
        )
    elif computations == "differs":
        found.append(
            FindingLimit(text="The two independent computations differ.", source="computation")
        )
    for code in codes:
        if code in _CODE_LIMITS:
            found.append(FindingLimit(text=_CODE_LIMITS[code], source="claim"))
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
    for text in _list(hypothesis.get("population_limitations")):
        found.append(FindingLimit(text=str(text), source="rows"))
    for text in _list(snapshot.get("table_limits")):
        found.append(FindingLimit(text=str(text), source="table"))
    seen: set[str] = set()
    return [x for x in found if not (x.text in seen or seen.add(x.text))]


def _computations(result: Mapping[str, Any]) -> tuple[str, int | None, int | None]:
    if not result.get("estimate"):
        return "not computed", None, None
    second = _dict(result.get("second_path"))
    fields = _list(second.get("fields"))
    matched = len([f for f in fields if _dict(f).get("status") == "match"])
    state = {"equal": "agreed", "differs": "differs"}.get(
        str(second.get("status")), "computed once"
    )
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
        answers = _answers(plan, bundle, hid, verdict, assessment)
        conditional = _dict(assessment.get("conditional"))
        exposure = " or ".join(_list(_dict(hypothesis.get("program")).get("exposure"))) or (
            "the exposure"
        )
        decisive = None
        if conditional:
            columns = [str(c) for c in _list(conditional.get("columns"))]
            decisive = DecisiveQuestion(
                question=str(conditional.get("question")),
                columns=columns,
                replies=_replies(plan, hid, columns, answers, exposure),
            )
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
        found.append(
            ResearchFinding(
                hypothesis_id=hid,
                question=_question(snapshot, hypothesis, question)[0],
                question_by=_question(snapshot, hypothesis, question)[1],  # type: ignore[arg-type]
                claim=str(assessment.get("value")),
                codes=codes,
                reason=_withheld_reason(assessment),
                next_step=verdict.get("next_step"),
                answers=answers,
                decisive=decisive,
                premises=_premises(
                    plan,
                    hid,
                    records,
                    decisive.columns if decisive else [],
                    _stated(plan, bundle, hid, experiment_id, records),
                ),
                sizes=_sizes(bundle, hid, experiment_id),
                limits=_limits(plan, bundle, snapshot, hid, codes, state),
                reviews=list(reviews),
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
            )
        )
    return found
