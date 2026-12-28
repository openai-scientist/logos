"""The critique read by code: the checklist every design goes through before it is submitted, and
how the researcher's answers to it and to the independent critic are kept.

The checklist reads the Protocol against REFORMS modules 5 to 7, the items of a statistical analysis
plan (Gamble et al. 2017) a tabular design needs, the leakage checklist read on the fitted pipeline
in the dry run, and each deviation from the standard. Each item passes, needs a fix, or is a limit
to accept with a reason. An item that breaks a level 1 rule blocks the submission and can only be
fixed. The independent critic (another model) adds its own items; ``points`` reads every item in the
shape all reviews share (``logos_data.review``). With no independent model the design carries the
limit "not reviewed independently" and may still be submitted."""

from __future__ import annotations

import hashlib
from typing import Any

from logos_data.review import ReviewFinding

from logos_design.model import Critique, CritiqueItem, Protocol
from logos_design.parts import SENSITIVITY, received
from logos_design.problems import Problem

NOT_INDEPENDENT = (
    "Not reviewed independently: no model of another family was available for the critique."
)


def _plain(value: Any) -> str:
    if value == "none":
        return "none"
    return str(value).replace("_", " ")


def _item(
    key: str, ref: str, text: str, verdict: str, *, blocking: bool = False, auto: str | None = None
) -> CritiqueItem:
    return CritiqueItem(
        id=f"code:{key}",
        source="code",
        ref=ref,
        text=text,
        verdict=verdict,  # type: ignore[arg-type]
        blocking=blocking,
        resolution="limit" if auto else None,
        reason=auto,
    )


#: how a limit starts when its reviewer asked for a fix
UNFIXED = "Known weakness:"
#: how the plan names a repair of a level 1 point its reviewer could not be asked about
UNCHECKED = "Nobody independent checked this repair"
#: the same, where the reviewer had read an earlier repair of the point and refused it
REFUSED_BEFORE = f"{UNCHECKED}, and the reviewer had found the one before it not enough"
#: how the plan says what changed after its review without touching the main number
CHANGED_AFTER = "Changed after the review:"
PROMISE = "code:promise"
#: what a confirmation too imprecise for its size must say before it is locked
SEALED_ONCE = (
    "The sealed rows are opened once: this confirmation may spend them and stay inconclusive."
)


_LOST = {
    "outcome": "the question is about {asked}, the plan measures {plan}",
    "contrast": "the question compares {asked}, the plan compares {plan}",
    "comparison": "the comparison with {asked} is not in the plan",
    "baseline": "the full model is not compared with the constant baseline",
    "size": "the size that matters was {asked}, the plan uses {plan}",
    "claim": "the question is {asked}, the plan is {plan}",
    "direction": "the hypothesis predicts {asked}, the plan reads {plan}",
    "rows": "the answer was to be read on {asked}, the plan is {plan}",
    "answered_when": "the question is answered when {asked}, the plan says {plan}",
    "population": "the question is about {asked}, the plan is about {plan}",
    "rival": "the explanation '{asked}' the question handed on is not in the plan",
    "confounder": "the question names {asked} as a confounder, the plan has it {plan}",
}


def promise(protocol: Protocol) -> list[str]:
    """What the approved hypothesis asked for and the plan no longer does. The plan may differ,
    but then it answers another question, which only the researcher can decide."""
    found = received(protocol.question, protocol.decisions, protocol.rivals, protocol.level)
    return [_LOST[x.kind].format(asked=x.asked, plan=x.plan) for x in found if x.state == "changed"]


def checklist(protocol: Protocol, *, plan_check: bool = True) -> list[CritiqueItem]:
    """The items code can judge, recomputed on every read: they follow the Protocol. Without
    ``plan_check`` (a bench's ablation) the plan is not read against the approved question."""
    p = protocol
    qtype = p.question_type
    items: list[CritiqueItem] = []
    if plan_check and (lost := promise(p)):
        items.append(
            _item(
                PROMISE.removeprefix("code:"),
                "The approved question",
                f"The plan no longer answers the question as approved: {'; '.join(lost)}.",
                "fix",
            )
        )
    for rival in p.rivals:
        if rival.testable:
            continue
        # the design answers every rival the question named: it tells it apart, or says why not
        items.append(
            _item(
                # named by what it says, so adding or dropping a rival moves no answer
                f"rival:{rival.id or 'r' + text_hash(rival.statement)[:8]}",
                "The approved question's rivals",
                f"Not told apart by this plan: {rival.statement}. Test it (a column to adjust "
                "for or restrict on, a control outcome, or the rival model in the matrix: "
                "decision rival_checks), or say why not.",
                "fix",
                auto=rival.why_not,
            )
        )
    if qtype in ("predict", "compare_methods", "ablation", "forecast"):
        baseline = next((c for c in p.matrix if c.role == "baseline"), None)
        items.append(
            _item(
                "baseline",
                "REFORMS 5b",
                f"A baseline is in the matrix: {baseline.model.replace('_', ' ')}."
                if baseline
                else "No baseline in the matrix.",
                "pass" if baseline else "fix",
                blocking=baseline is None,
            )
        )
    items.append(
        _item(
            "validation",
            "REFORMS 5c-5e, 6a-6c",
            f"Validation by {p.validation.scheme.replace('_', ' ')}"
            + (f", split by {', '.join(p.validation.time_by)}" if p.validation.time_by else "")
            + (
                f", units kept whole by {', '.join(p.validation.group_by)}"
                if p.validation.group_by
                else ""
            )
            + (
                "; every step that learns is fitted inside the folds."
                if p.validation.learned_in_fold
                else "."
            ),
            "pass",
        )
    )
    dry = p.dry_run
    if dry is not None:
        for leak in dry.leakage:
            if leak.status == "not_applicable":
                continue
            items.append(
                _item(
                    f"leak:{leak.code}",
                    f"Leakage {leak.code}",
                    f"{leak.text} {leak.detail}",
                    {"pass": "pass", "fail": "fix", "warn": "limit"}[leak.status],
                    blocking=leak.status == "fail",
                )
            )
    metric = p.analysis.primary_metric
    items.append(
        _item(
            "metric",
            "REFORMS 7a",
            f"One primary metric decides the conclusion: {(metric or 'none').replace('_', ' ')}"
            + (
                "; secondary metrics are reported only: "
                + ", ".join(m.replace("_", " ") for m in p.analysis.secondary_metrics)
                + "."
                if p.analysis.secondary_metrics
                else "."
            ),
            "pass" if metric else "fix",
            blocking=metric is None and qtype != "explore",
        )
    )
    items.append(
        _item(
            "tests",
            "REFORMS 7b-7c; SAP 16-18",
            f"Test: {p.analysis.test.replace('_', ' ')}; {p.analysis.comparisons} comparisons "
            f"counted by code, corrected by {p.analysis.multiplicity.replace('_', ' ')}.",
            "pass",
        )
    )
    if p.decisions.sesoi_unknown:
        items.append(
            _item(
                "rule",
                "SAP 12, 27e; Lakens 2022",
                "No smallest difference that matters: the result is an interval with its sign "
                "only, never 'meaningfully better' or 'equivalent'.",
                "limit",
                auto="The researcher answered 'I don't know'; it is in the questions "
                "for the supervisor.",
            )
        )
    else:
        items.append(_item("rule", "SAP 12, 27e", p.analysis.rule.said(), "pass"))
    precision = p.precision
    if precision is not None and precision.enough is False:
        items.append(
            _item(
                "precision",
                "SAP 11; Lakens 2022",
                precision.note + (f" {SEALED_ONCE}" if p.level == "confirmation" else ""),
                "limit",
                auto="Read before the plan is locked; the conclusion rule stays as written.",
            )
        )
    elif (
        precision is not None
        and precision.half_width is None
        and qtype
        in (
            "compare_groups",
            "describe",
        )
    ):
        items.append(_item("precision", "SAP 11", precision.note, "limit"))
    else:
        items.append(
            _item(
                "precision",
                "SAP 11",
                precision.note
                if precision
                else "The data are fixed: precision is read from the "
                "intervals the analysis reports.",
                "pass",
            )
        )
    if qtype != "explore":
        items.append(
            _item(
                "sensitivity",
                "SAP 27f",
                "Sensitivity analyses fixed now: "
                + (", ".join(SENSITIVITY.get(a, a) for a in p.analysis.sensitivity) or "none")
                + ". They say whether the conclusion holds, never which one to report.",
                "pass" if p.analysis.sensitivity else "fix",
            )
        )
    items.append(
        _item(
            "missing",
            "SAP 28",
            "Rows without the outcome are left out of the analysis. "
            + (p.missing.primary_text if p.missing is not None else "")
            if p.question_type == "compare_groups"
            else "Rows without the outcome are left out of the analysis; missing values of the "
            "variables are imputed inside the folds; other ways run as sensitivity analyses.",
            "pass",
        )
    )
    if p.question.external:
        items.append(
            _item(
                "question",
                "Question stage",
                "The question was typed in by hand: the question stage has not checked it.",
                "limit",
            )
        )
    for deviation in p.deviations:
        items.append(
            _item(
                f"deviation:{deviation.field}",
                "Deviation",
                f"{deviation.field.split('.')[-1].replace('_', ' ').capitalize()} changed from "
                f"the standard's {_plain(deviation.standard_value)} to {_plain(deviation.value)}.",
                "limit",
                auto=deviation.reason,
            )
        )
    return items


#: the limit of an item accepted with no reason given: said, never refused
NO_REASON = "accepted without a stated reason"


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def resolve(items: list[CritiqueItem], answers: dict[str, dict[str, Any]]) -> list[CritiqueItem]:
    """The items with the researcher's answers applied (the last answer to an item counts). An
    answer to a change of the question holds for the changes it was given to (``text_sha256``,
    the hash of the item's text then): a new change waits for its own answer."""
    out = []
    for item in items:
        answer = answers.get(item.id)
        if item.id == PROMISE and (answer or {}).get("text_sha256") != text_hash(item.text):
            answer = None
        if answer is not None and item.verdict != "pass":
            reason = answer.get("reason")
            if answer["resolution"] == "limit" and not (reason or "").strip():
                reason = NO_REASON
            item = item.model_copy(update={"resolution": answer["resolution"], "reason": reason})
        out.append(item)
    return out


def answer_problems(item: CritiqueItem, resolution: str, reason: str | None) -> list[Problem]:
    """Whether this answer may be given to this item."""
    if resolution == "limit" and item.blocking:
        return [
            Problem(
                code="CRITIQUE_BLOCKING",
                field=item.id,
                message="This item breaks a level 1 rule: fix it; it cannot be accepted as a "
                "limit.",
            )
        ]
    return []


def critique(
    protocol: Protocol,
    plan_hash: str,
    *,
    critic_items: list[CritiqueItem] | None,
    answers: dict[str, dict[str, Any]],
    independent: bool,
    model: str | None,
    ran: bool,
    plan_check: bool = True,
) -> Critique:
    items = checklist(protocol, plan_check=plan_check) + list(critic_items or [])
    if ran and not independent:
        items.append(
            CritiqueItem(
                id="code:independent",
                source="code",
                ref="CRITIC_NOT_INDEPENDENT",
                text=NOT_INDEPENDENT,
                verdict="limit",
                resolution="limit",
                reason="No independent model: the Project Manager sees this warning.",
            )
        )
    return Critique(
        plan_hash=plan_hash,
        items=resolve(items, answers),
        independent=independent,
        model=model,
        note="" if ran else "The independent critique has not run on this version yet.",
    )


def points(critique: Critique, checks: dict[str, Any] | None = None) -> list[ReviewFinding]:
    """The items that did not pass. An item that breaks a level 1 rule is settled by a fix; one of
    the reviewer's only once the reviewer, reading the plan as it is now, finds it settled
    (``checks``): a reason alone is not a fix. Where the reviewer could not be asked (``resolved``
    None), the repair goes with the plan as a limitation. A change of the question is settled by the
    researcher, who accepts it."""
    out = []
    for item in critique.items:
        if item.verdict == "pass":
            continue
        rule = "meaning" if item.id == PROMISE else "level_one" if item.blocking else None
        outcome, check = item.resolution, (checks or {}).get(item.id, {})
        if item.id == PROMISE:
            outcome = outcome if outcome == "limit" else None
        elif item.blocking:
            unread = item.source == "critic" and check.get("resolved", False) is False
            outcome = None if outcome != "fixed" else "confirmed" if unread else outcome
        out.append(ReviewFinding(
            index=item.id,
            text=item.text,
            severity="high" if item.verdict == "fix" else "low",
            evidence=[item.ref],
            clear_when="Fix it at its step." if rule else "",
            rule=rule,
            outcome=outcome,
        ))  # fmt: skip
    return out


def critique_problems(
    critique: Critique | None, *, required: bool, checks: dict[str, Any] | None = None
) -> list[Problem]:
    """What the critique still stops."""
    if critique is None or (required and critique.note):
        return [
            Problem(
                code="SUBMISSION_NOT_READY",
                field="critique",
                message="Run the critique on this version of the design.",
            )
        ]
    problems = []
    for point in points(critique, checks):
        if not point.stops:
            continue
        ref, check = point.evidence[0], (checks or {}).get(point.index)
        if point.rule == "meaning":
            code = "QUESTION_CHANGED"
            message = (
                f"{point.text} Restore it in the plan, or the researcher accepts the change with "
                "a reason."
            )
        elif not point.rechecked:
            code = "CRITIQUE_BLOCKING"
            message = f"Blocking ({ref}): {point.text} {point.clear_when}"
        else:
            code = "SUBMISSION_NOT_READY"
            message = (
                f"Ask the reviewer to check your fix ({ref}) on the plan as it is."
                if check is None
                else f"The reviewer finds the plan does not yet fix it ({ref}): "
                f"{check.get('why', '')}"
            )
        problems.append(Problem(code=code, field=str(point.index), message=message))
    return problems


def accepted_limits(
    critique: Critique | None, checks: dict[str, Any] | None = None
) -> list[str]:
    """What the plan carries as a limit. A note the reviewer asked to fix and nobody fixed says
    so: a reader must not take a known flaw for a limit of the data. A note of the reviewer, or a
    limit code found, that nobody answered goes with the plan too: it holds nothing back and is not
    lost. So does a repair nobody independent could check (``checks``)."""
    if critique is None:
        return []
    return [
        f"{(checks or {})[i.id].get('why') or UNCHECKED}: {i.text}" for i in critique.items
        if i.blocking and i.resolution == "fixed"
        and (checks or {}).get(i.id, {}).get("resolved", False) is None
    ] + [
        (f"{UNFIXED} " if item.verdict == "fix" else "")
        + (f"{item.text} ({item.reason})" if item.reason else item.text)
        for item in critique.items
        if (item.resolution == "limit" and item.id != "code:independent")
        or (
            item.resolution is None
            and not item.blocking
            and item.id != PROMISE
            and (item.source == "critic" or item.verdict == "limit")
        )
    ] + ([NOT_INDEPENDENT] if any(i.id == "code:independent" for i in critique.items) else [])
