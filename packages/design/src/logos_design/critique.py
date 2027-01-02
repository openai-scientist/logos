"""The critique read by code: the checklist every design goes through before it is submitted, and
how the researcher's answers to it and to the independent critic are kept.

The checklist reads the Protocol against REFORMS modules 5 to 7, the items of a statistical analysis
plan (Gamble et al. 2017) a tabular design needs, the leakage checklist read on the fitted pipeline
in the dry run, and each deviation from the standard. Each item passes, needs a fix, or is a limit
to accept with a reason. An item that breaks a level 1 rule blocks the submission as long as code
finds it broken (``fails``): only a change of the plan clears it. The independent critic (another
model) adds its own items; ``points`` reads every item in the shape all reviews share
(``logos_data.review``). With no independent model the design carries the limit "not reviewed
independently" and may still be submitted."""

from __future__ import annotations

import hashlib
from typing import Any

from logos_data.review import Point

from logos_design.model import Critique, CritiqueItem, Protocol
from logos_design.parts import PREDICTIVE, SENSITIVITY, received
from logos_design.problems import Problem
from logos_design.standard import CONSTANT

#: the same whether no reviewer was set or the review failed: the record of the review says which
NOT_INDEPENDENT = "Not reviewed independently"


#: what clears a point that breaks one of the level 1 rules
CLEAR_WHEN = "Fix it at its step."
#: The level 1 rules a point may name: it blocks a submission only where code's own check failed.
LEVEL_ONE = {
    "time_order": "Data in time order is split by time.",
    "units_whole": "A unit with several rows stays on one side of every split.",
    "learning_in_folds": "Every step that learns from data runs inside the folds.",
    "baseline": "A prediction or a comparison of models has a baseline.",
    "rule_before_results": "The decision rule is fixed before any result.",
    "no_leaking_columns": "No forbidden column or column measured after the outcome is used.",
}
#: What code checks of each level 1 rule: the dry run's leakage items that read it.
CHECKED_BY = {
    "time_order": ("L3.1",),
    "units_whole": ("L3.2",),
    "learning_in_folds": ("L1.1", "L1.2"),
    "no_leaking_columns": ("L2",),
}


def fails(protocol: Protocol, rule: str) -> bool:
    """Whether code's own check found ``rule`` broken in ``protocol``: a leakage item of the dry
    run failed, the matrix lacks a baseline, or no decision rule is written. What is not checked
    yet has not failed: the dry run checks it, and a failure there stops the plan by itself."""
    if rule == "baseline":
        # a comparison of groups is read against its own second group
        return protocol.question_type in PREDICTIVE and not any(
            c.role == "baseline" for c in protocol.matrix
        )
    if rule == "rule_before_results":
        return not protocol.analysis.rule.text.strip()
    found = protocol.dry_run.leakage if protocol.dry_run else []
    return any(x.code in CHECKED_BY[rule] and x.status == "fail" for x in found)


def code_saw(protocol: Protocol, rule: str) -> str:
    """What code's own check found of ``rule``, said beside a point on it: the reader weighs the
    reviewer's doubt against it."""
    codes, dry = CHECKED_BY.get(rule, ()), protocol.dry_run
    if codes and dry is None:
        return "not run yet; the dry run does it"
    return "; ".join(f"{x.code} {x.status.replace('_', ' ')}: {x.detail}"
                     for x in (dry.leakage if dry else []) if x.code in codes)  # fmt: skip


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


#: how a limit starts when it is what the reviewer thinks
REVIEWER = "The reviewer's opinion:"
#: how the plan says what changed after its review without touching the main number
CHANGED_AFTER = "Changed after the review:"
#: the first words of a limit: what was asked of another Workspace and is still to come
WAITING = "Asked for and not answered before the plan was submitted:"
#: the first words of a limit: the plan reads a version Data replaced or withdrew, and why
STAYS = "This plan stays on the data version it was made on."
#: the first words of a limit: the question was handed on again since, and what changed in it
NEWER = "A newer version of the question exists."
#: the first words of a limit: the choices made for the question before
OPEN_AGAIN = "Not confirmed since the question changed:"
#: the first words of a limit: how many cells are blank was not counted
UNCOUNTED = "Blank cells were not counted."
#: the limits the page a plan is approved from shows; the first is how one locked before said it
SHOWN = ("Known weakness:", REVIEWER, CHANGED_AFTER, WAITING, NEWER, OPEN_AGAIN, STAYS, UNCOUNTED)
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
        items.append(
            _item(
                # named by what it says, so adding or dropping a rival moves no answer
                f"rival:{rival.id or 'r' + text_hash(rival.statement)[:8]}",
                "The approved question's rivals",
                f"Not told apart by this plan: {rival.statement}.",
                "limit",
                auto=rival.why_not,
            )
        )
    if qtype in PREDICTIVE:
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
        if p.analysis.rule.template == "comparison_min_effect_equivalence":
            # The rule reads the interval on both sides; a hypothesis may claim one side only
            # ("adds at most", "at least"): which of the rule's conclusions answers it is fixed
            # now (C01's H2 claimed "at most 0.01" and was answered "equivalent", a reading the
            # critic and the reviewer of its results both questioned).
            items.append(
                _item(
                    "rule-side",
                    "SAP 12; Lakens 2018",
                    "The rule reads the interval on both sides (better by a meaningful amount, "
                    "equivalent, unclear, worse). If the hypothesis claims one side only (at "
                    "least, at most, no worse than), name now which conclusion answers it, so the "
                    "result is not read both ways after the run.",
                    "limit",
                )
            )
    floor = [c for c in p.matrix if c.model in CONSTANT]
    if floor and len([c for c in p.matrix if c.model not in CONSTANT]) == 1:
        # A constant prediction scores the chance value of a ranking metric by construction (the
        # standard's own definition of ``no_skill``): beating it shows only that the model
        # predicts at all (C01's H1, LR over it at ROC AUC 0.997, was called trivial by an
        # outside reviewer).
        items.append(
            _item(
                "floor",
                "REFORMS 5b; TRIPOD+AI 12",
                "The only comparison is with a constant prediction, which a ranking metric scores "
                "at chance by construction: beating it shows that the model predicts at all, not "
                "that it is useful. Add a stronger comparator (a model on one variable, a "
                "published model) for a claim of value, or read this comparison as a floor check.",
                "limit",
            )
        )
    precision = p.precision
    if precision is not None and qtype in ("compare_groups", "describe"):
        said = precision.note + (f" {SEALED_ONCE}" if p.level == "confirmation" else "")
        items.append(_item("precision", "SAP 11; Lakens 2022", said, "limit"))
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
    uncounted = p.missing is not None and p.missing.largest is None and qtype != "explore"
    items.append(
        _item(
            "missing",
            "SAP 28",
            (f"{UNCOUNTED} " if uncounted else "")
            + (
                "Rows without the outcome are left out of the analysis. "
                + (p.missing.primary_text if p.missing is not None else "")
                if p.question_type == "compare_groups"
                else "Rows without the outcome are left out of the analysis; missing values of the "
                "variables are imputed inside the folds; other ways run as sensitivity analyses."
            ),
            "limit" if uncounted else "pass",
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
                f"the platform's default of {_plain(deviation.standard_value)} to "
                f"{_plain(deviation.value)}.",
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
            given = {k: v for k, v in answer.items() if k in CritiqueItem.model_fields}
            item = item.model_copy(update=given | {"reason": reason})
        out.append(item)
    return out


def by_code(item: CritiqueItem) -> bool:
    """Whether code alone says if this item still breaks its rule: an older one names no rule."""
    return item.source == "code" or bool(item.rule)


def answer_problems(item: CritiqueItem, resolution: str) -> list[Problem]:
    """Whether this answer may be given to this item."""
    if item.blocking and resolution != "fixed":
        clears = "it clears by itself" if by_code(item) else "answer `fixed`"
        return [
            Problem(
                code="CRITIQUE_BLOCKING",
                field=item.id,
                message=f"This item breaks a level 1 rule: change the plan, and {clears}; it "
                "cannot be accepted as a limit.",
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
    items = checklist(protocol, plan_check=plan_check) + [
        i.model_copy(update={"blocking": fails(protocol, i.rule)}) if i.rule else i
        for i in critic_items or []
    ]
    if ran and not independent:
        items.append(
            CritiqueItem(
                id="code:independent",
                source="code",
                ref="CRITIC_NOT_INDEPENDENT",
                text=f"{NOT_INDEPENDENT}.",
                verdict="limit",
                resolution="limit",
            )
        )
    return Critique(
        by_point=True,
        plan_hash=plan_hash,
        items=resolve(items, answers),
        independent=independent,
        model=model,
        note="" if ran else "The independent critique has not run on this version yet.",
    )


def points(critique: Critique) -> list[Point]:
    """The items that did not pass. One that breaks a level 1 rule stops the plan while code finds
    it broken: no answer settles it. A change of the question is settled by the researcher, who
    accepts it. Any other is answered, and closed by the reviewer."""
    out = []
    for item in critique.items:
        if item.verdict == "pass":
            continue
        rule = "meaning" if item.id == PROMISE else item.rule or "level_one"
        answer, closed = item.resolution, item.closed
        if answer == "answered":
            answer = "disagree"
        if not critique.by_point and item.source == "critic" and answer in ("fixed", "disagree"):
            # one that blocked could be locked with a repair nobody had read: the limits say which
            closed = None if item.blocking else True
        if item.id == PROMISE and answer != "limit" or (item.blocking and by_code(item)):
            answer = closed = None
        out.append(Point(
            id=item.id,
            text=item.text,
            where=item.where or item.ref,
            harm=item.harm,
            evidence=[item.ref],
            important=item.verdict == "fix",
            clear_when=CLEAR_WHEN,
            rule=rule if item.blocking or item.id == PROMISE else None,
            answer=answer,
            reason=item.reason or "",
            by=item.by or "the assistant",
            closed=closed,
            why=item.why,
        ))  # fmt: skip
    return out


def critique_problems(critique: Critique | None, *, required: bool) -> list[Problem]:
    """What the critique still stops."""
    if critique is None or (required and critique.note):
        return [
            Problem(
                code="SUBMISSION_NOT_READY",
                field="critique",
                message="Run the critique on this version of the design.",
            )
        ]
    return [
        Problem(
            code="QUESTION_CHANGED",
            field=PROMISE,
            message=f"{point.text} Restore it in the plan, or the researcher accepts the change "
            "with a reason.",
        )
        if point.id == PROMISE
        else Problem(
            code="CRITIQUE_BLOCKING",
            field=str(point.id),
            message=f"Blocking ({point.evidence[0]}): {point.text} {point.clear_when}",
        )
        for point in points(critique)
        if point.stops
    ]


def accepted_limits(critique: Critique) -> list[str]:
    """What the plan carries as a limit: what code found and nothing answers better, and each
    point of its reviewer that ``travels``, with its answer. That one says whose it is: a
    reader must not take it for a limit of the data."""
    out = []
    for p in points(critique):
        if str(p.id).startswith("code:"):
            if p.answer == "limit" or (p.answer is None and p.level == "minor"):
                out.append(f"{p.text} ({p.reason})" if p.reason else p.text)
        elif p.travels and p.level != "minor" and not p.stops:
            out.append(f"{REVIEWER} {p.text} ({p.stands})")
    return out
