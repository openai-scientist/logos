"""Step B6 read by code: the checklist every design goes through before it is submitted, and how
the researcher's answers to it and to the independent critic are kept.

The checklist reads the Protocol against REFORMS modules 5 to 7, the items of a statistical
analysis plan (Gamble et al. 2017) a tabular design needs, the leakage checklist read on the
fitted pipeline in B5, and each deviation from the standard. Each item passes, needs a fix, or is
a limit to accept with a reason. An item that breaks a level 1 rule blocks the submission and can
only be fixed (EX-ED-14). The independent critic (another model, run once per version to submit)
adds its own items; with no independent model the design carries the limit "not reviewed
independently" and may still be submitted (EX-ED-15)."""

from __future__ import annotations

from typing import Any

from logos_design.model import Critique, CritiqueItem, Protocol
from logos_design.problems import Problem

#: The constant prediction a comparison may be read against (``fill.CONSTANT``).
CONSTANT = ("constant", "no_skill")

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


def checklist(protocol: Protocol) -> list[CritiqueItem]:
    """The items code can judge, recomputed on every read: they follow the Protocol."""
    p = protocol
    qtype = p.question_type
    items: list[CritiqueItem] = []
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
                auto="The researcher answered 'I don't know' (EX-ED-08); it is in the questions "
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
    if precision is not None and precision.enough is False:
        items.append(
            _item(
                "precision",
                "SAP 11; Lakens 2022",
                precision.note,
                "limit",
                blocking=p.level == "confirmation",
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
                + (", ".join(a.replace("_", " ") for a in p.analysis.sensitivity) or "none")
                + ". They say whether the conclusion holds, never which one to report.",
                "pass" if p.analysis.sensitivity else "fix",
            )
        )
    items.append(
        _item(
            "missing",
            "SAP 28",
            "Rows without the outcome are left out of the analysis; missing values of the "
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
                "Deviation (BR-ED-10)",
                f"{deviation.field.split('.')[-1].replace('_', ' ').capitalize()} changed from "
                f"the standard's {_plain(deviation.standard_value)} to {_plain(deviation.value)}.",
                "limit",
                auto=deviation.reason,
            )
        )
    return items


def resolve(items: list[CritiqueItem], answers: dict[str, dict[str, Any]]) -> list[CritiqueItem]:
    """The items with the researcher's answers applied (the last answer to an item counts)."""
    out = []
    for item in items:
        answer = answers.get(item.id)
        if answer is not None and item.verdict != "pass":
            item = item.model_copy(
                update={"resolution": answer["resolution"], "reason": answer.get("reason")}
            )
        out.append(item)
    return out


def answer_problems(item: CritiqueItem, resolution: str, reason: str | None) -> list[Problem]:
    """Whether this answer may be given to this item."""
    if resolution == "limit" and item.blocking:
        return [
            Problem(
                code="EX-ED-14",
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
) -> Critique:
    items = checklist(protocol) + list(critic_items or [])
    if ran and not independent:
        items.append(
            CritiqueItem(
                id="code:independent",
                source="code",
                ref="EX-ED-15",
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


def critique_problems(critique: Critique | None, *, required: bool) -> list[Problem]:
    """What the critique still stops (BR-ED-11, EX-ED-14)."""
    if critique is None or (required and critique.note):
        return [
            Problem(
                code="BR-ED-11",
                field="critique",
                message="Run the critique (step B6) on this version of the design.",
            )
        ]
    problems = []
    for item in critique.items:
        if item.verdict == "pass":
            continue
        if item.blocking and item.resolution != "fixed":
            problems.append(
                Problem(
                    code="EX-ED-14",
                    field=item.id,
                    message=f"Blocking ({item.ref}): {item.text} Fix it at its step.",
                )
            )
    return problems


def accepted_limits(critique: Critique | None) -> list[str]:
    if critique is None:
        return []
    return [
        f"{item.text} ({item.reason})" if item.reason else item.text
        for item in critique.items
        if item.resolution == "limit" and item.id != "code:independent"
    ] + ([NOT_INDEPENDENT] if any(i.id == "code:independent" for i in critique.items) else [])
