"""The student report: the summary of findings, then the decision timeline, in plain words.

Code builds both from the evidence bundle, the plan and the decision log, and calls no model. Every
number is a number of the bundle; a value the bundle does not hold reads "not available"."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from logos_analysis.registry.core import CI_LEVEL
from logos_contract.artifacts import StoryDecision
from logos_contract.artifacts.evidence import CERTAINTY, CERTAINTY_OF_GRADE
from logos_contract.handoff import AnalysisPlan, EvidenceBundle

from logos_execution.report.assessment import computed_once
from logos_execution.report.bundle import METHOD_VERSION
from logos_execution.report.claims import held_claim_of
from logos_execution.report.contribution import contribution
from logos_execution.report.grade import _GRADES
from logos_execution.report.render import (
    _PLAIN_VERDICT,
    ASSOCIATION_NOTE,
    _table,
    fmt,
    fmt_p,
    verdict_level_note,
)
from logos_execution.report.rivals import rival_lines

NOT_AVAILABLE = "not available"
_ODDS_METRIC = "log_odds_ratio"
_LEVEL = f"{CI_LEVEL:.0%}"
_HEADER = [
    "Hypothesis",
    "Outcome and exposure",
    "Rows analysed",
    f"Estimate [{_LEVEL} interval]",
    "In standard deviations of the outcome",
    f"Ratio [{_LEVEL} interval]",
    "Verdict",
    "Certainty",
    "Range in the literature",
    "In plain words",
    "What an unsettled result still tells",
]


def _names(value: Any) -> str:
    return ", ".join(str(v) for v in value) if isinstance(value, list) else str(value)


def _interval(estimate: Mapping[str, Any], scale: Any = float) -> str:
    return f"[{fmt(scale(estimate['ci_low']))}, {fmt(scale(estimate['ci_high']))}]"


def _in_deviations(bundle: EvidenceBundle, hid: str) -> str:
    """The effect in standard deviations of the outcome, as the confounding E-value entry of the
    bundle states it; only a continuous outcome of a causal claim has one."""
    for entry in bundle.robustness:
        is_entry = entry.get("kind") == "confounding_evalue" and entry.get("hypothesis_id") == hid
        if is_entry and entry.get("d") is not None:
            return fmt(entry["d"])
    return NOT_AVAILABLE


def _ratio(estimate: Mapping[str, Any]) -> str:
    """The odds ratio of a binary outcome, with its interval; other outcomes have no ratio."""
    if estimate["metric"] != _ODDS_METRIC:
        return NOT_AVAILABLE
    return f"{fmt(math.exp(estimate['value']))} {_interval(estimate, math.exp)}"


def _literature(hypothesis: Mapping[str, Any]) -> str:
    """The range of published effects, only when the plan's hypothesis carries one."""
    found = hypothesis.get("prior_effect_range")
    if not found:
        return NOT_AVAILABLE
    return f"{fmt(found['low'])} to {fmt(found['high'])} ({found['measure']})"


def _word(certainty: str) -> str:
    return certainty.replace("_", " ")


def _certainty(grade: Mapping[str, Any]) -> str:
    word = _word(CERTAINTY_OF_GRADE[grade["grade"]])
    head = f"Certainty: {word} (grade {grade['grade']}, {grade['points']} points)."
    reasons = grade.get("reasons") or []
    if not reasons:
        return f"{head} Nothing lowered it."
    return f"{head} Lowered because: {'; '.join(reasons)}."


def _how_certainty_is_computed() -> str:
    top = max(_GRADES)
    scale = ", ".join(
        f"grade {letter} is {points} points ({_word(CERTAINTY_OF_GRADE[letter])})"
        for points, letter in _GRADES.items()
    )
    return (
        f"How certainty is computed: a result starts at {top} points. Code takes one point away "
        "for each weakness it finds, and no step adds a point back. "
        f"On that scale {scale}, and fewer points is grade D "
        f"({_word(CERTAINTY_OF_GRADE['D'])}). The four certainty words are those of GRADE: "
        f"{', '.join(_word(c) for c in CERTAINTY)}. Each weakness is listed beside the grade."
    )


def summary_rows(bundle: EvidenceBundle, plan: AnalysisPlan, once: bool = False) -> list[list[Any]]:
    """One row per hypothesis, in the order of the verdicts, with the cells of ``_HEADER``. The
    rows of the results that one computation alone produced (``once``) are kept apart from the
    others: a number that two independent paths did not both produce is not listed as confirmed."""
    items = {h["id"]: h for h in plan.hypotheses}
    mains = {h["program"]["experiment_id"] for h in plan.hypotheses}
    results = {r["experiment_id"]: r for r in bundle.confirmatory_results}
    rows: list[list[Any]] = []
    for verdict in bundle.verdicts:
        if verdict["experiment_id"] not in mains:
            continue
        if computed_once(results.get(verdict["experiment_id"])) != once:
            continue
        hid = verdict["hypothesis_id"]
        item = items.get(hid) or {}
        program = item.get("program") or {}
        estimate = (results.get(verdict["experiment_id"]) or {}).get("estimate")
        word = verdict["verdict"]
        known = estimate is not None
        gives = contribution(word, estimate, item.get("decision_rule") or {})
        rows.append(
            [
                hid,
                f"{_names(program.get('outcome'))} by {_names(program.get('exposure'))}",
                estimate["n_used"] if known else NOT_AVAILABLE,
                f"{fmt(estimate['value'])} {_interval(estimate)}" if known else "no estimate",
                _in_deviations(bundle, hid) if known else NOT_AVAILABLE,
                _ratio(estimate) if known else NOT_AVAILABLE,
                word,
                _certainty(bundle.grade[hid]),
                _literature(item),
                " ".join(
                    filter(None, [_PLAIN_VERDICT.get(word, word), verdict_level_note(verdict)])
                ),
                gives or "nothing to add",
            ]
        )
    return rows


def summary_lines(bundle: EvidenceBundle, plan: AnalysisPlan) -> list[str]:
    lines = ["## Summary of findings", ""]
    lines += _table(_HEADER, summary_rows(bundle, plan))
    lines += ["", _how_certainty_is_computed(), ""]
    if any(held_claim_of(plan, h) != "causal" for h in plan.hypotheses):
        lines += [ASSOCIATION_NOTE, ""]
    for entry in bundle.deviation_log:
        if entry.get("kind") == METHOD_VERSION:
            lines += [f"Method changed after the lock: {entry['reason']}", ""]
    return lines + once_lines(bundle, plan)


def once_lines(bundle: EvidenceBundle, plan: AnalysisPlan) -> list[str]:
    """The results that one computation alone produced, under their own heading. Their second
    computation did not run (the line of each in the checks says why), so none is listed with the
    results above."""
    rows = summary_rows(bundle, plan, once=True)
    if not rows:
        return []
    return [
        "## Computed once",
        "",
        "These results were computed by one path only: the second computation did not run, so "
        "none of them is a confirmed result.",
        "",
        *_table(_HEADER, rows),
        "",
    ]


def _second_path_sentence(result: Mapping[str, Any] | None) -> str:
    found = (result or {}).get("second_path") or {}
    status = found.get("status")
    fields = found.get("fields") or []
    if status == "equal":
        return f"equal on all {len(fields)} compared fields of the estimate."
    if status == "differs":
        apart = "; ".join(
            f"{f['field']}: first computation {fmt(f['published'])}, "
            f"second computation {fmt(f['recomputed'])}"
            for f in fields
            if f["status"] != "match"
        )
        return f"differs ({apart})."
    if status == "unproven":
        return f"not run ({fmt(found.get('reason'))})."
    return "not run for this result."


def _control_sentence(bundle: EvidenceBundle, hid: str) -> str:
    for entry in bundle.robustness:
        if entry.get("hypothesis_id") != hid:
            continue
        if entry.get("kind") == "negative_control_gap":
            return f"not computed ({fmt(entry.get('reason'))})."
        if entry.get("kind") == "negative_control" and entry.get("estimate") is not None:
            flagged = "yes" if entry.get("associated") else "no"
            return (
                f"p value {fmt_p(entry['p'])}; flagged as associated with the exposure: {flagged}."
            )
    return "the plan names no negative control."


def _evalue_sentence(bundle: EvidenceBundle, hid: str) -> str:
    for entry in bundle.robustness:
        if entry.get("hypothesis_id") != hid:
            continue
        if entry.get("kind") == "confounding_evalue_gap":
            return f"not computed ({fmt(entry.get('reason'))})."
        if entry.get("kind") == "confounding_evalue":
            return (
                f"{fmt(entry['point'])} for the estimate and {fmt(entry['interval'])} for the "
                f"interval limit nearest zero; contrast: {fmt(entry.get('contrast'))}."
            )
    return "not computed for this result."


def check_lines(bundle: EvidenceBundle, plan: AnalysisPlan) -> list[str]:
    """For each confirmatory result, the assessment of its claim with its reason (which names each
    rival explanation the design leaves open), then one line for each of three checks: the second
    computation of the estimate, the negative control and the E-value; then one line for each rival
    explanation
    the plan names, with what its test after the unseal shows. A line states the numbers and the
    states code recorded; what they mean for the researcher is for the agent to explain."""
    mains = {h["program"]["experiment_id"]: h for h in plan.hypotheses}
    results = {r["experiment_id"]: r for r in bundle.confirmatory_results}
    rival_tests = [
        e for e in bundle.robustness if e.get("kind") == "post_hoc" and e.get("analysis") == "rival"
    ]
    lines = ["## Checks on each result", ""]
    for verdict in bundle.verdicts:
        item = mains.get(verdict["experiment_id"])
        if item is None:
            continue
        hid = verdict["hypothesis_id"]
        found = verdict.get("assessment") or {}
        why = str(found.get("reason") or "")
        claim = f"- Claim assessment: {found.get('value')}. {why[:1].upper()}{why[1:]}."
        read = (verdict.get("headline") or {}).get("text")
        lines += [
            f"**{hid}**",
            "",
            *([f"- What the data show: {read}"] if read else []),
            *([claim] if found else []),
            f"- Second computation: {_second_path_sentence(results.get(verdict['experiment_id']))}",
            f"- Negative control: {_control_sentence(bundle, hid)}",
            f"- E-value for unmeasured confounding: {_evalue_sentence(bundle, hid)}",
            *rival_lines(rival_tests, hid),
            "",
        ]
    return lines


def _who(decision: StoryDecision) -> str:
    if decision.confirmed:
        return "you"
    return {"agent": "the agent", "code": "a rule of the code", "pi": "the AI reviewer"}.get(
        decision.actor, decision.actor
    )


def _what(decision: StoryDecision) -> str:
    step, _, name = decision.action.rpartition(".")
    if name == "ask":
        return f"question in {step.rpartition('.')[2].replace('_', ' ')}"
    return name.replace("_", " ")


def timeline_lines(decisions: Sequence[StoryDecision]) -> list[str]:
    """One row per logged decision, oldest first: what was decided, who decided, how it ended, the
    reason, the words the researcher typed and the objects it changed."""
    lines = ["## Decision timeline", ""]
    if not decisions:
        return [*lines, "The run logged no decisions.", ""]
    rows = [
        [
            i,
            _what(d),
            _who(d),
            d.outcome,
            d.reason or "none given",
            d.typed or "none",
            ", ".join(d.affected) or "none",
        ]
        for i, d in enumerate(decisions, 1)
    ]
    lines += _table(
        ["Step", "Decision", "Decided by", "Outcome", "Why", "You wrote", "What it changed"], rows
    )
    lines += [
        "",
        "The log does not record which numbers existed when each decision was made.",
        "",
    ]
    return lines


def student_report_md(
    bundle: EvidenceBundle, plan: AnalysisPlan, decisions: Sequence[StoryDecision]
) -> str:
    """The report: the table of findings first, then the timeline of decisions."""
    out = [
        "# Report for the researcher",
        "",
        "Each row below is one hypothesis you tested. The full results are in results.md.",
        "",
    ]
    out += summary_lines(bundle, plan)
    out += check_lines(bundle, plan)
    out += timeline_lines(decisions)
    return "\n".join(out).rstrip("\n") + "\n"
