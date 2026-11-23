"""The finding of each hypothesis as one page a researcher reads in two minutes, built by code from
the evidence bundle alone.

Every number on the page is copied from a computed result of the bundle (S1), or computed here by
a closed form from one (how strong an unrecorded cause would have to be). The page says the
question, the answer in plain words with its number and interval, what the answer does and does
not show (the causes of both left open, named as the decision records name them), what was
assumed and who decided it, what would change the conclusion and what to do next. A model's
reading of the result is placed under its own heading as a reading; it decides nothing.

A rival the decision records settle (``settled_order``) is not listed as open: the page says on
what ground it is settled. A part of the plan that code built from the researcher's answers is
credited to them. The page claims no more than the claim assessment allows: an association stays
an association, whatever its verdict."""

from __future__ import annotations

import ast
import re
from collections.abc import Mapping, Sequence
from typing import Any

from logos_analysis.verdict import place_words
from logos_contract.handoff_decisions import (
    ADJUSTMENT_SET,
    COLUMN_TIME,
    MARGIN,
    QUESTION_COLUMN,
    Decision,
    ground_words,
    in_force,
    settled_order,
    unmeasured_causes,
)
from logos_contract.handoff_finding import ResearchFinding
from logos_contract.words import CLAIM_KIND_WORDS, RIVAL_WORDS

#: A line of ``ResearchFinding.decided_by``: a rival, closed or open, by kind and columns.
_DECIDED_RIVAL = re.compile(r"^(open|closed) ([a-z_]+)(?: on (.+?))?(?:: (.*))?$")
_DECIDED_STATE = {"open": "still open", "closed": "ruled out"}
#: How the claim reads to a researcher, from the claim value and its codes; never a bare
#: "supported" beside an association.
_CLAIM = {
    "supported": "The data agree with the prediction",
    "unsupported": "The data do not support the prediction",
    "inconclusive": "The data do not settle the question",
    "invalid": "No answer can be given",
    "conditional": "The answer turns on a fact you own",
    "exploratory": "The data agree with the prediction on all rows; this is exploratory, not "
    "confirmed",
}
#: A locked verdict that says more than the claim value: no difference that matters, or the
#: other direction.
_VERDICT = {
    "equivalent": "The data show no difference large enough to matter",
    "trivial": "The data show a difference, but smaller than the one that matters",
    "contradicted": "The data point the other way from the prediction",
    "size_ruled_out": "The data rule out the predicted size of the effect",
}
_WHO = {"researcher": "you", "agent": "the agent", "code": "a rule of code"}
_STANDS = {
    "confirmed": "confirmed",
    "standing": "stated with a reason, not confirmed by you",
    "proposed": "proposed; nobody confirmed it",
    "open": "open",
}
_PREMISE = {
    ADJUSTMENT_SET: "Adjusted for",
    "exposure_form": "How the exposure enters",
    "rows_kept": "Rows kept",
    "family": "Model",
    MARGIN: "Smallest difference that matters",
}
_OPEN = "open: "
_TEMPLATE = re.compile(r"\{\{\s*([\w.\-]+)\s*\}\}")


def _n(value: Any) -> str:
    if value is None:
        return "not computed"
    if isinstance(value, int):
        return str(value)
    return f"{float(value):.3g}" if abs(float(value)) < 1000 else f"{float(value):,.0f}"


def _records(bundle: Mapping[str, Any]) -> list[Decision]:
    return [Decision.model_validate(r) for r in bundle.get("decisions") or []]


def _pair(records: Sequence[Decision], finding: ResearchFinding) -> tuple[str, str]:
    """The exposure and the outcome of this finding's hypothesis: from the unit of its answer
    ("<outcome> units per one unit of <exposure>"), else the column whose levels its rows keep,
    else the columns the run's question maps to (one pair for the whole run)."""
    unit = finding.answers[0].unit if finding.answers else ""
    outcome = unit.split(" units", 1)[0] if " units" in unit else ""
    exposure = unit.rsplit(" of ", 1)[1] if " per one unit of " in unit else ""
    if not exposure:
        kept = next((p.value for p in finding.premises if p.kind == "rows_kept"), None)
        groups = (kept or {}).get("population") or [] if isinstance(kept, dict) else []
        exposure = str(groups[0].get("variable") or "") if len(groups) == 1 else ""
    for r in records:
        if r.kind == QUESTION_COLUMN and r.status != "overruled" and isinstance(r.value, dict):
            side, column = r.subject.split(":", 1)[0], str(r.value.get("column") or "")
            if side == "exposure" and not exposure:
                exposure = column
            if side == "outcome" and not outcome:
                outcome = column
    return exposure, outcome


def _verdict(bundle: Mapping[str, Any], hid: str) -> Mapping[str, Any]:
    return next(
        (
            v
            for v in bundle.get("verdicts") or []
            if v.get("hypothesis_id") == hid and v.get("assessment")
        ),
        {},
    )


def _open_rivals(verdict: Mapping[str, Any]) -> list[str]:
    """The rivals the claim assessment names as open, in its own words."""
    reason = str((verdict.get("assessment") or {}).get("reason") or "")
    if _OPEN not in reason:
        return []
    return [p.strip() for p in reason.split(_OPEN, 1)[1].split("; ") if p.strip()]


def _bias_line(answer: Any) -> str:
    """How strong an unrecorded cause of both would have to be to explain the difference away,
    for a difference between two groups, by the closed form of a binary unmeasured cause with no
    interaction (VanderWeele and Arah, 2011): its effect on the outcome times how much more
    common it is among the exposed equals the estimate."""
    if answer.estimate is None or "between the two groups" not in answer.unit:
        return ""
    estimate, low = abs(answer.estimate), answer.ci_low
    unit = answer.unit.split(" units", 1)[0]
    examples = [
        f"one that moves {unit} by {_n(effect)} points must be {_n(100 * estimate / effect)} "
        "percentage points more common among those exposed"
        for effect in (estimate * 1.5, estimate * 2.5)
    ]
    to_zero = ""
    if low is not None and answer.ci_high is not None and low > 0:
        to_zero = (
            f" To bring the interval down to no difference, that product need only reach {_n(low)}."
        )
    return (
        f"An unrecorded cause explains the whole difference only if its effect on {unit} times "
        f"how much more common it is among those exposed reaches {_n(estimate)}: for example, "
        f"{'; or '.join(examples)}.{to_zero}"
    )


def _credit(records: Sequence[Decision], premise: Any) -> str:
    """Who made a premise, crediting the researcher when every column of a set code built is one
    they placed before the exposure."""
    if premise.kind == ADJUSTMENT_SET and premise.by == "code" and premise.value:
        said = [in_force(records, COLUMN_TIME, c) for c in premise.value]
        if all(
            r is not None and (r.by, r.status, r.value) == ("researcher", "confirmed", "before")
            for r in said
        ):
            return "built by code from your answer that each was fixed before the exposure"
    return f"{_WHO.get(str(premise.by), 'nobody')}, {_STANDS.get(premise.state, premise.state)}"


def _value(value: Any) -> str:
    if isinstance(value, list):
        return ", ".join(map(str, value)) or "none"
    if isinstance(value, dict):
        groups = [
            f"rows with {p.get('variable')} {' or '.join(map(str, p.get('levels') or []))}"
            for p in value.get("population") or []
            if p.get("levels")
        ]
        return "; ".join(groups) or "all rows of the confirmation part"
    return str(value).replace("_", " ")


def _limit(text: str) -> str:
    """A limit in words; a requirement kept as its fields reads as a sentence."""
    try:
        fields = ast.literal_eval(text) if text.startswith("{") else None
    except (ValueError, SyntaxError):
        fields = None
    if not isinstance(fields, dict) or "requirement" not in fields:
        return text
    why = str(fields.get("why") or "").replace("_", " ")
    return f'the question asks about "{fields["requirement"]}" ({fields.get("column")}): {why}'


def _coded(text: str) -> str:
    """``text`` with the step and requirement codes of the table in words."""
    return re.sub(r"\b[a-z]+(?:_[a-z]+)+\b", lambda m: m.group(0).replace("_", " "), text)


def _filled(text: str, facts: Mapping[str, Any]) -> str:
    """A model's text with each mark replaced by the computed fact it names."""
    return _TEMPLATE.sub(lambda m: _n(facts[m.group(1)]) if m.group(1) in facts else "?", text)


def _reading(finding: ResearchFinding, facts: Mapping[str, Any]) -> list[str]:
    reading = finding.reading or {}
    lines = []
    if size := (reading.get("size") or {}).get("text"):
        lines.append(f"- {_filled(size, facts)}")
    for item in reading.get("explanations") or []:
        if item.get("statement"):
            lines.append(f"- {item['statement']}")
    if change := (reading.get("would_change") or {}).get("text"):
        lines.append(f"- What would change it: {_filled(change, facts)}")
    return lines


def _decided_words(line: str) -> str:
    """One line of ``decided_by`` in plain words: the finding keeps the kinds as data, the report
    words them."""
    if line.startswith("question kind "):
        kind, _, ground = line.removeprefix("question kind ").partition(": ")
        return f"the question asks for {CLAIM_KIND_WORDS.get(kind, kind)}: {ground}".rstrip(": ")
    if line.startswith("assignment at random: "):
        return f"the exposure was assigned at random: {line.removeprefix('assignment at random: ')}"
    found = _DECIDED_RIVAL.match(line)
    if found is None:
        return line
    state, kind, columns, ground = found.groups()
    words = RIVAL_WORDS.get(kind, kind.replace("_", " "))
    named = f" ({columns})" if columns else ""
    return f"{_DECIDED_STATE[state]}: {words}{named}" + (f": {ground}" if ground else "")


def _section(
    bundle: Mapping[str, Any], records: Sequence[Decision], finding: ResearchFinding
) -> list[str]:
    hid = finding.hypothesis_id
    exposure, outcome = _pair(records, finding)
    verdict = _verdict(bundle, hid)
    answer = next((a for a in finding.answers if a.selected), finding.answers[0])
    margin = in_force(records, MARGIN, hid)
    sesoi = margin.value if margin is not None and isinstance(margin.value, int | float) else None
    lines = [f"## {hid}: {finding.question}", ""]

    # the answer, with its number
    rows = f", from {answer.rows} confirmation rows" if answer.rows else ""
    place = place_words(
        {"value": answer.estimate, "ci_low": answer.ci_low, "ci_high": answer.ci_high}, sesoi
    )
    margin_words = (
        f" The smallest difference that matters is {_n(sesoi)} ({_WHO.get(margin.by, '')})."
        if margin is not None and sesoi is not None
        else ""
    )
    said = _VERDICT.get(answer.verdict) or _CLAIM.get(finding.claim, finding.claim)
    lines += [
        f"**The answer.** {said}. The estimate is "
        f"{_n(answer.estimate)} {answer.unit} (95% interval {_n(answer.ci_low)} to "
        f"{_n(answer.ci_high)}{rows}); {place or 'no interval was computed'}.{margin_words}",
        "",
    ]

    # what it shows and does not show
    association = (finding.claim_kind or verdict.get("claim_ceiling")) in (
        "associates",
        "association",
        "compares",
    )
    named = list(dict.fromkeys(str(c.value) for c in unmeasured_causes(records, exposure, outcome)))
    settled = settled_order(records, exposure, outcome) if exposure and outcome else None
    shown_open = []
    for rival in _open_rivals(verdict):
        if settled is not None and "reverse order" in rival:
            continue
        if "no column of the table measures" in rival and named:
            rival = f"a cause of both that no column measures: {', '.join(named)}"
        shown_open.append(rival.split(": to explain", 1)[0])
    lines.append("**What it shows, and what it does not.**")
    if association and exposure:
        lines.append(
            f"- It shows how {outcome or 'the outcome'} differs with {exposure} in these rows. It "
            f"does not show that {exposure} causes the difference: the design is observational."
        )
    if finding.claim_kind and finding.decided_by:
        lines.append(
            f"- The claim is {CLAIM_KIND_WORDS.get(finding.claim_kind, finding.claim_kind)}. "
            "What decided it: "
            f"{'; '.join(map(_decided_words, finding.decided_by))}."
        )
    for rival in shown_open:
        lines.append(f"- Left open: {rival}.")
    if settled is not None:
        lines.append(
            f"- Not open: the order. {settled.subject} came after {exposure}: "
            f"{ground_words(settled)}."
        )
    if bias := _bias_line(answer):
        lines.append(f"- {bias}")
    for limit in finding.limits:
        if limit.changes_claim:
            continue
        lines.append(f"- Limit of the data: {_limit(limit.text)}.")
    lines.append("")

    # what was assumed and who decided it
    lines.append("**What the answer rests on, and who decided it.**")
    for premise in finding.premises:
        label = _PREMISE.get(premise.kind)
        if label is None:
            label = f"{premise.kind.replace('_', ' ')} of {premise.subject.replace('->', ' to ')}"
        lines.append(f"- {label}: {_value(premise.value)} ({_credit(records, premise)}).")
    lines.append("")

    # what the researcher said before and after
    premortem = [
        p
        for p in (bundle.get("interpretation") or {}).get("premortem") or []
        if hid in " ".join(p.get("refs") or []) or not p.get("refs")
    ]
    taught = [
        c.get("teach_back")
        for c in bundle.get("claim_acceptances") or []
        if c.get("hypothesis_id") == hid and c.get("teach_back")
    ]
    if premortem or taught:
        lines.append("**What you said.**")
        for p in premortem:
            lines.append(
                f'- Before the results, as a reason for a surprise: "{p["text"]}" The result '
                "does not test it."
            )
        for words in taught:
            lines.append(f'- After the results, in your own words: "{words}"')
        lines.append("")

    # what would change the conclusion, and what to do next
    lines.append("**What would change the conclusion, and what to do next.**")
    if finding.settles is not None:
        lines.append(f"- {_coded(finding.settles.why or finding.settles.kind)}")
    if named and exposure:
        lines.append(
            f"- To credit {exposure} itself: record {', '.join(named)} before {exposure} in a "
            f"new sample and adjust for them, or assign {exposure} so that no one chooses it."
        )
    elif shown_open and exposure:
        lines.append(
            f"- To credit {exposure} itself, the open causes above must be measured before "
            f"{exposure}, or {exposure} assigned so that no one chooses it."
        )
    if finding.claim == "unsupported":
        lines.append("- The data do not show the predicted difference; a new test needs new data.")
    if not finding.settles and not shown_open and finding.claim == "supported":
        lines.append("- Replicate the result on new data before you act on it.")
    lines.append("")

    facts = {f["key"]: f["value"] for f in (bundle.get("interpretation") or {}).get("facts") or []}
    if said := _reading(finding, facts):
        lines.append("**How a model reads it.** A reading, not a check: the lines above decide.")
        lines += said
        lines.append("")
    return lines


def finding_markdown(bundle: Mapping[str, Any]) -> str | None:
    """The page of every finding of ``bundle`` (an ``EvidenceBundle`` as JSON); None when the
    bundle holds no finding."""
    findings = [ResearchFinding.model_validate(f) for f in bundle.get("findings") or []]
    if not findings:
        return None
    records = _records(bundle)
    lines = ["# What this study found", ""]
    for finding in findings:
        lines += _section(bundle, records, finding)
    return "\n".join(lines).rstrip() + "\n"
