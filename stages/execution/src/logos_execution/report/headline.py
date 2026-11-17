"""The headline of a claim: the one sentence the researcher reads first. It says what the data show
about the size of the effect against the margin that matters, then the single strongest reason to
distrust that reading. Every other layer (verdict, assessment, grade, certainty cell,
identification, freshness, next step) stays in the bundle for audit; none of them is a second
headline.

The function is pure and reads no model text. Every number it prints is a number of the result,
the decision rule or a layer code computed."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from logos_analysis.registry.core import CI_LEVEL

from logos_execution.report.judge import metric_mismatch
from logos_execution.report.rivals import evalue_words, name_of

#: Below this power at the margin, an unsettled result is said to come from too little data.
ADEQUATE_POWER = 0.8
#: The order in which an open rival is the strongest reason to distrust an association: a measured
#: common cause left out first, then a cause no column measures, then the rest.
_RIVAL_ORDER = ("confounder", "unmeasured", "reverse_order", "selection", "mediator")
#: What the data show about the size, one value per headline.
SIZES = ("above_margin", "not_settled", "below_margin", "opposite", "direction", "no_estimate")


def _num(value: float) -> str:
    return f"{value:.3g}"


def _numbers(estimate: Mapping[str, Any]) -> str:
    return (
        f"estimate {_num(estimate['value'])}, {CI_LEVEL:.0%} interval "
        f"[{_num(estimate['ci_low'])}, {_num(estimate['ci_high'])}]"
    )


def _sign(rule: Mapping[str, Any], estimate: Mapping[str, Any]) -> int:
    direction = str(rule.get("direction") or "").replace(" ", "")
    if direction == "<0":
        return -1
    if direction == ">0":
        return 1
    return 1 if estimate["value"] >= 0 else -1


def size_of(
    word: str, rule: Mapping[str, Any], estimate: Mapping[str, Any] | None
) -> tuple[str, str]:
    """What the data show about the size against the margin: one of ``SIZES`` and its sentence.
    ``word`` is the verdict; ``rule`` the decision rule of the hypothesis."""
    if estimate is None or word == "not_computed":
        return "no_estimate", "No estimate: the program gave no number, so the data say nothing."
    numbers = _numbers(estimate)
    sesoi = rule.get("sesoi")
    if sesoi is not None and metric_mismatch(estimate, rule):
        sesoi = None
    if word == "contradicted":
        return "opposite", f"The effect runs opposite to the prediction ({numbers})."
    if word in ("trivial", "equivalent") and sesoi is not None:
        differs = "It differs from zero, but it" if word == "trivial" else "It"
        return (
            "below_margin",
            f"The effect is smaller than what matters. {differs} lies inside the margin of "
            f"{_num(sesoi)} on either side of zero ({numbers}).",
        )
    if word == "supported" and sesoi is None:
        return (
            "direction",
            f"The data show the direction the hypothesis predicted ({numbers}). The plan set no "
            "margin that matters, so they do not say whether the size matters.",
        )
    if word == "supported":
        sign = _sign(rule, estimate)
        near = estimate["ci_low"] if sign > 0 else -estimate["ci_high"]
        if near > abs(sesoi):
            return (
                "above_margin",
                f"The effect is larger than the margin of {_num(sesoi)} that matters ({numbers}).",
            )
        return (
            "not_settled",
            f"The effect differs from zero in the predicted direction, but the data do not settle "
            f"whether it reaches the margin of {_num(sesoi)} that matters ({numbers}).",
        )
    if sesoi is None:
        return (
            "not_settled",
            f"The data do not show the predicted direction ({numbers}); the plan set no margin "
            "that matters.",
        )
    return (
        "not_settled",
        f"The data do not settle the size against the margin of {_num(sesoi)} that matters "
        f"({numbers}): the interval holds both no effect and effects that matter.",
    )


def _rival_rank(rival: Mapping[str, Any]) -> int:
    kind = str(rival.get("kind") or "")
    key = "unmeasured" if kind == "confounder" and not rival.get("columns") else kind
    return _RIVAL_ORDER.index(key) if key in _RIVAL_ORDER else len(_RIVAL_ORDER)


def _association_limit(
    hypothesis: Mapping[str, Any],
    identification: Mapping[str, Any] | None,
    evalue: Mapping[str, Any] | None,
) -> str:
    """The reason an association is not more than that: the strongest open rival, a hidden cause
    as strong as the strongest adjusted column, or the E-value."""
    open_ = sorted(
        (r for r in hypothesis.get("rivals") or [] if not r.get("handled")), key=_rival_rank
    )
    if open_:
        rival = open_[0]
        said = name_of(rival)
        if rival.get("kind") == "confounder" and not rival.get("columns"):
            said += f": {words}" if (words := evalue_words(evalue)) else ""
        return f"Association only: the design leaves open {said}."
    if identification and identification.get("status") == "fragile":
        return (
            f"Association only: an unmeasured cause as strong as {identification['covariate']} "
            "could explain it away."
        )
    if words := evalue_words(evalue):
        return f"Association only: no column measures every cause; {words}."
    return (
        "Association only: the exposure was not assigned, so this does not show that one column "
        "changes the other."
    )


def strongest_limit(
    verdict: Mapping[str, Any],
    hypothesis: Mapping[str, Any],
    evalue: Mapping[str, Any] | None = None,
) -> tuple[str, str]:
    """The single strongest reason to distrust the headline, as a kind and a sentence. The first
    that holds: the claim is invalid; one computation gave the number, or two disagree; an
    unsettled result had too little power at the margin (the likeliest reason it is unsettled);
    earlier runs already saw the claim on these rows; a deviation names the program; otherwise the
    reason an association stays one."""
    assessment = verdict.get("assessment") or {}
    codes: Sequence[str] = assessment.get("codes") or []
    if assessment.get("value") == "invalid":
        return "invalid", f"Not valid: {assessment.get('reason')}."
    if "not_computed" in codes and verdict.get("verdict") != "not_computed":
        return "second_path", f"Not confirmed: {assessment.get('reason')}."
    power = verdict.get("realised_power") or {}
    if (
        verdict.get("verdict") == "inconclusive"
        and power.get("realised") is not None
        and power["realised"] < ADEQUATE_POWER
    ):
        return (
            "power",
            f"Too little data: with this standard error the test had a {power['realised']:.0%} "
            f"chance to detect an effect the size of the margin {_num(power['sesoi'])}.",
        )
    if (seen := verdict.get("not_fresh") or {}).get("earlier_runs"):
        runs = seen["earlier_runs"]
        return (
            "seen_before",
            f"Seen before: {runs} earlier run{'s' if runs != 1 else ''} on this file already "
            "unsealed this claim, so this is a second look at the same rows, not a new test.",
        )
    if "deviated" in codes:
        status = verdict.get("execution_status") or {}
        return "deviated", f"Not run as locked: {status.get('reason')}."
    if verdict.get("verdict") == "not_computed":
        return "no_estimate", "Nothing was computed, so nothing can be trusted or distrusted."
    if verdict.get("verdict") in ("equivalent", "inconclusive"):
        return (
            "association",
            "Association only: a cause the design leaves open can hide an effect as well as make "
            "one, so a small or unsettled association does not show that the exposure does "
            "nothing.",
        )
    return "association", _association_limit(hypothesis, verdict.get("identification"), evalue)


def headline(
    verdict: Mapping[str, Any],
    hypothesis: Mapping[str, Any],
    result: Mapping[str, Any] | None,
    evalue: Mapping[str, Any] | None = None,
) -> dict[str, str]:
    """The headline of one main verdict that already carries its assessment: ``size`` (one of
    ``SIZES``), ``limit`` (the kind of the strongest reason to distrust it) and ``text`` (the
    two sentences the researcher reads, then whom the result speaks for when the rows the plan
    ran differ from the people the question named, and each concept a column only stands in
    for)."""
    size, said = size_of(
        str(verdict.get("verdict")),
        hypothesis.get("decision_rule") or {},
        (result or {}).get("estimate"),
    )
    limit, why = strongest_limit(verdict, hypothesis, evalue)
    return {"size": size, "limit": limit, "text": f"{said} {why}{scope_words(hypothesis)}"}


def scope_words(hypothesis: Mapping[str, Any]) -> str:
    """The sentences that say whom and what the result speaks for, from the plan's
    ``speaks_for``: the rows when they differ from the people the question named, and each
    concept a column only stands in for or none measures. Empty when there is neither."""
    said = hypothesis.get("speaks_for") or {}
    differs = said.get("differs") or []
    rows = (
        f" It speaks for {said['rows_words']}: " + "; ".join(d["words"] for d in differs) + "."
        if differs
        else ""
    )
    measured = said.get("measures_words") or ""
    return rows + (f" {measured}" if measured else "")
