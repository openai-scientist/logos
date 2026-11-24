"""The headline of a claim: the one sentence the researcher reads first. It says what the data show
about the size of the effect against the margin that matters, then the single strongest reason to
distrust that reading. Every other layer (verdict, assessment, grade, certainty cell,
identification, freshness, next step) stays in the bundle for audit; none of them is a second
headline.

The function is pure and reads no model text. Every number it prints is a number of the result,
the decision rule or a layer code computed."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from logos_analysis.registry.core import CI_LEVEL

from logos_execution.report.claims import EMULATION_NOT_HELD, held_claim
from logos_execution.report.judge import metric_mismatch, scale_disagreement, stated_scale
from logos_execution.report.rivals import evalue_words, name_of

#: Below this power at the margin, an unsettled result is said to come from too little data.
ADEQUATE_POWER = 0.8
#: The order in which an open rival is the strongest reason to distrust an association: a measured
#: common cause left out first, then a cause no column measures, then the rest.
_RIVAL_ORDER = ("confounder", "unmeasured", "reverse_order", "selection", "mediator")
#: What the data show about the size, one value per headline.
SIZES = (
    "above_margin",
    "not_settled",
    "below_margin",
    "ruled_out",
    "opposite",
    "direction",
    "no_estimate",
)


def _num(value: float) -> str:
    return f"{value:.3g}"


def _changed(program: Mapping[str, Any], name: str) -> str | None:
    """The kind of the last transform of the program that touches ``name``, or None."""
    kinds = [
        t.get("kind")
        for t in program.get("transforms") or []
        if name in (t.get("variables") or []) or t.get("into") == name
    ]
    return kinds[-1] if kinds else None


def _kept_levels(program: Mapping[str, Any], exposure: str) -> list[str]:
    """The levels of the exposure that the program's population filters keep, or none."""
    for condition in program.get("population") or []:
        if condition.get("variable") == exposure and condition.get("levels"):
            return [str(level) for level in condition["levels"]]
    return []


def column_meanings(dictionary: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """For each column of the snapshot's dictionary, its meaning ``text`` and its ``state``:
    ``confirmed`` when the researcher confirmed it (``source_marks.meaning`` is ``researcher``),
    ``suggested`` when a model proposed it, ``none`` when the dictionary gives no meaning."""
    found: dict[str, dict[str, Any]] = {}
    for row in dictionary:
        if not row.get("column"):
            continue
        text = str(row.get("meaning") or "").strip().rstrip(".")
        if not text:
            state = "none"
        elif (row.get("source_marks") or {}).get("meaning") == "researcher":
            state = "confirmed"
        else:
            state = "suggested"
        found[str(row["column"])] = {"text": text, "state": state}
    return found


def _plain(column: str, meanings: Mapping[str, Mapping[str, Any]]) -> str:
    """A column with its dictionary meaning, built from its state: a confirmed one plainly, a
    suggested one marked as the model's suggestion, never as fact. The column's name stays so a
    reader can find it."""
    entry = meanings.get(column) or {}
    text, state = str(entry.get("text") or ""), entry.get("state")
    if state not in ("confirmed", "suggested") or not text:
        return f"{column} (the dictionary gives no meaning)"
    if text[1:2].islower():
        text = text[0].lower() + text[1:]
    if state == "confirmed":
        return f"{column} ({text})"
    return f"{column} (suggested, not confirmed: {text})"


def _name(
    column: str, program: Mapping[str, Any], meanings: Mapping[str, Mapping[str, Any]] | None
) -> str:
    """The column as a gate names it. Without a dictionary the column's name stands; a column the
    plan made from others (a recoded outcome) is named with the columns it is made from."""
    if meanings is None:
        return column
    if column not in meanings:
        made = [t for t in program.get("transforms") or [] if t.get("into") == column]
        sources = [v for v in (made[-1].get("variables") or []) if v != column] if made else []
        if sources:
            return f"{column} (made from {', '.join(_plain(v, meanings) for v in sources)})"
    return _plain(column, meanings)


def _per(
    program: Mapping[str, Any],
    exposure: str,
    meanings: Mapping[str, Mapping[str, Any]] | None = None,
) -> str:
    """What one step of the exposure is, as the registry contrasts it: one unit of a number (in
    the scale a transform gave it), or the other level against the reference level, named when
    the program keeps two levels. With ``meanings`` the exposure is named by its dictionary
    meaning at its first mention."""
    said = _name(exposure, program, meanings)
    if reference := program.get("reference_level"):
        others = [x for x in _kept_levels(program, exposure) if x != str(reference)]
        if len(others) == 1:
            return f"for rows with {said} {others[0]} against rows with {exposure} {reference}"
        return f"for rows with {said} other than {reference} against rows with {reference}"
    if _changed(program, exposure) == "scale_mean":
        return f"per one step of {said}, over every level"
    return {
        "zscore": f"per one standard deviation of {said}",
        "log": f"per one unit of the logarithm of {said}",
        None: f"per one unit of {said}",
    }.get(_changed(program, exposure), f"per one unit of {said} as the plan recoded it")


def reading(
    estimate: Mapping[str, Any],
    program: Mapping[str, Any],
    meanings: Mapping[str, Mapping[str, Any]] | None = None,
) -> str:
    """The estimate in words a researcher reads without the metric's name, from the program:
    a log odds ratio as an odds ratio of the outcome event, a linear coefficient in the units of
    the outcome, each per step of the exposure. Every number is the estimate or its interval,
    turned by arithmetic; empty for another metric or a program that does not name its columns."""
    exposure, outcome = (program.get("exposure") or [""])[0], (program.get("outcome") or [""])[0]
    if not exposure or not outcome:
        return ""
    per = _per(program, exposure, meanings)
    low, value, high = estimate["ci_low"], estimate["value"], estimate["ci_high"]
    if estimate.get("metric") == "log_odds_ratio":
        event = program.get("event_level")
        said = _name(outcome, program, meanings)
        odds = f"the odds of {said} {event}" if event else f"the odds of the event of {said}"
        return (
            f"{odds} are {_num(math.exp(value))} times as high {per} ({CI_LEVEL:.0%} interval "
            f"[{_num(math.exp(low))}, {_num(math.exp(high))}])"
        )
    if estimate.get("metric") == "linear_coefficient":
        found = reading_fields(estimate, program, meanings)
        return (
            f"{found['size']} {found['unit']} {found['direction']} {per} "
            f"({CI_LEVEL:.0%} interval: {found['interval']})"
        )
    return ""


def _source(program: Mapping[str, Any], name: str) -> str:
    """The table column behind ``name``: a one-column scale mean is the column itself."""
    for t in program.get("transforms") or []:
        if t.get("into") == name and t.get("kind") == "scale_mean" and len(t["variables"]) == 1:
            return str(t["variables"][0])
    return name


def reading_fields(
    estimate: Mapping[str, Any],
    program: Mapping[str, Any],
    meanings: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, str]:
    """The reading of a linear coefficient as fields: ``direction`` (``higher`` or ``lower``) in
    words, ``size`` the absolute value, ``unit`` with the source column's name (and, given
    ``meanings``, its dictionary meaning), and ``interval`` with each end as a size and a
    direction, so no signed number is left to be re-worded."""
    outcome = (program.get("outcome") or [""])[0]
    source = _source(program, outcome)
    said = _name(outcome, program, meanings)
    unit = {
        "zscore": f"standard deviations of {said}",
        "log": f"units of the logarithm of {said}",
        None: f"units of {said}",
    }.get(
        _changed(program, outcome) if source == outcome else None,
        f"units of {said} as the plan recoded it",
    )
    if source != outcome:
        unit = f"units of {_name(source, program, meanings)}"

    def way(x: float) -> str:
        return "lower" if x < 0 else "higher"

    low, value, high = estimate["ci_low"], estimate["value"], estimate["ci_high"]
    if (low < 0) == (high < 0):
        near, far = sorted((abs(low), abs(high)))
        interval = f"{_num(near)} to {_num(far)} {way(low)}"
    else:
        interval = f"from {_num(abs(low))} {way(low)} to {_num(abs(high))} {way(high)}"
    return {"direction": way(value), "size": _num(abs(value)), "unit": unit, "interval": interval}


def _numbers(
    estimate: Mapping[str, Any],
    program: Mapping[str, Any],
    stated: Mapping[str, Any] | None = None,
    meanings: Mapping[str, Mapping[str, Any]] | None = None,
) -> str:
    said = (
        f"estimate {_num(estimate['value'])}, {CI_LEVEL:.0%} interval "
        f"[{_num(estimate['ci_low'])}, {_num(estimate['ci_high'])}]"
    )
    plain = reading(estimate, program, meanings)
    said = f"{said}; read as {plain}" if plain else said
    if stated:
        said += (
            f"; on the scale of the margin ({stated['said']}), the average marginal effect is "
            f"{_num(stated['value'])} points, {CI_LEVEL:.0%} interval "
            f"[{_num(stated['ci_low'])}, {_num(stated['ci_high'])}] (computed once)"
        )
    return said


def _margin(sesoi: float, estimate: Mapping[str, Any]) -> str:
    """The margin, with its odds ratio for a log odds ratio."""
    if estimate.get("metric") == "log_odds_ratio":
        return f"{_num(sesoi)} (an odds ratio of {_num(math.exp(abs(sesoi)))})"
    return _num(sesoi)


def thing_of(verdict: Mapping[str, Any], hypothesis: Mapping[str, Any]) -> str:
    """``effect`` only for a causal claim that the locked plan lets stand as one and whose target
    trial emulation holds; ``association`` for any other claim, whose headline would otherwise
    read as a cause."""
    held = held_claim(hypothesis.get("claim_type") or "association", verdict.get("claim_ceiling"))
    limits = (hypothesis.get("dag") or {}).get("limitations") or []
    emulated = not any(limit.get("kind") == EMULATION_NOT_HELD for limit in limits)
    return "effect" if held == "causal" and emulated else "association"


def _sign(rule: Mapping[str, Any], estimate: Mapping[str, Any]) -> int:
    direction = str(rule.get("direction") or "").replace(" ", "")
    if direction == "<0":
        return -1
    if direction == ">0":
        return 1
    return 1 if estimate["value"] >= 0 else -1


def size_of(
    word: str,
    rule: Mapping[str, Any],
    estimate: Mapping[str, Any] | None,
    program: Mapping[str, Any] | None = None,
    thing: str = "effect",
    result: Mapping[str, Any] | None = None,
    meanings: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[str, str]:
    """What the data show about the size against the margin: one of ``SIZES`` and its sentence.
    ``meanings`` (``column_meanings``) names the columns by their dictionary meaning.
    ``word`` is the verdict; ``rule`` the decision rule of the hypothesis; ``program`` its main
    program, which gives the plain reading of the estimate; ``thing`` the word for what was
    estimated (``thing_of``); ``result`` the main result, whose estimate on the scale the
    researcher stated the margin in (``stated_scale``) is shown too. When the two scales place the
    effect differently against the margin (``scale_disagreement``), the size is not settled and
    the sentence says both places."""
    if estimate is None or word == "not_computed":
        return "no_estimate", "No estimate: the program gave no number, so the data say nothing."
    the = f"The {thing}"
    if word != "contradicted" and (note := scale_disagreement(rule, result)):
        return "not_settled", f"The data do not settle the size of the {thing}. {note}"
    numbers = _numbers(estimate, program or {}, stated_scale(rule, result), meanings)
    sesoi = rule.get("sesoi")
    if sesoi is not None and metric_mismatch(estimate, rule):
        sesoi = None
    if word == "contradicted":
        return "opposite", f"{the} runs opposite to the prediction ({numbers})."
    if word == "size_ruled_out" and sesoi is not None:
        return (
            "ruled_out",
            f"The data rule out the predicted size of the {thing}: an {thing} of the margin "
            f"{_margin(sesoi, estimate)} or more on the predicted side does not fit them "
            f"({numbers}). A smaller {thing}, or one in the other direction, is not ruled out.",
        )
    if word in ("trivial", "equivalent") and sesoi is not None:
        differs = "It differs from zero, but it" if word == "trivial" else "It"
        return (
            "below_margin",
            f"{the} is smaller than what matters. {differs} lies inside the margin of "
            f"{_margin(sesoi, estimate)} on either side of zero ({numbers}).",
        )
    if word == "supported" and sesoi is None:
        return (
            "direction",
            f"The data show the direction the hypothesis predicted ({numbers}). The plan set no "
            "margin that matters, so they do not say whether the size matters.",
        )
    if word == "supported" and rule.get("direction") == "≈ 0":
        # the hypothesis predicted no effect that matters, and the margin test showed it
        return (
            "below_margin",
            f"As the hypothesis predicted, {the.lower()} is smaller than what matters: it lies "
            f"inside the margin of {_margin(sesoi, estimate)} on either side of zero ({numbers}).",
        )
    if word == "supported":
        sign = _sign(rule, estimate)
        near = estimate["ci_low"] if sign > 0 else -estimate["ci_high"]
        if near > abs(sesoi):
            return (
                "above_margin",
                f"{the} is larger than the margin of {_margin(sesoi, estimate)} that matters: "
                f"the whole interval lies beyond it ({numbers}).",
            )
        return (
            "not_settled",
            f"{the} differs from zero in the predicted direction, but the data do not settle "
            f"whether it reaches the margin of {_margin(sesoi, estimate)} that matters "
            f"({numbers}).",
        )
    if sesoi is None:
        return (
            "not_settled",
            f"The data do not show the predicted direction ({numbers}); the plan set no margin "
            "that matters.",
        )
    return (
        "not_settled",
        f"The data do not settle the size against the margin of {_margin(sesoi, estimate)} "
        f"that matters ({numbers}): the interval holds both no {thing} and sizes that matter.",
    )


def forks_words(rule: Mapping[str, Any], forks: Sequence[Mapping[str, Any] | None] | None) -> str:
    """The sentence that says what the sensitivity runs (forks) show together against the margin:
    how many have their whole interval beyond it on the predicted side. Counted from the forks'
    own intervals and the margin; it never says a fork is confirmed. Empty when the rule has no
    margin or direction to reach, or no fork has an interval on the margin's scale."""
    sesoi = rule.get("sesoi")
    if sesoi is None or str(rule.get("direction") or "").replace(" ", "") == "≈0":
        return ""
    found = [
        e
        for e in forks or []
        if e is not None
        and e.get("ci_low") is not None
        and e.get("ci_high") is not None
        and not metric_mismatch(e, rule)
    ]
    if not found:
        return ""
    reaching = sum(
        1
        for e in found
        if (e["ci_low"] if _sign(rule, e) > 0 else -e["ci_high"]) > abs(sesoi)
    )
    count = f"{len(found)} sensitivity run{'s' if len(found) != 1 else ''}"
    if reaching == 0:
        reach = "none has"
    elif reaching == len(found):
        reach = "all have" if reaching > 1 else "it has"
    else:
        reach = f"{reaching} have" if reaching > 1 else "1 has"
    return (
        f" Of {count}, {reach} the whole interval beyond the margin of {_margin(sesoi, found[0])} "
        "on the predicted side."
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


def _margin_moves(verdict: Mapping[str, Any]) -> str:
    """The verdicts at half and at double the margin that differ from the verdict, in words, from
    the sensitivity code computed (``sesoi_sensitivity``); empty when the word holds at both."""
    found = verdict.get("sesoi_sensitivity") or {}
    if found.get("stable") is not False:
        return ""
    word = verdict.get("verdict")
    moved = [
        f"at {name} the margin ({_num(found[f'{key}_sesoi'])}) it would be {found[key]}"
        for key, name in (("half", "half"), ("double", "double"))
        if found.get(key) not in (None, word) and found.get(f"{key}_sesoi") is not None
    ]
    return " and ".join(moved)


def strongest_limit(
    verdict: Mapping[str, Any],
    hypothesis: Mapping[str, Any],
    evalue: Mapping[str, Any] | None = None,
) -> tuple[str, str]:
    """The single strongest reason to distrust the headline, as a kind and a sentence. The first
    that holds: the claim is invalid; it is conditional on a premise nobody gave a reason for;
    the verdict word changes at half or at double the margin
    (the word then rests on where the margin was put); one computation gave the number, or two
    disagree; an unsettled result had too little power at the margin (the likeliest reason it is
    unsettled); earlier runs already saw the claim on these rows; a deviation names the program;
    otherwise the reason an association stays one."""
    assessment = verdict.get("assessment") or {}
    codes: Sequence[str] = assessment.get("codes") or []
    if assessment.get("value") == "invalid":
        return "invalid", f"Not valid: {assessment.get('reason')}."
    if assessment.get("value") == "conditional":
        return "conditional", f"The answer is conditional: {assessment.get('reason')}."
    if assessment.get("value") == "exploratory":
        return "exploratory", f"Exploratory, not confirmed: {assessment.get('reason')}."
    if assessment.get("value") == "unsupported" and (
        held := [c for c in codes if c in ("exploratory_all", "weak_confirmation", "no_margin")]
    ):
        return (
            "exploratory",
            f"Exploratory, not a confirmed refutation ({', '.join(held)}): "
            f"{assessment.get('reason')}.",
        )
    if moved := _margin_moves(verdict):
        return (
            "margin_sensitive",
            f"Sensitivity analysis of the margin: the verdict rests on the margin, {moved}, so "
            "where the margin was put decides the word.",
        )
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
    if (seen := verdict.get("not_fresh") or {}).get("earlier_runs") or seen.get("seen_runs"):
        runs = seen.get("earlier_runs") or seen["seen_runs"]
        asked = "this claim" if seen.get("earlier_runs") else "another question on these rows"
        return (
            "seen_before",
            f"Seen before: {runs} earlier run{'s' if runs != 1 else ''} on this file already "
            f"unsealed {asked}, so this is a second look at the same rows, not a new test.",
        )
    if "deviated" in codes:
        status = verdict.get("execution_status") or {}
        return "deviated", f"Not run as locked: {status.get('reason')}."
    if verdict.get("verdict") == "not_computed":
        return "no_estimate", "Nothing was computed, so nothing can be trusted or distrusted."
    if verdict.get("verdict") in ("equivalent", "inconclusive", "size_ruled_out"):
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
    agent_order: Mapping[str, str] | None = None,
    steps: Sequence[Mapping[str, Any]] | None = None,
    meanings: Mapping[str, Mapping[str, Any]] | None = None,
    forks: Sequence[Mapping[str, Any] | None] | None = None,
) -> dict[str, str]:
    """The headline of one main verdict that already carries its assessment: ``size`` (one of
    ``SIZES``), ``limit`` (the kind of the strongest reason to distrust it) and ``text`` (the
    two sentences the researcher reads, with the levels a contrast of levels compared and the
    rows it left out, read from ``steps``, the row counts of the main program's dry run; then
    whom the result speaks for when the rows the plan ran differ from the people the question
    named, and each concept a column only stands in for)."""
    size, said = size_of(
        str(verdict.get("verdict")),
        hypothesis.get("decision_rule") or {},
        (result or {}).get("estimate"),
        hypothesis.get("program") or {},
        thing_of(verdict, hypothesis),
        result,
        meanings,
    )
    limit, why = strongest_limit(verdict, hypothesis, evalue)
    compared = level_rows_words(hypothesis.get("program") or {}, steps, meanings)
    robust = forks_words(hypothesis.get("decision_rule") or {}, forks)
    text = (
        f"{said}{compared}{robust} {why}{adjustment_words(result)}{order_words(agent_order)}"
        f"{scope_words(hypothesis)}"
    )
    if limit == "conditional":
        # the condition leads: the planned answer is one of the answers it selects between
        text = (
            f"{why} As planned: {said}{compared}{robust}{adjustment_words(result)}"
            f"{order_words(agent_order)}{scope_words(hypothesis)}"
        )
    return {"size": size, "limit": limit, "text": text}


def level_rows_words(
    program: Mapping[str, Any],
    steps: Sequence[Mapping[str, Any]] | None,
    meanings: Mapping[str, Mapping[str, Any]] | None = None,
) -> str:
    """The sentence that says a contrast of levels read only some rows: the levels of the
    exposure the program keeps, the rows the test read, and the rows of its part that the filter
    on the exposure left out. The counts are the dry run's; a count shown only as a bound is not
    printed. Empty when the program keeps every level of its exposure. With ``meanings`` the
    exposure is named by its dictionary meaning."""
    exposure = (program.get("exposure") or [""])[0]
    kept = _kept_levels(program, exposure)
    if not kept:
        return ""
    said = (
        f" The test compared only the rows with {_name(exposure, program, meanings)} "
        f"{' or '.join(kept)}"
    )
    rows = [s.get("rows") for s in steps or []]
    names = [s.get("step") for s in steps or []]
    at = names.index(f"filter {exposure}") if f"filter {exposure}" in names else None
    if at is None or at == 0 or not all(isinstance(rows[i], int) for i in (0, at - 1, at)):
        return f"{said}."
    left = rows[at - 1] - rows[at]
    if left <= 0:
        return f"{said}: {rows[at]} of the {rows[0]} rows of its part."
    return (
        f"{said}: {rows[at]} of the {rows[0]} rows of its part. The other {left} rows, with "
        f"another level of {exposure}, were not part of the test."
    )


def order_words(agent_order: Mapping[str, str] | None) -> str:
    """The sentence that says the plan adjusts for columns on the agent's own reason for their
    order with the exposure (``timing_agent_order`` of the plan): nobody confirmed that order, so
    a reader must not take it for the researcher's knowledge. Empty when there is none."""
    if not agent_order:
        return ""
    return (
        f" Nobody confirmed that {', '.join(sorted(agent_order))} came before the exposure: the "
        "plan adjusts for it on the agent's reason for the order."
    )


def adjustment_words(result: Mapping[str, Any] | None) -> str:
    """The sentence that says the estimate rests on one adjustment column: the column whose
    removal alone moves the estimate most, when the interval without it lies wholly outside the
    interval of the result. From the fits code already computed without each column; empty when
    there is none or no removal moves the estimate out of its interval."""
    estimate = (result or {}).get("estimate") or {}
    fits = (((result or {}).get("unmeasured_confounding") or {}).get("without") or {}).get("fits")
    # a reduced model that does not fit leaves a gap and no value
    fits = [fit for fit in fits or [] if fit.get("value") is not None]
    if not fits or estimate.get("value") is None or estimate.get("ci_low") is None:
        return ""
    most = max(fits, key=lambda fit: abs(fit["value"] - estimate["value"]))
    if most["ci_low"] <= estimate["ci_high"] and most["ci_high"] >= estimate["ci_low"]:
        return ""
    return (
        f" The adjustment decides this: without {most['covariate']} alone the estimate is "
        f"{_num(most['value'])} ({CI_LEVEL:.0%} interval [{_num(most['ci_low'])}, "
        f"{_num(most['ci_high'])}]), so the result holds only as far as {most['covariate']} "
        "belongs in the adjustment."
    )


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
