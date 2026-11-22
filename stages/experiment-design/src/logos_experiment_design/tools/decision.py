"""The smallest effect of interest of a hypothesis: the convention and literature values code
offers, the label it allows, and the question that asks the researcher."""

from __future__ import annotations

import math
import re
from dataclasses import replace
from typing import Any

from logos_contract.artifacts.dataset import NUMERIC_MEASURES
from logos_contract.handoff_decisions import MARGIN
from logos_engine import Answer, statements
from logos_engine.context import OTHER_OPTION, RunContext
from logos_engine.decisions import of_workspace
from logos_engine.harness import (
    Actor,
    Workspace,
)

from logos_experiment_design import answer_findings, ledger, releases
from logos_experiment_design.families import measure_words, metric_of
from logos_experiment_design.workspace import (
    hypothesis_of,
    label_limits_of,
    limits_of,
    mapping,
    put,
    variables_of,
)

#: The metrics in the units of the outcome: an instrument scale gives them a meaning, and a
#: convention scales them by the spread of the outcome.
OUTCOME_UNITS = ("mean_difference", "linear_coefficient")
#: The standardized small effect times the spread of the outcome, for a difference between two
#: groups (Cohen's small d).
SMALL_STANDARDIZED = 0.2
#: Cohen's small r. A slope of a numeric exposure is a relation per spread of the exposure, which
#: is the scale of r, not of d (a binary exposure at d = 0.2 is about r = 0.1): its margin is r
#: times the spread of the outcome divided by the spread of the exposure, so that it does not
#: depend on the unit the exposure is recorded in and equals the margin of the same relation read
#: as a correlation.
SMALL_R = 0.1
#: The metric of logistic and ordinal regression: with a numeric exposure it is per unit of it.
LOG_ODDS = "log_odds_ratio"
#: The conventional small effect of the metrics that carry no units: Cohen's small r, V and
#: eta-squared, the small A of Vargha and Delaney (0.56) minus one half, and Cohen's small d turned
#: into a log odds ratio (d times pi over the square root of three). The log odds ratio is that
#: value for a contrast of two groups or for one standard deviation of a numeric exposure.
SMALL_BY_METRIC: dict[str, float] = {
    "pearson_r": SMALL_R,
    "spearman_rho": SMALL_R,
    "cramers_v": 0.1,
    "a12_minus_half": 0.06,
    "eta_squared": 0.01,
    "epsilon_squared": 0.01,
    LOG_ODDS: round(SMALL_STANDARDIZED * math.pi / math.sqrt(3), 3),
}
#: The option ids of the question to the researcher; they are the ids every approval gate uses.
ACCEPT, DECLINE = "approve", "reject"
#: A typed answer counts as a number only when it is exactly one.
NUMBER = re.compile(r"[+-]?(\d+(\.\d*)?|\.\d+)")


def label_for(ws: Workspace, hid: str, entry: dict[str, Any]) -> str:
    """The label a diagnosis allows: exploratory when its power is below min_power, or when a limit
    of the diagnosis applies, or when the result may be seen (the researcher looked at the data, or
    the claim is not fresh)."""
    below = entry["power"]["value"] < limits_of(ws).min_power
    return "exploratory" if below or label_limits_of(ws, hid, entry) else "confirmatory"


def _metric(ws: Workspace, hid: str) -> str | None:
    """The metric the SESOI of ``hid`` is read on: the estimand's effect measure, else the metric
    of the program's family."""
    estimand = mapping(ws, "estimands").get(hid)
    if estimand and estimand.get("effect_measure"):
        return str(estimand["effect_measure"])
    program = mapping(ws, "programs").get(hid)
    return metric_of(program["family"]) if program else None


def _outcome_changed(ws: Workspace, hid: str) -> bool:
    """Whether the estimand or the program rewrites the outcome, so its units are not the
    dictionary's."""
    outcome = (hypothesis_of(ws, hid) or {}).get("outcome") or []
    estimand = mapping(ws, "estimands").get(hid) or {}
    if (estimand.get("outcome") or {}).get("transform"):
        return True
    program = mapping(ws, "programs").get(hid) or {}
    if program and list(program.get("outcome") or []) != list(outcome):
        return True
    return any(set(outcome) & set(t["variables"]) for t in (program.get("transforms") or []))


def _numeric_exposure(ws: Workspace, hid: str) -> str | None:
    """The exposure of ``hid`` when the model enters it as a number: a slope is per unit of it."""
    exposure = (hypothesis_of(ws, hid) or {}).get("exposure") or []
    if len(exposure) != 1:
        return None
    row = variables_of(ws).get(exposure[0]) or {}
    numeric = row.get("type") == "numeric" and row.get("measure") in NUMERIC_MEASURES
    return exposure[0] if numeric else None


def _exposure_changed(ws: Workspace, hid: str, exposure: str) -> bool:
    program = mapping(ws, "programs").get(hid) or {}
    if program and list(program.get("exposure") or []) != [exposure]:
        return True
    return any(exposure in t["variables"] for t in (program.get("transforms") or []))


def convention_value(ws: Workspace, hid: str, small_r: float = SMALL_R) -> tuple[float | None, str]:
    """The SESOI of the kind convention, computed from the metric and, in outcome units, from the
    released spread of the outcome and, for a slope, of the exposure; else None with the reason
    it cannot be computed. ``small_r`` replaces the conventional small r where the metric is a
    correlation or a slope (``literature_value`` passes a published one)."""
    metric = _metric(ws, hid)
    others = "literature, instrument or researcher"
    if metric in ("pearson_r", "spearman_rho"):
        return small_r, ""
    if metric == LOG_ODDS:
        return _log_odds_convention(ws, hid)
    if metric in SMALL_BY_METRIC:
        return SMALL_BY_METRIC[metric], ""
    if metric not in OUTCOME_UNITS:
        return None, (f"{hid}: no generic convention fits {metric}; use the kind {others} instead")
    outcome = ((hypothesis_of(ws, hid) or {}).get("outcome") or [None])[0]
    if variables_of(ws).get(outcome, {}).get("type") != "numeric" or _outcome_changed(ws, hid):
        return None, (
            f"{hid}: the convention scales a numeric outcome as the dictionary lists it, and "
            f"{outcome} is transformed or not numeric; use the kind {others} instead"
        )
    spread = releases.released_sd(ws, outcome)
    if spread is None:
        return None, f"{hid}: the data host has released no spread of {outcome} yet"
    exposure = _numeric_exposure(ws, hid) if metric == "linear_coefficient" else None
    if heavy := _tail_reason(ws, hid, [outcome] + ([exposure] if exposure else [])):
        return None, heavy
    if exposure is None:
        return float(f"{SMALL_STANDARDIZED * spread:.4g}"), ""
    if _exposure_changed(ws, hid, exposure):
        return None, (
            f"{hid}: the convention divides by the spread of the exposure as the dictionary lists "
            f"it, and {exposure} is transformed; use the kind {others} instead"
        )
    per = releases.released_sd(ws, exposure)
    if not per:
        return None, f"{hid}: the data host has released no spread of {exposure} yet"
    return float(f"{small_r * spread / per:.4g}"), ""


def _tail_reason(ws: Workspace, hid: str, columns: list[str]) -> str | None:
    """Why the convention cannot scale by the spread of a column in ``columns``: its tails are
    heavy, so its standard deviation grows with the tail and not with the bulk of the rows, and a
    margin built on it would call a large difference small. None when no column is heavy-tailed or
    the release holds no quantiles to tell."""
    limit = limits_of(ws).tail_ratio_limit
    for name in columns:
        ratio = releases.released_tail_ratio(ws, name)
        if ratio is not None and ratio > limit:
            return (
                f"{hid}: {name} has heavy tails (its 1st-to-99th percentile range is {ratio:.1f} "
                f"interquartile ranges, above {limit:g}), so a margin that is a share of its "
                "standard deviation would grow with the tail; no generic convention fits it. Use "
                "the kind literature, instrument or researcher instead"
            )
    return None


def _log_odds_convention(ws: Workspace, hid: str) -> tuple[float | None, str]:
    """The convention on a log odds ratio. A binary exposure is a contrast, so the small effect is
    the metric's own value. A numeric exposure enters per unit, so the value is per released
    standard deviation of the exposure and is divided by that spread: the margin does not depend
    on the unit the exposure is recorded in."""
    small = SMALL_BY_METRIC[LOG_ODDS]
    exposure = _numeric_exposure(ws, hid)
    if exposure is None:
        return small, ""
    others = "literature, instrument or researcher"
    if _exposure_changed(ws, hid, exposure):
        return None, (
            f"{hid}: the convention divides by the spread of the exposure as the dictionary lists "
            f"it, and {exposure} is transformed; use the kind {others} instead"
        )
    per = releases.released_sd(ws, exposure)
    if not per:
        return None, f"{hid}: the data host has released no spread of {exposure} yet"
    if heavy := _tail_reason(ws, hid, [exposure]):
        return None, heavy
    return float(f"{small / per:.4g}"), ""


def _published(ws: Workspace, hid: str) -> tuple[float, str] | None:
    """The smallest published |r| of the cited cards for the pair and the card that reports it, or
    None when the cards report none on a scale the metric reads."""
    found = (hypothesis_of(ws, hid) or {}).get("prior_effect_range") or {}
    if "correlation" not in str(found.get("measure") or "") or not found.get("card_ids"):
        return None
    metric = _metric(ws, hid)
    if metric not in ("pearson_r", "spearman_rho", "linear_coefficient"):
        return None
    if metric == "linear_coefficient" and _numeric_exposure(ws, hid) is None:
        return None
    r = min(abs(found["low"]), abs(found["high"]))
    return (r, str(found["card_ids"][0])) if 0 < r < 1 else None


def literature_value(ws: Workspace, hid: str) -> tuple[float | None, str | None]:
    """The SESOI that a published correlation for the pair gives, and the card that reports it; or
    (None, None) when the cited cards report none on a scale the metric reads. The margin is the
    smallest published |r|, at most the conventional small r, put on the scale of the metric as the
    convention puts the small r."""
    published = _published(ws, hid)
    if published is None:
        return None, None
    # a published effect is what others found, not the least that matters: it may only tighten the
    # conventional margin, or a large published r would call a real smaller effect negligible
    r = min(published[0], SMALL_R)
    value, _ = convention_value(ws, hid, float(f"{r:.4g}"))
    return value, published[1]


def capped_correlation(ws: Workspace, hid: str) -> float | None:
    """The published |r| when it is above the conventional small r, so that the margin of the
    cards is the convention itself and not a number the literature gave; else None."""
    published = _published(ws, hid)
    return published[0] if published and published[0] > SMALL_R else None


def margin_source_words(ws: Workspace, hid: str, rule: dict[str, Any]) -> str:
    """Where the margin of ``rule`` comes from, in words that code writes from the kind and not
    from the model's wording, so that no sentence of a model is cut short."""
    kind = rule.get("sesoi_source_kind")
    card = rule.get("sesoi_card_id")
    if kind == "convention":
        capped = capped_correlation(ws, hid)
        if capped is not None and card:
            return (
                f"convention: the card reports a correlation of size {capped:.2g}, more than a "
                "small effect, so a generic small effect is used"
            )
        return "convention: a generic small effect computed by code"
    if kind == "literature":
        published = _published(ws, hid)
        if published is not None and card == published[1]:
            return (
                "literature: the smallest correlation the card reports has size "
                f"{published[0]:.2g}; check that it measures this pair"
            )
        return "literature: a value the assistant took from the card; code did not compute it"
    if kind == "instrument":
        return "instrument: the scale of the outcome gives it its meaning"
    if kind == "not_stated" or rule.get("sesoi") is None:
        return "nobody stated one, so the result says a direction only"
    if carried := (mapping(ws, "sesoi_statements").get(hid) or {}).get("carried"):
        return f"researcher: your answer {carried}, used again without asking"
    return "researcher: the value you stated"


def _spread_columns(ws: Workspace, hid: str) -> list[str]:
    """The columns whose spread gives the margin of ``hid`` its scale: the outcome, and for a slope
    the numeric exposure the model enters untransformed; for a log odds ratio, the numeric exposure
    alone. Empty when the outcome is not in the units of the dictionary."""
    metric = _metric(ws, hid)
    if metric == LOG_ODDS:
        exposure = _numeric_exposure(ws, hid)
        return [exposure] if exposure and not _exposure_changed(ws, hid, exposure) else []
    outcome = ((hypothesis_of(ws, hid) or {}).get("outcome") or [None])[0]
    if (
        metric not in OUTCOME_UNITS
        or variables_of(ws).get(outcome, {}).get("type") != "numeric"
        or _outcome_changed(ws, hid)
    ):
        return []
    exposure = _numeric_exposure(ws, hid) if metric == "linear_coefficient" else None
    if exposure is not None and _exposure_changed(ws, hid, exposure):
        exposure = None
    return [outcome] + ([exposure] if exposure else [])


def _release_spread(ctx: RunContext, ws: Workspace, hid: str) -> str | None:
    """Release the spread of the outcome, and of the exposure of a slope, when the convention of
    ``hid`` needs them; the reason it failed, or None. It releases no relation with an outcome."""
    columns = _spread_columns(ws, hid)
    if not columns:
        return None
    return releases.release_missing(ctx, ws, [releases.spread_args(ws, name) for name in columns])


def _share(value: float) -> str:
    """A share of a standard deviation as the question prints it: two decimals, or two significant
    digits below 0.01."""
    return f"{round(value, 2) if value >= 0.01 else float(f'{value:.2g}'):g}"


MARGIN_MATTERS = (
    "The smallest effect of interest decides every verdict of this hypothesis, and only you can "
    "judge it (Lakens, 2017)."
)


def _per_unit(ws: Workspace, column: str) -> str:
    """'each extra unit of <column>' with the unit the dictionary states, or the plain note that
    it states none, so a margin per unit is not read in a unit the student assumed."""
    unit = str(variables_of(ws).get(column, {}).get("unit") or "").strip()
    stated = unit or "not stated in the dictionary, so check how the column is recorded"
    return f"each extra unit of {column} (one unit is {stated})"


def _sealed_margin_lines(ctx: RunContext, ws: Workspace, hid: str) -> list[str]:
    """The question about the margin without a value: the quantity in plain words and the spread
    of the outcome (and the exposure of a slope) as its scale. It names neither the proposal nor
    the generic small effect."""
    metric = _metric(ws, hid) or "the metric of the program"
    estimand = mapping(ws, "estimands").get(hid) or {}
    exposure = estimand.get("exposure") or {}
    outcome = (estimand.get("outcome") or {}).get("variable")
    contrast = exposure.get("contrast")
    if metric in OUTCOME_UNITS and outcome and exposure.get("variable"):
        if isinstance(contrast, list) and len(contrast) == 2:
            change = (
                f"difference in {outcome} between {contrast[1]} and {contrast[0]} "
                f"on {exposure['variable']}"
            )
        else:
            change = f"change in {outcome} for {_per_unit(ws, exposure['variable'])}"
        lines = [f"For {hid}: what is the smallest {change} worth acting on?"]
    else:
        each = (
            f", for {_per_unit(ws, exposure['variable'])}"
            if metric == LOG_ODDS and exposure.get("variable")
            else ""
        )
        lines = [
            f"For {hid}: what is the smallest effect worth acting on, as a value of {metric} "
            f"({measure_words(metric)}){each}?"
        ]
    columns = _spread_columns(ws, hid)
    if columns:
        _release_spread(ctx, ws, hid)
        for name in columns:
            spread = releases.released_sd(ws, name)
            if spread:
                lines.append(f"For scale: {name} has a standard deviation of {spread:.3g}.")
    return lines


def _typed_margin(ctx: RunContext, ws: Workspace, hid: str, answer: Answer) -> float | None:
    """The margin the researcher typed for ``hid``: the number when the whole answer is exactly
    one number. Other words are read by the engine's one reader of a researcher's words and shown
    back in one line, and count only on the researcher's yes; words that give no one margin (none,
    or two different numbers) are None and are never compared."""
    if answer.by != "researcher" or answer.option_id != OTHER_OPTION.id:
        return None
    text = answer.text.strip()
    if NUMBER.fullmatch(text):
        value = float(text)
        return value if math.isfinite(value) else None
    frame = ledger.statement_frame(ws)
    if frame is None or hid not in frame.hypotheses:
        return None
    frame = replace(frame, kinds=(MARGIN,), hypotheses={hid: frame.hypotheses[hid]})
    confirmed, _ = statements.confirm(
        ctx,
        f"margin-words:{hid}",
        statements.read(ctx, text, frame),
        frame,
        of_workspace(ws, frame.upstream(ws)),
    )
    said = [s for s in confirmed if (s.kind, s.subject) == (MARGIN, hid)]
    return float(said[0].value) if len(said) == 1 else None


def _judge_margin(
    ctx: RunContext, ws: Workspace, hid: str, sesoi: float, answer: Answer
) -> str | None:
    """Record what the researcher's answer to the margin question says about the proposal
    ``sesoi``. Returns the reason the proposal is not kept, or None when it is: a yes, or a typed
    number equal to it. Any other typed number is the researcher's statement, recorded as they
    typed it, and the proposal is not kept. Any other answer is a no."""
    if answer.option_id == ACCEPT:
        _record_statement(ws, hid, sesoi, answer)
        return None
    typed = _typed_margin(ctx, ws, hid, answer)
    if typed is None:
        return f"did not accept {sesoi}"
    if typed == sesoi:
        _record_statement(ws, hid, sesoi, answer)
        return None
    _record_statement(ws, hid, typed, answer)
    return f"stated {typed}, not {sesoi}: propose {typed}"


def _record_statement(ws: Workspace, hid: str, sesoi: float, answer: Answer) -> None:
    put(
        ws,
        "sesoi_statements",
        {**mapping(ws, "sesoi_statements"), hid: {"sesoi": sesoi, "label": answer.label}},
        Actor.code,
    )
    answer_findings.judge_margin(ws, hid, sesoi)
