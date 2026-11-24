"""set_decision_rule: the smallest effect of interest, direction and label of a hypothesis."""

from __future__ import annotations

import math
import re
from typing import Any, Literal

from logos_contract.actions import ActionGroup, ActionType
from logos_contract.artifacts.dataset import NUMERIC_MEASURES
from logos_engine import Answer, AskOption, Tool
from logos_engine.context import OTHER_OPTION, RunContext
from logos_engine.harness import (
    Actor,
    Ask,
    HarnessTool,
    QuestionRefused,
    Workspace,
    current_workspace,
    frame,
)
from pydantic import BaseModel, Field

from logos_experiment_design import answer_findings, ledger, releases
from logos_experiment_design.families import BOUNDS, measure_words, metric_of, metric_words
from logos_experiment_design.plan import current_diagnosis
from logos_experiment_design.tools.common import (
    ask_researcher,
    first,
    refuse,
    unknown_hypothesis,
)
from logos_experiment_design.workspace import (
    DIRECTIONS,
    LABELS,
    MARGIN_AGENT_PROPOSAL,
    MARGIN_AGENT_SOURCE,
    MARGIN_RESEARCHER_SOURCE,
    hypothesis_of,
    label_limits_of,
    limits_of,
    mapping,
    margin_statement,
    put,
    variables_of,
)

SET_DECISION_RULE = ActionType(
    name="experiment_design.set_decision_rule", group=ActionGroup.content_judgment
)

#: Where a SESOI can come from: a card of the hypothesis's evidence, the scale of the instrument,
#: a recorded reply of the researcher, or a generic convention that code computes.
SOURCE_KINDS = ("literature", "instrument", "researcher", "convention")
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
#: The metric whose estimate is a test statistic, not an effect size: it has no interval.
NO_INTERVAL_METRIC = "likelihood_ratio"
#: The metrics that never take a negative value, so a sign cannot be predicted on them.
NON_NEGATIVE = frozenset(
    {metric for metric, (low, _) in BOUNDS.items() if low >= 0} | {NO_INTERVAL_METRIC}
)
SIGNED_DIRECTIONS = ("> 0", "< 0")
#: The option ids of the question to the researcher; they are the ids every approval gate uses.
ACCEPT, DECLINE = "approve", "reject"
#: A typed answer counts as a number only when it is exactly one.
NUMBER = re.compile(r"[+-]?(\d+(\.\d*)?|\.\d+)")
CONVENTION_NOTE = (
    "This SESOI is a generic convention (a standardized small effect), not a judgment about the "
    "field or about what matters for the question; the researcher can replace it with a source "
    "kind that says more."
)
CONVENTION_SOURCE = "A generic small effect computed by code"


class RuleArgs(BaseModel):
    hypothesis_id: str
    sesoi: float | None = Field(
        default=None,
        gt=0,
        description="Smallest effect worth acting on, on the metric's scale. Omit it for the "
        "kind convention: code computes it, and a number you pass is refused.",
    )
    sesoi_source_kind: Literal["literature", "instrument", "researcher", "convention"] = Field(
        description="literature: sesoi_card_id names a card the hypothesis cites. instrument: "
        "the scale of the outcome gives the meaning (a point of a 0 to 10 scale); the researcher "
        "confirms your value when asked, and the plan states a limitation if nobody did. "
        "researcher: the researcher confirms your value when asked. convention: code computes a "
        "generic small effect from the released spread of the outcome and asks the researcher "
        "to keep it. While code can compute that value, researcher and instrument are refused "
        "until the researcher has declined it."
    )
    sesoi_card_id: str | None = Field(
        default=None, description="The id of the card, for the kind literature only."
    )
    sesoi_source: str = Field(
        description="In words, why this value is the smallest effect worth acting on."
    )
    direction: Literal["> 0", "< 0", "!= 0", "≈ 0"] = Field(
        description="The prediction of the hypothesis (a sign, a difference of either sign, or "
        "no effect beyond the SESOI); it must equal the prediction. A metric that is never "
        "negative (cramers_v, eta_squared, epsilon_squared) takes != 0 or ≈ 0 only."
    )
    label: Literal["confirmatory", "exploratory"] = Field(
        description="exploratory exactly when run_diagnosis names a label limit for the "
        "hypothesis (label_must_be tells the label)."
    )
    label_reason: str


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


def cited_cards(ws: Workspace, hid: str) -> set[str]:
    """The ids of the cards the hypothesis's evidence trail cites: the cards of the literature the
    plan can name (the hand-off holds no card text)."""
    hypothesis = hypothesis_of(ws, hid) or {}
    return {
        str(card)
        for step in hypothesis.get("evidence_trail") or []
        for card in step.get("card_ids") or []
    }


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


def instrument_problem(ws: Workspace, hid: str) -> str | None:
    """Why the scale of the instrument cannot give the SESOI of ``hid`` a meaning, or None."""
    metric = _metric(ws, hid)
    if metric not in OUTCOME_UNITS:
        return (
            f"{hid}: the kind instrument needs a SESOI in outcome units (mean_difference or "
            f"linear_coefficient), but it is read on {metric}"
        )
    outcome = ((hypothesis_of(ws, hid) or {}).get("outcome") or [None])[0]
    row = variables_of(ws).get(outcome) or {}
    if row.get("type") != "numeric" or row.get("measure") not in ("ordinal", *NUMERIC_MEASURES):
        return (
            f"{hid}: the kind instrument needs an outcome that is an ordered or bounded numeric "
            f"scale in the dictionary, and {outcome} is not"
        )
    if _outcome_changed(ws, hid):
        return (
            f"{hid}: the outcome is transformed, so its scale no longer gives the SESOI a meaning"
        )
    return None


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


def capped_source(r: float, card_id: str) -> str:
    """Where a margin comes from when the cards report a correlation above the conventional small
    one: the convention, said as such."""
    return (
        f"A generic small effect that code computes. Card {card_id} reports a larger correlation "
        f"(of size {r:.2g}), which is not the least effect that matters, so the conventional small "
        f"correlation (r = {SMALL_R}) sets the margin."
    )


def margin_source_words(ws: Workspace, hid: str, rule: dict[str, Any]) -> str:
    """Where the margin of ``rule`` comes from, in words that code writes from the kind and not
    from the model's wording, so that no sentence of a model is cut short."""
    statement = margin_statement(ws, hid, rule.get("sesoi"))
    if carried := statement.get("carried"):
        return f"researcher: your answer {carried}, used again without asking"
    if statement.get("source_kind") == MARGIN_AGENT_PROPOSAL:
        return MARGIN_AGENT_SOURCE
    if statement.get("source_kind") == "researcher":
        return MARGIN_RESEARCHER_SOURCE
    kind = rule.get("sesoi_source_kind")
    card = rule.get("sesoi_card_id")
    if kind == "convention":
        capped = capped_correlation(ws, hid)
        if capped is not None and card:
            return (
                f"convention: the card reports a correlation of size {capped:.2g}, more than a "
                "small effect, so a generic small effect is used"
            )
        return CONVENTION_SOURCE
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
    return "researcher: the value you stated"


def _kind_problems(ws: Workspace, hid: str, rule: dict[str, Any]) -> list[str]:
    """What the source kind of the rule claims and the plan cannot back."""
    kind = rule.get("sesoi_source_kind")
    if kind not in SOURCE_KINDS:
        return [f"{hid}: decision_rule.sesoi_source_kind must be one of {', '.join(SOURCE_KINDS)}"]
    if kind == "literature":
        cited = cited_cards(ws, hid)
        if rule.get("sesoi_card_id") not in cited:
            return [
                f"{hid}: sesoi_card_id {rule.get('sesoi_card_id')!r} is not a card the hypothesis "
                f"cites; the cards it cites are {', '.join(sorted(cited)) or 'none'}"
                + ("" if cited else " (use the kind instrument, researcher or convention)")
            ]
        published, _ = literature_value(ws, hid)
        if published is None:
            return [
                f"{hid}: no card the hypothesis cites reports a correlation for this pair on a "
                f"scale the metric reads, so the number {rule.get('sesoi')} is not in any quote "
                "that supports it; use the kind researcher, instrument or convention, which the "
                "researcher confirms"
            ]
        if rule.get("sesoi") != published:
            return [
                f"{hid}: the margin of the kind literature is {published}, which code computes "
                "from the published correlation; it is not typed"
            ]
    elif kind == "instrument":
        return [p] if (p := instrument_problem(ws, hid)) else []
    elif kind == "researcher":
        stated = (mapping(ws, "sesoi_statements").get(hid) or {}).get("sesoi")
        if stated is None or stated != rule.get("sesoi"):
            return [
                f"{hid}: no recorded reply of the researcher states the SESOI {rule.get('sesoi')}"
            ]
    else:
        value, why = convention_value(ws, hid)
        if value is None:
            return [why]
        if rule.get("sesoi") != value:
            return [f"{hid}: the convention SESOI is {value}, which code computes; it is not typed"]
    return []


def rule_problems(ws: Workspace, hid: str, rule: dict[str, Any] | None) -> list[str]:
    hypothesis = hypothesis_of(ws, hid)
    if hypothesis is None:
        return [f"{hid}: it is not a hypothesis of the set"]
    if rule is None:
        return [f"{hid}: it has no decision rule"]
    found: list[str] = []
    if not isinstance(rule.get("sesoi"), int | float) or not rule["sesoi"] > 0:
        found.append(f"{hid}: decision_rule.sesoi must be above zero")
    metric = _metric(ws, hid)
    sesoi = rule.get("sesoi")
    if metric == NO_INTERVAL_METRIC:
        found.append(
            f"{hid}: {metric} grows with the sample size and has no interval, so no margin can be "
            "held against it; use a family whose estimate is an effect size with an interval "
            "(for a categorical outcome, logistic regression or chi-square)"
        )
    if metric in NON_NEGATIVE and rule.get("direction") in SIGNED_DIRECTIONS:
        found.append(
            f"{hid}: decision_rule.direction {rule['direction']} cannot hold on {metric}, which is "
            "never negative; use != 0 or ≈ 0"
        )
    if metric in BOUNDS and isinstance(sesoi, int | float) and sesoi > 0:
        low, high = BOUNDS[metric]
        if not low < sesoi < high:
            found.append(
                f"{hid}: decision_rule.sesoi {sesoi} cannot be reached on {metric}: no data gives "
                f"an estimate at or beyond {low} or {high}; it must lie strictly between them"
            )
    if not str(rule.get("sesoi_source") or "").strip():
        found.append(f"{hid}: decision_rule.sesoi_source is empty; say where the SESOI comes from")
    found += _kind_problems(ws, hid, rule)
    direction = rule.get("direction")
    prediction = hypothesis["prediction"]
    if direction not in DIRECTIONS:
        found.append(f"{hid}: decision_rule.direction must be one of {', '.join(DIRECTIONS)}")
    elif prediction is not None and direction != prediction:
        found.append(
            f"{hid}: decision_rule.direction {direction} does not agree with the prediction "
            f"{prediction}"
        )
    if rule.get("label") not in LABELS:
        found.append(f"{hid}: decision_rule.label must be confirmatory or exploratory")
    if not str(rule.get("label_reason") or "").strip():
        found.append(f"{hid}: decision_rule.label_reason is empty")
    diagnosis = current_diagnosis(ws, hid)
    if diagnosis is not None and rule.get("label") in LABELS:
        power = diagnosis["power"]["value"]
        must = label_for(ws, hid, diagnosis)
        if rule["label"] != must:
            min_power = limits_of(ws).min_power
            if must == "confirmatory":
                why = (
                    f"the diagnosed power {power:.3f} at the SESOI is not below min_power "
                    f"{min_power} and the diagnosis records no limit"
                )
            else:
                below = [
                    f"the diagnosed power {power:.3f} at the SESOI is below min_power {min_power}"
                ]
                why = "; ".join(
                    (below if power < min_power else []) + label_limits_of(ws, hid, diagnosis)
                )
            found.append(f"{hid}: the label must be {must}: {why}")
    return found


def _set(ctx: RunContext, args: RuleArgs) -> dict[str, Any]:
    ws = current_workspace()
    hid = args.hypothesis_id
    if reason := unknown_hypothesis(ws, hid):
        return refuse(reason)
    kind = args.sesoi_source_kind
    sesoi = args.sesoi
    card_id = args.sesoi_card_id
    has_range = bool((hypothesis_of(ws, hid) or {}).get("prior_effect_range"))
    unreleased = (
        _release_spread(ctx, ws, hid)
        if kind in ("convention", "literature") and has_range
        else None
    )
    if unreleased:
        return refuse(unreleased)
    published, published_card = literature_value(ws, hid)
    capped = capped_correlation(ws, hid)
    source = args.sesoi_source
    if published is not None and kind == "convention" and capped is None:
        return refuse(
            f"{hid}: the cards report a correlation for this pair ({published_card}): use the "
            "kind literature; code computes the margin from it"
        )
    if published is not None and kind == "literature":
        if sesoi is not None and sesoi != published:
            return refuse(
                f"{hid}: the margin of the kind literature is {published}, which code computes "
                "from the published correlation; it is not typed"
            )
        sesoi, card_id = published, card_id or published_card
        if capped is not None:
            # the margin is the convention: say so, and ask the researcher as the convention does
            kind, sesoi = "convention", None
    if kind == "convention":
        source = CONVENTION_SOURCE
        if published is not None and capped is not None:
            card_id = card_id or published_card
            source = capped_source(capped, str(card_id))
        if sesoi is not None:
            return refuse(
                f"{hid}: the kind convention takes no sesoi: code computes it; omit the number"
            )
        if reason := _release_spread(ctx, ws, hid):
            return refuse(reason)
        sesoi, why = convention_value(ws, hid)
        if sesoi is None:
            return refuse(why)
        if reason := _confirm_convention(ctx, ws, hid, sesoi):
            return refuse(reason)
    elif sesoi is None:
        return refuse(f"{hid}: the kind {kind} needs the sesoi you propose")
    elif kind in ("researcher", "instrument"):
        # a scale that cannot give the value a meaning is refused by the rule check below, and the
        # researcher is not asked about a value that will be refused
        unusable = kind == "instrument" and instrument_problem(ws, hid)
        if not unusable and (reason := _convention_first(ctx, ws, hid, kind)):
            return refuse(reason)
        if not unusable and (reason := _confirm_margin(ctx, ws, hid, sesoi, kind)):
            return refuse(reason)
    rule = args.model_dump(mode="json", exclude={"hypothesis_id", "sesoi_card_id"})
    rule["sesoi"] = sesoi
    rule["sesoi_source_kind"], rule["sesoi_source"] = kind, source
    if card_id is not None:
        rule["sesoi_card_id"] = card_id
    if found := rule_problems(ws, hid, rule):
        return refuse(first(found))
    if revisions := _revisions(ws, hid, sesoi):
        rule["sesoi_revisions"] = revisions
    put(ws, "decision_rules", {**mapping(ws, "decision_rules"), hid: rule})
    ledger.sync(ws, hid)
    result: dict[str, Any] = {"ok": True, "hypothesis_id": hid}
    if kind == "convention":
        result["sesoi"] = sesoi
        result["note"] = CONVENTION_NOTE
    program = mapping(ws, "programs").get(hid)
    if program is not None:
        result["sesoi_scale"] = metric_words(program["family"])
    return result


def _revisions(ws: Workspace, hid: str, sesoi: float) -> list[dict[str, Any]]:
    """Every change of the SESOI of ``hid``, with the power of the last diagnosis when one had
    run, so that a bar moved after its power was seen stays visible in the plan."""
    previous = mapping(ws, "decision_rules").get(hid)
    if previous is None:
        return []
    revisions = list(previous.get("sesoi_revisions") or [])
    if previous["sesoi"] != sesoi:
        diagnosis = mapping(ws, "diagnosis").get(hid)
        power = diagnosis["power"]["value"] if diagnosis else None
        revisions.append({"from": previous["sesoi"], "to": sesoi, "power_seen": power})
    return revisions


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


def _scale_lines(ctx: RunContext, ws: Workspace, hid: str, sesoi: float) -> list[str]:
    """What the margin means against the released spread of the outcome and, for a slope, of the
    exposure. A release that fails leaves the lines out; the question is still asked."""
    columns = _spread_columns(ws, hid)
    if not columns:
        return []
    if _metric(ws, hid) == LOG_ODDS:
        _release_spread(ctx, ws, hid)
        per = releases.released_sd(ws, columns[0])
        if not per:
            return []
        return [
            f"One standard deviation of {columns[0]} is {per:.3g}, so {sesoi} per unit is an odds "
            f"ratio of {math.exp(sesoi * per):.2f} per standard deviation."
        ]
    outcome, exposure = columns[0], (columns[1] if len(columns) > 1 else None)
    _release_spread(ctx, ws, hid)
    spread = releases.released_sd(ws, outcome)
    if spread is None:
        return []
    lines = [
        f"For scale: {outcome} has a standard deviation of {spread:.3g}, so {sesoi} is about "
        f"{_share(sesoi / spread)} of one standard deviation."
    ]
    per = releases.released_sd(ws, exposure) if exposure else None
    if exposure and per:
        lines.append(
            f"One standard deviation of {exposure} is {per:.3g}, a change of {sesoi * per:.3g} "
            f"in {outcome} at this margin."
        )
    return lines


MARGIN_SUGGESTED = (
    "Yes, if you can say why a change of this size would matter to a reader. With no knowledge "
    "of the field, keep the generic small effect named above when one is shown. The plan then "
    "says the value is a generic one that code computed, not your judgment. Do not pick a "
    "number to get a result."
)
MARGIN_OTHERWISE = (
    "Choose No and give another value. A larger value makes it easier to conclude that no "
    "effect matters and harder to conclude that one does; a smaller value does the reverse."
)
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


SEALED_MARGIN_SUGGESTED = (
    "Type one number, in the units the question names, if you can say why a change of that size "
    "would matter to a reader. If you have no value in mind, say so: the plan then says the "
    "value is the agent's proposal, not your judgment. Do not pick a number to get a result."
)
SEALED_MARGIN_OTHERWISE = (
    "A larger value makes it easier to conclude that no effect matters and harder to conclude "
    "that one does; a smaller value does the reverse. Anything but one number is not compared "
    "with the agent's proposal."
)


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


def margin_question(ctx: RunContext, ws: Workspace, hid: str, sesoi: float | None = None) -> str:
    """The question about the margin in the frame of a decision: the sentence that states the
    margin, the scale lines as the data, the suggestion, the other choice and why it matters. With
    no ``sesoi`` it is the sealed form: it asks for a number and states no proposed value."""
    if sesoi is None:
        decision, *data = _sealed_margin_lines(ctx, ws, hid)
        return frame(
            decision,
            " ".join(data),
            SEALED_MARGIN_SUGGESTED,
            SEALED_MARGIN_OTHERWISE,
            MARGIN_MATTERS,
        )
    decision, *data = _margin_lines(ctx, ws, hid, sesoi)
    return frame(decision, " ".join(data), MARGIN_SUGGESTED, MARGIN_OTHERWISE, MARGIN_MATTERS)


def _margin_lines(ctx: RunContext, ws: Workspace, hid: str, sesoi: float) -> list[str]:
    """The sentence that states the margin in plain words, written by code from the estimand: what
    changes, by how much, per how much of the exposure; then the lines that give it a scale on the
    outcome."""
    metric = _metric(ws, hid) or "the metric of the program"
    estimand = mapping(ws, "estimands").get(hid) or {}
    exposure = estimand.get("exposure") or {}
    outcome = (estimand.get("outcome") or {}).get("variable")
    contrast = exposure.get("contrast")
    if metric in OUTCOME_UNITS and outcome and exposure.get("variable"):
        if isinstance(contrast, list) and len(contrast) == 2:
            change = (
                f"a difference of {sesoi} in {outcome} between {contrast[1]} and {contrast[0]} "
                f"on {exposure['variable']}"
            )
        else:
            change = f"a change of {sesoi} in {outcome} for {_per_unit(ws, exposure['variable'])}"
        lines = [f"For {hid}: {change}. Is this the smallest change worth acting on?"]
        lines += _scale_lines(ctx, ws, hid, sesoi)
        small, _ = convention_value(ws, hid)
        if len(lines) > 1 and small is not None:
            lines.append(f"A generic small effect here would be {small}.")
        return lines
    words = measure_words(metric)
    per_unit = metric == LOG_ODDS and bool(_spread_columns(ws, hid))
    each = (
        _per_unit(ws, exposure["variable"])
        if exposure.get("variable")
        else "each extra unit of the exposure"
    )
    lines = [
        f"For {hid}: a value of {sesoi} on {metric} ({words}), "
        + (f"for {each}. " if per_unit else "which has no units. ")
        + "Is this the smallest effect worth acting on?"
    ]
    if per_unit:
        lines += _scale_lines(ctx, ws, hid, sesoi)
    small, _ = convention_value(ws, hid)
    if metric in SMALL_BY_METRIC and small is not None:
        lines.append(f"For scale: a generic small effect on {metric} is {small}.")
    return lines


def _ask_margin(ctx: RunContext, ws: Workspace, hid: str, sesoi: float) -> Answer:
    """Offer the proposal without showing its number, and allow the researcher to type a value.
    Keep the first proposal to compare with any number the researcher gives."""
    answer_findings.note_first_margin(ws, hid, sesoi)
    ask = Ask(
        header="Margin",
        text=margin_question(ctx, ws, hid),
        options=(
            AskOption(
                id=ACCEPT,
                label="I have no value in mind: use the one the agent proposes",
                description="The proposed value is kept and the plan says you accepted it.",
            ),
            AskOption(
                id=DECLINE,
                label="I have a value, but I cannot give it as one number",
                description="The proposal is not kept; say your value in words and the agent "
                "proposes it.",
            ),
        ),
        recommended=ACCEPT,
        why="The SESOI decides every verdict of the hypothesis and only you can judge it.",
    )
    return ask_researcher(
        ctx, f"margin:{hid}", lambda _: ask, ("sesoi_statements",), suggestion_last=False
    )


def _typed_margin(answer: Answer) -> float | None:
    """The number the researcher typed when the whole answer is exactly one number; anything else
    is None and is never compared."""
    if answer.by != "researcher" or answer.option_id != OTHER_OPTION.id:
        return None
    text = answer.text.strip()
    if not NUMBER.fullmatch(text):
        return None
    value = float(text)
    return value if math.isfinite(value) else None


def _judge_margin(ws: Workspace, hid: str, sesoi: float, answer: Answer) -> str | None:
    """Record what the researcher's answer to the margin question says about the proposal
    ``sesoi``. Returns the reason the proposal is not kept, or None when it is: a yes, or a typed
    number equal to it. Any other typed number is the researcher's statement, recorded as they
    typed it, and the proposal is not kept. Any other answer is a no."""
    if answer.option_id == ACCEPT:
        _record_statement(ws, hid, sesoi, answer)
        return None
    typed = _typed_margin(answer)
    if typed is None:
        return f"did not accept {sesoi}"
    if typed == sesoi:
        _record_statement(ws, hid, sesoi, answer)
        return None
    _record_statement(ws, hid, typed, answer)
    return f"stated {typed}, not {sesoi}: propose {typed}"


def _record_statement(ws: Workspace, hid: str, sesoi: float, answer: Answer) -> None:
    source_kind = MARGIN_AGENT_PROPOSAL if answer.option_id == ACCEPT else "researcher"
    put(
        ws,
        "sesoi_statements",
        {
            **mapping(ws, "sesoi_statements"),
            hid: {"sesoi": sesoi, "label": answer.label, "source_kind": source_kind},
        },
        Actor.code,
    )
    answer_findings.judge_margin(ws, hid, sesoi)


def _convention_first(ctx: RunContext, ws: Workspace, hid: str, kind: str) -> str | None:
    """The refusal of a typed value while code can compute the convention value of ``hid`` and the
    researcher has not declined it, else None. A value the model guesses must not decide a verdict
    when a computed one waits for the researcher's yes or no."""
    _release_spread(ctx, ws, hid)
    value, _ = convention_value(ws, hid)
    if value is None:
        return None
    declined = mapping(ws, "sesoi_declines").get(hid) or {}
    if declined.get("sesoi") == value:
        return None
    return (
        f"{hid}: code can compute a generic small effect here ({value}), and the researcher has "
        f"not declined it; call set_decision_rule with the kind convention first. The kind {kind} "
        "works once the researcher declines that value."
    )


def _confirm_convention(ctx: RunContext, ws: Workspace, hid: str, value: float) -> str | None:
    """Make sure the researcher accepts the convention ``value`` of ``hid``, asking once per value:
    a yes keeps it, a no is recorded and refused. With no researcher present the value is kept and
    the plan states that nobody confirmed it. The reason it was refused, or None."""
    if (mapping(ws, "sesoi_statements").get(hid) or {}).get("sesoi") == value:
        return None
    declined = (mapping(ws, "sesoi_declines").get(hid) or {}).get("sesoi") == value
    try:
        answer = None if declined else _ask_margin(ctx, ws, hid, value)
    except QuestionRefused as exc:
        return f"{hid}: {exc}"
    if answer is not None and answer.by != "researcher":
        return None
    if answer is not None:
        reason = _judge_margin(ws, hid, value, answer)
        if reason is None:
            return None
        put(
            ws,
            "sesoi_declines",
            {**mapping(ws, "sesoi_declines"), hid: {"sesoi": value, "text": answer.text}},
            Actor.code,
        )
        if _typed_margin(answer) is not None:
            return (
                f"{hid}: the researcher {reason} with the kind researcher; the convention value "
                f"{value} is declined"
            )
    said = f" and wrote: {answer.text}" if answer is not None and answer.text else ""
    return (
        f"{hid}: the researcher did not accept the convention value {value}{said}; propose the "
        "researcher's own value with the kind researcher"
    )


def _confirm_margin(
    ctx: RunContext, ws: Workspace, hid: str, sesoi: float, kind: str
) -> str | None:
    """Make sure the researcher stated ``sesoi`` for ``hid``: a recorded reply with the same value
    counts, so one value is asked once whatever the kind. The reason it was not stated, or None.
    With no researcher present the kind researcher is refused; the kind instrument is kept and the
    plan states that nobody confirmed the value."""
    if (mapping(ws, "sesoi_statements").get(hid) or {}).get("sesoi") == sesoi:
        return None
    try:
        answer = _ask_margin(ctx, ws, hid, sesoi)
    except QuestionRefused as exc:
        return f"{hid}: {exc}"
    if answer.by != "researcher":
        if kind == "instrument":
            return None
        return f"{hid}: no researcher answered; use the kind literature, instrument or convention"
    if reason := _judge_margin(ws, hid, sesoi, answer):
        if _typed_margin(answer) is not None:
            return f"{hid}: the researcher {reason} with the kind researcher"
        said = f" and wrote: {answer.text}" if answer.text else ""
        return f"{hid}: the researcher {reason}{said}; propose their value"
    return None


def decision_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "set_decision_rule",
                "Set the decision rule of one hypothesis: the SESOI with its source kind "
                "(literature with a card the hypothesis cites; instrument for the scale of the "
                "outcome; researcher, whom code asks to confirm your value; convention, a generic "
                "small effect that code computes and the researcher keeps or declines, so you pass "
                "no number; call it first while code can compute the value: researcher and "
                "instrument are refused until the researcher declines it), the "
                "direction (it must agree with the hypothesis's prediction) and the label. "
                "The label is exploratory exactly when run_diagnosis names a label limit (power "
                "below min_power, power within its Monte Carlo error of it, or a twin whose "
                "spread differs from the release); a new SESOI needs a new diagnosis. The SESOI "
                "is read on the estimand's "
                "effect measure, which is the metric of the program's family (the result names "
                "it); sesoi_source describes the value on that measure, and a bounded metric "
                "refuses a SESOI at or beyond its bounds. Code derives the interpretation "
                "table and the family structure.",
                RuleArgs,
                _set,
                mutates=True,
            ),
            SET_DECISION_RULE.name,
        )
    ]
