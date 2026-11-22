"""What a confirmation test of a hypothesis can show and what that would change, computed by code
before any confirmation row is read. No model writes any of it.

Resolution. The smallest |r| the confirmation rows detect with power ``POWER`` at the worst level
Holm gives a family of the set's size (alpha over the number of hypotheses), from
``logos_analysis.detectable``.

Scenarios. With no prior: the true correlation at zero, at plus and minus the smallest effect of
interest, at the low and the high end of the published range and at the low end with its sign
reversed. For each, the chance of each verdict comes from the normal approximation of the Fisher z
estimate and the verdict rule of ``logos_analysis.verdict`` itself, on the rows of the
interpretation table the design stage writes (only their conditions are needed here).

Sign and size errors. At the low end of the published range: the chance that a significant
estimate has the wrong sign, and how many times larger than the truth a significant estimate is
on average (Gelman and Carlin 2014, "Beyond power calculations").

What changes. A fixed table maps the state of the claim's cell of the evidence map and the verdict
to one label of a closed list. The chance that the result changes nothing is the mean over the
scenarios of the chance of a verdict whose label changes nothing. It ranks hypotheses and never
blocks one.

A hypothesis from the exploration rows has the resolution only: an estimate of those rows never
sets a prior, a published range or a smallest effect of interest. So does a claim whose cell holds
no study but whose literature the search did not read (``evidence_map.not_read``): an empty cell
then shows nothing of what is known, and a change of knowledge read from it would be invented."""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any

from logos_analysis.detectable import correlation_mde
from logos_analysis.verdict import facts, row_index
from logos_contract.handoff import Stakes, StakesScenario
from scipy.stats import norm, truncnorm

from logos_hypothesis.evidence.evidence_map import not_read
from logos_hypothesis.evidence.models import GapType, MapCell

ALPHA = 0.05
POWER = 0.8
#: The smallest effect of interest when none is suggested: the conventional small correlation.
CONVENTIONAL_SESOI = 0.1
MDE_SCALE = "correlation r, Fisher z approximation"
#: A cell's studies agree with precision when there are at least this many and their certainty
#: ceiling is at least moderate.
PRECISE_STUDIES = 3
_PRECISE_CERTAINTY = ("high", "moderate")

#: The states of a claim's cell of the evidence map.
NO_CARD, CONFLICTING, AGREE_FEW, AGREE_PRECISE = (
    "no_card",
    "conflicting",
    "agree_few_studies",
    "agree_precise",
)
#: The verdicts the knowledge table reads.
VERDICTS = ("supported", "contradicted", "equivalent", "inconclusive")
NO_CHANGE = "no_change"
#: What each verdict would change, by the state of the cell: (label, whether it changes what is
#: known). A supported verdict on a cell whose studies already agree with precision changes
#: nothing unless its interval is narrower, which is not known before the test, so it counts as
#: no change.
KNOWLEDGE_CHANGE: dict[str, dict[str, tuple[str, bool]]] = {
    NO_CARD: {
        "supported": ("first_estimate", True),
        "contradicted": ("first_estimate_unexpected_direction", True),
        "equivalent": ("first_shown_negligible", True),
        "inconclusive": (NO_CHANGE, False),
    },
    CONFLICTING: {
        "supported": ("tips_toward_one_side", True),
        "contradicted": ("tips_toward_the_other_side", True),
        "equivalent": ("narrows_toward_zero", True),
        "inconclusive": (NO_CHANGE, False),
    },
    AGREE_FEW: {
        "supported": ("reinforces_and_narrows_if_tighter", True),
        "contradicted": ("challenges_the_agreement", True),
        "equivalent": ("challenges_the_agreement", True),
        "inconclusive": (NO_CHANGE, False),
    },
    AGREE_PRECISE: {
        "supported": ("no_change_unless_the_interval_is_narrower", False),
        "contradicted": ("strong_challenge", True),
        "equivalent": ("strong_challenge", True),
        "inconclusive": (NO_CHANGE, False),
    },
}
#: A column of the knowledge table is what the result says of the effect: an effect in the
#: direction a directed hypothesis predicts (supported), the other way (contradicted), negligible
#: (equivalent) or not settled (inconclusive). The verdict of the interpretation table is read in
#: that column first. A significant effect inside the margin says the effect is negligible. A
#: hypothesis of no effect is supported when the effect is negligible and contradicted when an
#: effect lies beyond the margin, which is an effect as the studies report one.
_READ_AS = {"trivial": "equivalent"}
_READ_AS_NO_EFFECT = {**_READ_AS, "supported": "equivalent", "contradicted": "supported"}

#: The conditions of the interpretation table of a hypothesis with a direction, in table order.
_DIRECTED = (
    (
        "supported",
        {"p_below_adjusted_alpha": True, "sign": "predicted", "tost_p_below_adjusted_alpha": False},
    ),
    ("trivial", {"p_below_adjusted_alpha": True, "tost_p_below_adjusted_alpha": True}),
    ("contradicted", {"p_below_adjusted_alpha": True, "sign": "opposite"}),
    ("equivalent", {"p_below_adjusted_alpha": False, "tost_p_below_adjusted_alpha": True}),
    ("inconclusive", {"otherwise": True}),
)
#: Those of a hypothesis that predicts no effect beyond the margin.
_NO_EFFECT = (
    ("supported", {"tost_p_below_adjusted_alpha": True}),
    ("trivial", {"never": True}),
    ("contradicted", {"equivalence_interval_outside_sesoi": True}),
    ("equivalent", {"never": True}),
    ("inconclusive", {"otherwise": True}),
)


def _table(prediction: str) -> list[dict[str, Any]]:
    rows = _NO_EFFECT if prediction == "≈ 0" else _DIRECTED
    table = [{"verdict": v, "condition": dict(c)} for v, c in rows]
    if prediction == "!= 0":  # no sign contradicts a claim of either sign
        table[2]["condition"] = {"never": True}
    return table


def _pieces(cuts: list[float], centre: float, se: float) -> list[tuple[float, float]]:
    """The stretches between the points where the verdict can change, each as a point inside it
    and the normal chance that the estimate falls in it. The verdict is the same over a stretch,
    so the chances are exact."""
    edges = [-math.inf, *sorted(set(cuts)), math.inf]
    found = []
    for low, high in zip(edges, edges[1:], strict=False):
        inside = (
            (low + high) / 2
            if math.isfinite(low) and math.isfinite(high)
            else (high - se if math.isfinite(high) else low + se)
        )
        mass = norm.cdf((high - centre) / se) - norm.cdf((low - centre) / se)
        found.append((inside, float(mass)))
    return found


@lru_cache(maxsize=4096)
def verdict_chances(
    r_true: float, n: int, alpha: float, prediction: str, sesoi_r: float
) -> dict[str, float]:
    """The chance of each verdict when the true correlation is ``r_true`` and ``n`` rows test it at
    level ``alpha``: the Fisher z estimate is normal around the true z with error 1 / sqrt(n - 3),
    and the estimate of each stretch goes through the verdict rule. ``trivial`` is kept apart."""
    se = 1 / math.sqrt(n - 3)
    sesoi = math.atanh(sesoi_r)
    rule = {"direction": prediction, "sesoi": sesoi, "alpha": alpha}
    table = _table(prediction)
    half, half90 = float(norm.isf(alpha / 2)) * se, float(norm.isf(alpha)) * se
    # where the test, the sign, the equivalence test and each interval meet the margin
    cuts = [0.0, half, sesoi - half, sesoi + half, sesoi - half90, sesoi + half90]
    cuts = [c for cut in cuts for c in (cut, -cut)]
    chances = dict.fromkeys([*VERDICTS, "trivial"], 0.0)
    for value, weight in _pieces(cuts, math.atanh(r_true), se):
        estimate = {
            "value": value,
            "se": se,
            "ci_low": value - half,
            "ci_high": value + half,
            "ci90_low": value - half90,
            "ci90_high": value + half90,
            "p_value": float(2 * norm.sf(abs(value) / se)),
        }
        p_tost = max(norm.sf((value + sesoi) / se), norm.sf((sesoi - value) / se))
        held = facts(estimate, rule, estimate["p_value"] < alpha, bool(p_tost < alpha))
        index = row_index(table, held)
        chances[table[index]["verdict"] if index is not None else "inconclusive"] += weight
    return chances


def sign_and_size_errors(r_true: float, n: int, alpha: float) -> tuple[float, float, float]:
    """At the true correlation ``r_true``: the power of the two-sided test, the chance that a
    significant estimate has the wrong sign, and the mean ratio of a significant estimate's size
    to the truth (on the Fisher z scale)."""
    lam = abs(math.atanh(r_true)) * math.sqrt(n - 3)  # the truth in standard errors
    z = float(norm.isf(alpha / 2))
    upper, lower = float(norm.sf(z - lam)), float(norm.cdf(-z - lam))
    power = upper + lower
    # the mean size of an estimate beyond each critical value, from the truncated normal
    beyond = float(truncnorm.mean(z - lam, math.inf, loc=lam))
    below = -float(truncnorm.mean(-math.inf, -z - lam, loc=lam))
    return power, lower / power, (upper * beyond + lower * below) / power / lam


def cell_state(cell: MapCell | None) -> str:
    """The state of a claim's cell: no study, studies that disagree, or studies that agree, few or
    with precision."""
    if cell is None or not cell.study_count:
        return NO_CARD
    if GapType.conflicting in cell.gaps:
        return CONFLICTING
    if cell.study_count >= PRECISE_STUDIES and cell.certainty in _PRECISE_CERTAINTY:
        return AGREE_PRECISE
    return AGREE_FEW


def knowledge_change(state: str, verdict: str, prediction: str = "> 0") -> tuple[str, bool]:
    """The label of what a verdict of a hypothesis with ``prediction`` would change in a cell of
    ``state``, and whether it changes anything."""
    read = _READ_AS_NO_EFFECT if prediction == "≈ 0" else _READ_AS
    return KNOWLEDGE_CHANGE[state][read.get(verdict, verdict)]


def confirmation_rows(snapshot: dict[str, Any] | None) -> int | None:
    """The rows of the confirmation part that the analysis can use: those complete on the columns
    of the split (``sizes``) when the dataset stage published them, otherwise every row of the
    part (``parts``); ``None`` when it withheld the counts or set no confirmation part. A row
    with an empty cell of the claim adds nothing to its power."""
    split = (snapshot or {}).get("split") or {}
    for counts in (split.get("sizes") or {}, split.get("parts") or {}):
        rows = counts.get("confirmation")
        if isinstance(rows, int) and rows > 0:
            return rows
    return None


def as_correlation(value: float, measure: str) -> float | None:
    """A published effect as a correlation: a correlation stands, a standardized mean difference d
    of two equal groups is d / sqrt(d^2 + 4), and a ratio has no such reading."""
    if measure == "correlation":
        return value
    if measure == "standardized mean difference":
        return value / math.sqrt(value**2 + 4)
    return None


def _sesoi(h: dict[str, Any]) -> tuple[float, str]:
    found = h.get("sesoi_suggestion") or {}
    value = found.get("value")
    if value is not None and (r := as_correlation(float(value), str(found.get("metric")))):
        return abs(r), "the suggested smallest effect of interest"
    return CONVENTIONAL_SESOI, "the conventional small correlation"


def _points(h: dict[str, Any], sesoi: float) -> list[tuple[str, float]]:
    points = [
        ("zero", 0.0),
        ("plus the smallest effect of interest", sesoi),
        ("minus the smallest effect of interest", -sesoi),
    ]
    published = h.get("prior_effect_range") or {}
    measure = str(published.get("measure") or "")
    low = as_correlation(float(published["low"]), measure) if published else None
    high = as_correlation(float(published["high"]), measure) if published else None
    if low is not None and high is not None:
        near, far = sorted((low, high), key=abs)
        points += [
            ("low end of the published range", near),
            ("high end of the published range", far),
            ("low end of the published range, reversed", -near),
        ]
    return [(name, max(-0.99, min(0.99, r))) for name, r in points]


def _percent(share: float) -> str:
    return f"{100 * share:.0f}%"


def _scenario(
    name: str, r: float, n: int, alpha: float, prediction: str, sesoi: float, state: str
) -> tuple[StakesScenario, float]:
    chances = verdict_chances(r, n, alpha, prediction, sesoi)
    by_label: dict[tuple[str, bool], float] = {}
    for verdict, share in chances.items():
        key = knowledge_change(state, verdict, prediction)
        by_label[key] = by_label.get(key, 0.0) + share
    (label, changes), _ = max(by_label.items(), key=lambda item: item[1])
    no_change = sum(share for (_, moves), share in by_label.items() if not moves)
    shown = ", ".join(f"{v} {_percent(s)}" for v, s in chances.items() if s >= 0.005)
    note = f"true r {r:.3g}: {shown}; most likely: {label.replace('_', ' ')}"
    return StakesScenario(name=name, changes_understanding=changes, note=note), no_change


def stakes(h: dict[str, Any], cell: MapCell | None, rows: int | None, family: int) -> Stakes:
    """The stakes of hypothesis ``h`` in a set of ``family`` hypotheses, with ``rows`` confirmation
    rows and the claim's cell ``cell``."""
    alpha = ALPHA / max(1, family)
    if rows is None or rows < 4:
        why = (
            "no confirmation row count was published"
            if rows is None
            else "the confirmation rows are too few for a correlation test"
        )
        return Stakes(
            mde_scale=MDE_SCALE,
            confirmation_rows=rows,
            sign_error_note=f"{why}, so nothing is computed",
        )
    mde = correlation_mde(rows, alpha, POWER)
    if h.get("origin") == "data":
        return Stakes(
            mde=mde,
            mde_scale=MDE_SCALE,
            confirmation_rows=rows,
            sign_error_note="from the exploration rows: only the smallest detectable effect is "
            "given, since an estimate of those rows never sets a prior range",
        )
    if cell is not None and not cell.study_count and (why := not_read(cell)):
        # An empty cell the search did not read says nothing of what is known, so no change of
        # knowledge is computed from it.
        return Stakes(
            mde=mde,
            mde_scale=MDE_SCALE,
            confirmation_rows=rows,
            sign_error_note=f"no study is placed in the claim's cell, but {why}, so what a "
            "result would change is not known: only the smallest detectable effect is given",
        )
    sesoi, sesoi_source = _sesoi(h)
    state = cell_state(cell)
    prediction = str(h.get("prediction") or "!= 0")
    scenarios, no_change = [], []
    for name, r in _points(h, sesoi):
        scenario, share = _scenario(name, r, rows, alpha, prediction, sesoi, state)
        scenarios.append(scenario)
        no_change.append(share)
    sign_note = magnitude_note = (
        "no published range in a correlation or a standardized mean difference, so no error at "
        "its low end is computed"
    )
    low = next(
        (r for name, r in _points(h, sesoi) if name == "low end of the published range"), None
    )
    if low:
        power, wrong, ratio = sign_and_size_errors(low, rows, alpha)
        sign_note = (
            f"at the low end of the published range (r {low:.3g}) the power is {_percent(power)} "
            f"and a significant estimate has the wrong sign {_percent(wrong)} of the time"
        )
        magnitude_note = (
            f"at r {low:.3g} a significant estimate is on average {ratio:.2g} times the truth"
        )
    return Stakes(
        mde=mde,
        mde_scale=MDE_SCALE,
        confirmation_rows=rows,
        p_no_change=round(sum(no_change) / len(no_change), 4),
        scenarios=scenarios,
        sign_error_note=f"{sign_note}; margin: {sesoi_source} (r {sesoi:.3g})",
        magnitude_error_note=magnitude_note,
    )


def line(found: Stakes) -> str:
    """The stakes of one hypothesis in a few words for the selection question; empty when nothing
    was computed, so the question stays short."""
    if found.mde is None:
        return ""
    text = (
        f" Stakes: with {found.confirmation_rows} complete rows kept for checking your claim, the "
        f"study can spot a link of about {found.mde:.2g} or stronger (0 is none, 1 is perfect), "
        "allowing for the several ideas tested"
    )
    if found.p_no_change is not None:
        text += f"; the chance that the result adds nothing new is {_percent(found.p_no_change)}"
    return f"{text}."
