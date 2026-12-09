"""Whether the data has enough rows to test a question's hypotheses, and how many it would need.

The rows needed come from the standard power formulas (Cohen 1988; Lakens 2022), at the usual
conventions: two-sided alpha 0.05 and power 0.8. The effect is the smallest effect of interest
the researcher gave (``Sesoi``, in Cohen's d or a correlation r); without one, Cohen's medium
effect stands in and the result says so, never a number the agent invents.

- **Two groups** (compare, or an effect of a categorical exposure): rows per group
  ``2 (z_a + z_b)^2 / d^2``, against the rows per level the data has on average.
- **A relation** (associate, or an effect of a numeric exposure): rows
  ``((z_a + z_b) / atanh(r))^2 + 3``.
- **A prediction**: ten rows per predictor (Peduzzi et al. 1996), a rule of thumb, said so.

A hypothesis stated after its columns were looked at is tested only on unseen rows, so those are
the rows counted. Too few rows does not refuse the question: the study is exploratory, its
hypotheses are proposed for a later study with the rows it would need.
"""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import Any

from logos_question.data_view import DataView
from logos_question.objects import Hypothesis, Question

ALPHA, POWER = 0.05, 0.8
#: Cohen's medium effects, the benchmark when the researcher gave no smallest effect of interest.
MEDIUM = {"d": 0.5, "r": 0.3}
#: Rows per predictor of a prediction (events per variable).
PER_PREDICTOR = 10
#: A column with more distinct values than this is read as numeric (``feasibility.MAX_LEVELS``).
MAX_LEVELS = 20
_D = ("d", "cohen's d", "cohens d", "smd", "standardized mean difference")
_R = ("r", "correlation", "pearson r")


def _z() -> float:
    normal = NormalDist()
    return normal.inv_cdf(1 - ALPHA / 2) + normal.inv_cdf(POWER)


def per_group(d: float) -> int:
    """Rows per group to detect a standardized difference ``d`` between two groups."""
    return math.ceil(2 * _z() ** 2 / d**2)


def for_correlation(r: float) -> int:
    """Rows to detect a correlation ``r``."""
    return math.ceil((_z() / math.atanh(r)) ** 2 + 3)


def _effect(hypotheses: list[Hypothesis], kind: str) -> tuple[float, str]:
    """The smallest effect of interest in ``kind`` (d or r) a hypothesis gave, with its source;
    else Cohen's medium effect, named as the benchmark it is."""
    names = _D if kind == "d" else _R
    for h in hypotheses:
        if h.sesoi is not None and h.sesoi.metric.strip().lower() in names:
            value = h.sesoi.value if kind == "d" else min(h.sesoi.value, 0.99)
            return value, f"the smallest effect of interest: {h.sesoi.source}"
    return MEDIUM[kind], f"no smallest effect of interest given: Cohen's medium {kind} used"


def power(
    question: Question, hypotheses: list[Hypothesis], data: DataView | None
) -> dict[str, Any] | None:
    """How many rows testing the hypotheses of ``question`` needs and how many the data has, or
    None when it holds no hypothesis to test or the data cannot be counted."""
    mine = [h for h in hypotheses if h.question == question.id]
    if not mine or data is None or not data.rows:
        return None
    after = any(h.look == "after" for h in mine)
    rows = (data.confirmation_rows or 0) if after else data.rows
    counted = "unseen rows" if after else "rows"
    family, targets = question.family, question.targets
    group = (targets.get("group") or targets.get("exposure") or [None])[0]
    levels = data.distinct.get(group) if group else None
    if family in ("compare", "effect") and levels and levels <= MAX_LEVELS:
        effect, source = _effect(mine, "d")
        need, have = per_group(effect), rows // max(levels, 1)
        what = f"rows per group of {group} ({levels} groups) to detect d = {effect:g}"
    elif family in ("associate", "effect"):
        effect, source = _effect(mine, "r")
        need, have = for_correlation(effect), rows
        what = f"{counted} to detect r = {effect:g}"
    elif family == "predict":
        predictors = len(targets.get("predictors", [])) or 1
        need, have = PER_PREDICTOR * predictors, rows
        source = f"rule of thumb: {PER_PREDICTOR} rows per predictor"
        what = f"{counted} for {predictors} predictor(s)"
    else:
        return None
    return {
        "needed": need,
        "have": have,
        "what": what,
        "source": source,
        "alpha": ALPHA,
        "power": POWER,
        "powered": have >= need,
    }


def item(found: dict[str, Any]) -> dict[str, Any]:
    """The feasibility item of a power check: met when the data has the rows the test needs."""
    if found["powered"]:
        text = f"{found['have']} {found['what']}: {found['needed']} needed ({found['source']})"
    else:
        text = (
            f"only {found['have']} {found['what']}, about {found['needed']} needed at alpha "
            f"{found['alpha']} and power {found['power']} ({found['source']}): the study is "
            "exploratory, its hypotheses are proposed for a study with that many rows"
        )
    return {"key": "power", "met": found["powered"], "text": text, **found}
