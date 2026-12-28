"""What a study answers, in one of five ways, from the rule it locked.

The rule concludes on each comparison (``decide``); a reader asks one thing: was the hypothesis
right? ``answers`` gives one answer per hypothesis, by code, never by an agent:

- ``yes``: what it predicted holds, by at least the size that matters;
- ``more_unclear_size``: the side it predicted, but the size that matters is neither reached nor
  ruled out (or no such size was given);
- ``no``: the data rule out what it predicted;
- ``inconclusive``: the interval still holds both; with the causes, and a draft of a second round
  that runs only if the researcher approves it;
- ``not_answerable``: no result came out, with why.

An answer keeps its level beside it: a lead is a lead whatever it says. Everything is codes and
numbers; the words belong to who shows them."""

from __future__ import annotations

import math
from typing import Any

from logos_design.model import Protocol
from logos_design.reading import predicts
from logos_design.rules import apply
from scipy import stats

from logos_execution.decide import COMPARISON, Decision, Kind, answer_of
from logos_execution.family import Reading

#: the share of all the differences the folds on the other side hold to count as a change of side,
#: and the share one fold holds to carry the result alone
OPPOSITE, ONE_FOLD = 0.2, 0.6


def kind_of(reading: Reading, p: Protocol) -> Kind:
    """One result against what its hypothesis predicted."""
    return answer_of(reading.decision, p)


def widened(d: Decision) -> dict[str, float] | None:
    """The interval widened for every result read with this one, and its level; None when the
    result was read alone."""
    if d.interval_together is None:
        return None
    low, high = d.interval_together
    return {"low": low, "high": high, "alpha": d.alpha / (len(d.read_with) + 1)}


def _numbers(reading: Reading, p: Protocol) -> dict[str, Any]:
    """The numbers a result answers with, and for one that settles nothing the answer its estimate
    leans to: what to go by until more is known, never a conclusion."""
    d = reading.decision
    if d is None:
        return {}
    out = {"estimate": d.estimate, "low": d.interval[0], "high": d.interval[1]}
    if d.alpha != 0.05:
        out["alpha"] = d.alpha
    if wide := widened(d):
        out["together"] = wide
    # wholly on the side the hypothesis did not predict, however small
    side, up = predicts(p.question, p.analysis.rule), p.analysis.rule.higher_is_better
    low, high = d.interval_together or d.interval
    if side in ("better", "worse") and (high < 0 if (side == "better") == up else low > 0):
        out["opposite"] = True
    if kind_of(reading, p) != "inconclusive" or p.analysis.rule.template not in COMPARISON:
        return out
    at = d.estimate
    alone = d.model_copy(
        update={"interval": (at, at), "conclusion": apply(p.analysis.rule, at, at),
                "interval_together": None, "read_with": []}
    )
    leans = answer_of(alone, p)
    return out if leans in ("inconclusive", "not_answerable") else {**out, "leans": leans}


def together(kinds: list[Kind], *, every: bool) -> Kind:
    """One answer from several results. ``every``: the hypothesis needs each of them (the full
    model must beat the baseline and each rival), so one refutation refutes it. Otherwise results
    on both sides settle nothing as a whole."""
    found = set(kinds)
    if not found:
        return "not_answerable"
    if len(found) == 1:
        return kinds[0]
    if "no" in found:
        return "no" if every else "inconclusive"
    for weakest in ("not_answerable", "inconclusive", "more_unclear_size"):
        if weakest in found:
            return weakest  # type: ignore[return-value]
    return "yes"


def causes(reading: Reading, p: Protocol, values: list[float]) -> list[dict[str, Any]]:
    """Why a result settles nothing, read from its own numbers, the strongest cause first."""
    d, sesoi = reading.decision, p.analysis.rule.sesoi
    if d is None:
        return []
    found: list[dict[str, Any]] = []
    against = [v for v in values if v * d.estimate < 0]
    whole = sum(abs(v) for v in values)
    largest = max(values, key=abs, default=0.0)
    in_time_order = p.validation.scheme.startswith("rolling_origin")
    # a fold a hair on the other side is noise: the opposite ones must weigh something together
    if len(values) >= 3 and sum(abs(v) for v in against) >= OPPOSITE * whole > 0:
        found.append(
            {
                "code": "changes_across_folds",
                "folds": len(values),
                "opposite": len(against),
                "in_time_order": in_time_order,
                "lowest": min(values),
                "highest": max(values),
            }
        )
    elif len(values) >= 4 and whole and abs(largest) / whole > ONE_FOLD:
        found.append(
            {
                "code": "one_fold_carries_it",
                "folds": len(values),
                "fold": values.index(largest) + 1,
                "share": abs(largest) / whole,
                "in_time_order": in_time_order,
            }
        )
    half = (d.interval[1] - d.interval[0]) / 2
    if sesoi:
        # the interval of a result read over k folds is a t interval with k - 1 degrees of
        # freedom: its standard error, and the one that finds the size that matters 80% of the
        # time under the same t; rows scale the variance, so the ratio squared is how many times
        # more are needed (the degrees of freedom held, which makes it a little generous)
        df = len(values) - 1 if len(values) > 1 else None
        crit = stats.t.ppf(1 - d.alpha / 2, df) if df else stats.norm.ppf(1 - d.alpha / 2)
        se = half / crit
        needed = sesoi / (crit + (stats.t.ppf(0.8, df) if df else 0.84))
        if se > needed:
            found.append(
                {
                    "code": "too_imprecise",
                    "half_width": half,
                    "se": se,
                    "df": df,
                    "size_that_matters": sesoi,
                    "times_more_data": math.ceil((se / needed) ** 2),
                }
            )
    if any(d.p[k] < d.alpha <= d.p_adjusted.get(k, 0) for k in d.p):
        found.append({"code": "adjusted_for_many_tests", "read_with": len(d.read_with) + 1})
    if not found:
        found.append({"code": "close_to_the_limit", "estimate": d.estimate})
    return found


def round_two(reading: Reading, p: Protocol, why: list[dict[str, Any]]) -> dict[str, Any]:
    """The draft of a second round for a result that settled nothing: what to change for its first
    cause, what stays as locked, and on which rows it may conclude. It starts nothing."""
    sealed = p.data.sealed
    closed = reading.part != "sealed" and sealed is not None and not sealed.spent
    by_cause = {
        "changes_across_folds": "ask_when_it_holds",
        "one_fold_carries_it": "ask_when_it_holds",
        "too_imprecise": "more_data",
        "adjusted_for_many_tests": "fewer_comparisons",
        "close_to_the_limit": "more_data",
    }
    changes = list(dict.fromkeys(by_cause[c["code"]] for c in why))
    if closed and by_cause[why[0]["code"]] != "ask_when_it_holds":
        changes.insert(0, "confirm_on_sealed")
    return {
        "because": why[0]["code"],
        "changes": changes,
        "keeps": ["question", "outcome", "metric", "size_that_matters"],
        "rows": "sealed_rows_still_closed" if closed else "new_data_needed",
        "sealed_rows": sealed.rows if closed and sealed else None,
        # a second look at rows already read is a lead, never a confirmation
        "may_confirm": closed,
        "needs_approval": True,
    }


def _about(reading: Reading, p: Protocol) -> bool:
    """Whether the result is one the hypothesis is about: with nested sets of columns, those of
    the largest set; otherwise every comparison."""
    sets = [c.id for c in p.matrix if c.columns]
    return not sets or reading.key.rsplit("/", 1)[-1].split("-")[0] == sets[-1]


def answers(
    protocols: dict[str, Protocol],
    members: dict[str, str],
    readings: list[Reading],
    values: dict[str, list[float]],
    no_number: dict[tuple[str, str], str] | None = None,
) -> list[dict[str, Any]]:
    """One answer per hypothesis (``members``: the hypothesis of each design): from the sealed
    rows when they were scored, else a lead from the development rows. ``values``: the differences
    by fold or period behind each result, by its key. ``no_number``: why a run gave none, by
    design and part: a final check that gave none is said beside the first look that answers in
    its place."""
    out, no_number = [], no_number or {}
    for design, p in protocols.items():
        mine = [r for r in readings if r.design == design]
        sealed = [r for r in mine if r.part == "sealed"]
        used = [r for r in sealed or mine if _about(r, p)]
        kinds = [kind_of(r, p) for r in used]
        kind = together(kinds, every=any(c.columns for c in p.matrix))
        open_ = [r for r, k in zip(used, kinds, strict=True) if k == "inconclusive"]
        why = causes(open_[0], p, values.get(open_[0].key, [])) if open_ else []
        if kind == "inconclusive" and not open_:
            why = [{"code": "comparisons_disagree"}]
        out.append(
            {
                "member": members[design],
                "design": design,
                "answer": kind,
                "level": next((r.level for r in used), None),
                "part": used[0].part if used else None,
                "results": [
                    {"key": r.key, "answer": k, **_numbers(r, p)}
                    for r, k in zip(used, kinds, strict=True)
                ],
                "size_that_matters": p.analysis.rule.sesoi,
                "conditions": list(dict.fromkeys(c for r in used for c in r.conditions)),
                "reasons": list(dict.fromkeys(c for r in used for c in r.reasons)),
                "causes": why if kind == "inconclusive" else [],
                "why_no_result": next(
                    (r.why_no_conclusion for r in used if not r.decision),
                    no_number.get((design, "development")),
                )
                if kind == "not_answerable"
                else None,
                "round_two": round_two(open_[0], p, why)
                if kind == "inconclusive" and open_
                else None,
                "no_final_check": None if sealed else no_number.get((design, "sealed")),
            }
        )
    return out
