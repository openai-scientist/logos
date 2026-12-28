"""What a study answers, in one of five ways, from the rule it locked.

The rule concludes on each comparison (``decide``); a reader asks one thing: was the hypothesis
right? ``answers`` gives one answer per hypothesis, by code, never by an agent:

- ``yes``: what it predicted holds, by at least the size that matters;
- ``more_unclear_size``: the side it predicted, but the size that matters is neither reached nor
  ruled out (or no such size was given);
- ``no``: the data rule out what it predicted;
- ``inconclusive``: the interval still holds both; with the causes its numbers show, and a draft
  of a second round that runs only if the researcher approves it;
- ``not_answerable``: no result came out, with why.

An answer keeps its level beside it: a lead is a lead whatever it says. Everything is codes and
numbers; the words belong to who shows them."""

from __future__ import annotations

import math
from typing import Any

from logos_design.diagnosis import detectable
from logos_design.model import Protocol
from logos_design.reading import predicts
from logos_design.standard import ALPHA, standard_of

from logos_execution.decide import Decision, Kind, answer_of
from logos_execution.evidence import Evidence
from logos_execution.family import Reading
from logos_execution.label import size_unconfirmed
from logos_execution.sensitivity import spread_of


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
    """The numbers a result answers with."""
    d = reading.decision
    if d is None:
        return {}
    out = {"estimate": d.estimate, "low": d.interval[0], "high": d.interval[1]}
    if d.alpha != ALPHA:
        out["alpha"] = d.alpha
    if wide := widened(d):
        out["together"] = wide
    # wholly on the side the hypothesis did not predict, however small
    side, up = predicts(p.question, p.analysis.rule), p.analysis.rule.higher_is_better
    low, high = d.interval_together or d.interval
    if side in ("better", "worse") and (high < 0 if (side == "better") == up else low > 0):
        out["opposite"] = True
    return out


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


def causes(reading: Reading, p: Protocol, evidence: Evidence | None) -> list[dict[str, Any]]:
    """Why a result settles nothing, as far as its own numbers show it."""
    d, sesoi = reading.decision, p.analysis.rule.sesoi
    if d is None:
        return []
    found: list[dict[str, Any]] = []
    se = evidence and spread_of(evidence)
    # the largest standard error that still finds that size as often as the plan's standard asks
    needed = sesoi and se and sesoi / detectable(
        1.0, d.alpha, standard_of(p).power_target, evidence.df)  # fmt: skip
    if needed and se > needed:
        found.append(
            {
                "code": "too_imprecise",
                "half_width": (d.interval[1] - d.interval[0]) / 2,
                "se": se,
                "df": evidence.df,
                "size_that_matters": sesoi,
                # rows scale the variance (the degrees of freedom held: a little generous)
                "times_more_data": math.ceil((se / needed) ** 2),
            }
        )
    if any(d.p[k] < d.alpha <= d.p_adjusted.get(k, 0) for k in d.p):
        found.append({"code": "adjusted_for_many_tests", "read_with": len(d.read_with) + 1})
    return found


def round_two(reading: Reading, p: Protocol, rows_opened: bool) -> dict[str, Any]:
    """The draft of a second round for a result that settled nothing: what stays as locked, and on
    which rows it may conclude. What to change is the assistant's to propose, with its reasons. It
    starts nothing."""
    sealed = p.data.sealed
    closed = reading.part != "sealed" and sealed is not None and not rows_opened
    return {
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
    evidence: dict[str, Evidence],
    no_number: dict[tuple[str, str], str] | None = None,
    *,
    rows_opened: bool,
) -> list[dict[str, Any]]:
    """One answer per hypothesis (``members``: the hypothesis of each design): from the sealed
    rows when they were scored, else a lead from the development rows. ``evidence``: what each
    result was read from, by its key. ``no_number``: why a run gave none, by
    design and part: a final check that gave none is said beside the first look that answers in
    its place. ``rows_opened``: whether anybody in the project read the sealed rows by now."""
    out, no_number = [], no_number or {}
    for design, p in protocols.items():
        mine = [r for r in readings if r.design == design]
        sealed = [r for r in mine if r.part == "sealed"]
        used = [r for r in sealed or mine if _about(r, p)]
        kinds = [kind_of(r, p) for r in used]
        kind = together(kinds, every=any(c.columns for c in p.matrix))
        open_ = [r for r, k in zip(used, kinds, strict=True) if k == "inconclusive"]
        why = causes(open_[0], p, evidence.get(open_[0].key)) if open_ else []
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
                "size_unconfirmed": size_unconfirmed(p),
                "conditions": list(dict.fromkeys(c for r in used for c in r.conditions)),
                "reasons": list(dict.fromkeys(c for r in used for c in r.reasons)),
                "causes": why if kind == "inconclusive" else [],
                "why_no_result": next(
                    (r.why_no_conclusion for r in used if not r.decision),
                    no_number.get((design, "development")),
                )
                if kind == "not_answerable"
                else None,
                "round_two": round_two(open_[0], p, rows_opened)
                if kind == "inconclusive" and open_
                else None,
                "no_final_check": None if sealed else no_number.get((design, "sealed")),
            }
        )
    return out
