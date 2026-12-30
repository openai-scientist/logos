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

The answer is the main comparison's. ``otherwise`` holds the locked comparisons beside it that
answer otherwise when the same rule reads them.

An answer keeps its level beside it: a lead is a lead whatever it says. Everything is codes and
numbers; the words belong to who shows them."""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

from logos_design.diagnosis import detectable
from logos_design.model import Protocol, RowFilter
from logos_design.own import PREFIX
from logos_design.reading import predicts
from logos_design.standard import ALPHA, standard_of

from logos_execution.decide import COMPARISON, OPEN, Decision, Kind, answer_of, asked_of, read_as
from logos_execution.evidence import Evidence
from logos_execution.family import Reading
from logos_execution.forks import STRAIGHT, ForkReading, agrees, variants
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


def _found(d: Decision, p: Protocol) -> str:
    """The row of the rule a result falls in, by its side: "higher" or "lower" of two groups,
    "better" or "worse" of two models."""
    row, rule = read_as(d, p), p.analysis.rule
    if rule.groups:
        up, down = ("higher", "lower") if rule.higher_is_better else ("lower", "higher")
        row = row.replace("better", up).replace("worse", down)
    return row.removesuffix("_size_unclear") if rule.sesoi is None else row


def _differs(main: str, found: str, more: bool) -> bool:
    """Whether what a check found is another answer than the main one's. One that settles nothing
    shows less and says nothing else, nor does one on the same side; but where the check holds
    ``more`` equal, a claim it no longer shows rests on what the main one leaves out."""
    side = main.partition("_")[0]
    same = found == main or found.partition("_")[0] == side in ("higher", "lower", "better",
                                                                "worse")  # fmt: skip
    if more and main not in OPEN:
        return not same or main == f"{side}_meaningful" != found
    return not same and found not in OPEN


def otherwise(r: Reading, p: Protocol, forks: list[ForkReading]) -> list[dict[str, Any]]:
    """The locked comparisons beside this result that answer otherwise by the same rule, with what
    the plan says each changed: ``leaves_out`` and ``holds_too``, columns held equal by one of the
    two only, and ``rows``, those it is read on. A method of the study's own does not say what it
    changed, and the parts of a relation that bends are said by the bend: both are in the list of
    checks alone."""
    if r.decision is None or p.analysis.rule.template not in COMPARISON:
        return []
    main, out = _found(r.decision, p), []
    run, groups = {v.id: v for v in variants(p)}, p.question_type == "compare_groups"
    for f in forks:
        v = run.get(f.fork)
        if v is None or f.decision is None or f"{f.design}/{f.part}/{f.key}" != r.key:
            continue
        found, more = _found(f.decision, p), list(v.adjust) if groups else []
        if f.fork == STRAIGHT or f.fork.startswith(PREFIX) or not (
            agrees(f.fork, f.holds) is False and _differs(main, found, bool(more))
        ):  # fmt: skip
            continue
        out.append({
            "result": r.key, "label": r.item, "main_found": main, "analysis": f.fork,
            "name": v.name, "leaves_out": list(v.drop) if groups else [], "holds_too": more,
            "rows": RowFilter.model_validate(v.restrict).said() if v.restrict else None,
            "estimate": f.decision.estimate, "found": found,
            "share": bool(p.estimand and p.estimand.measure == "risk_difference"),
        })  # fmt: skip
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


def causes(
    reading: Reading, p: Protocol, evidence: Evidence | None, open_rows: Evidence | None = None
) -> list[dict[str, Any]]:
    """Why a result settles nothing, as far as its own numbers show it. ``open_rows``: what the
    same result was read from on the development rows, for one on the rows kept aside."""
    d, sesoi = reading.decision, p.analysis.rule.sesoi
    if d is None:
        return []
    found: list[dict[str, Any]] = []
    se = evidence and spread_of(evidence)
    # the largest standard error that still finds that size as often as the plan's standard asks
    needed = sesoi and se and sesoi / detectable(
        1.0, d.alpha, standard_of(p).power_target, evidence.df)  # fmt: skip
    if needed and se > needed:
        before = open_rows and spread_of(open_rows)
        found.append(
            {
                "code": "too_imprecise",
                "half_width": (d.interval[1] - d.interval[0]) / 2,
                "se": se,
                "df": evidence.df,
                "size_that_matters": sesoi,
                # rows scale the variance (the degrees of freedom held: a little generous)
                "times_more_data": math.ceil((se / needed) ** 2),
                # how many times as far one opened row lies out: far from 1, a value may be wrong
                **({"spread_beside_open_rows":
                    se * math.sqrt(evidence.n) / (before * math.sqrt(open_rows.n))}
                   if before else {}),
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
    forks: Iterable[ForkReading] = (),
) -> list[dict[str, Any]]:
    """One answer per hypothesis (``members``: the hypothesis of each design): from the sealed
    rows when they were scored, else a lead from the development rows. ``evidence``: what each
    result was read from, by its key. ``no_number``: why a run gave none, by
    design and part: a final check that gave none is said beside the first look that answers in
    its place. ``rows_opened``: whether anybody in the project read the sealed rows by now.
    ``forks``: the analyses locked beside the main ones, as read."""
    out, no_number, forks = [], no_number or {}, list(forks)
    for design, p in protocols.items():
        mine = [r for r in readings if r.design == design]
        sealed = [r for r in mine if r.part == "sealed"]
        used = [r for r in sealed or mine if _about(r, p)]
        kinds = [kind_of(r, p) for r in used]
        every = any(c.columns for c in p.matrix)
        kind = together(kinds, every=every)
        asked = [k for r in used if (k := asked_of(r.decision, p))]
        open_ = [r for r, k in zip(used, kinds, strict=True) if k == "inconclusive"]
        why = []
        if open_:
            key = open_[0].key
            looked = f"{design}/development/{key.removeprefix(f'{design}/sealed/')}"
            why = causes(open_[0], p, evidence.get(key),
                         evidence.get(looked) if open_[0].part == "sealed" else None)  # fmt: skip
        if kind == "inconclusive" and not open_:
            why = [{"code": "comparisons_disagree"}]
        out.append(
            {
                "member": members[design],
                "design": design,
                "answer": kind,
                "asked": together(asked, every=every) if asked else None,
                "level": next((r.level for r in used), None),
                "part": used[0].part if used else None,
                "results": [
                    {"key": r.key, "answer": k, **_numbers(r, p)}
                    for r, k in zip(used, kinds, strict=True)
                ],
                "otherwise": [x for r in used for x in otherwise(r, p, forks)],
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
