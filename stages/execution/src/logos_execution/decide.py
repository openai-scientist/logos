"""The rule written before any result, applied to the result by its tests.

A comparison rule of the standard (``logos_design.rules``) reads the 95% interval of the
difference against zero and the smallest difference that matters. Each condition is a test
(Lakens, Scheel & Isager 2018): beyond zero on the better side, beyond the smallest difference,
within it (two one-sided tests), beyond zero on the worse side; and beyond the smallest
difference on that side, which only the answer to a hypothesis reads. Each p-value is written on the
two-sided scale (twice the one-sided one), so with no adjustment a test passes at 0.05 exactly
when the 95% interval meets its condition, and the conclusion is the one ``rules.apply`` reads
from the interval.

When several tests are read together their p-values are adjusted, each kind of test on its own
(the standard's family part: "Execution compares each test behind this rule ... by its
Holm-adjusted p-value"):

- at confirmation, a family read by Holm puts every comparison of its primary hypotheses in one
  set (Holm 1979), so the chance of any false claim in the family stays at the level asked;
- otherwise each design adjusts its own comparisons by the multiplicity it locked (Holm,
  Benjamini & Hochberg 1995, or Bonferroni); at exploration no level is shared across the
  family, and a result is a lead (Bender & Lange 2001).

A description (precision), a clustering (stability) and a screen are read from their interval or
value directly: they test nothing against a margin."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Literal

from logos_data.fdr import benjamini_hochberg
from logos_design.model import Protocol, Rule, _none
from logos_design.reading import predicts, says
from logos_design.rules import Conclusion, apply, text_of
from logos_design.standard import ALPHA
from pydantic import BaseModel, ConfigDict, Field

from logos_execution.evidence import Evidence

Adjustment = Literal["holm", "benjamini_hochberg", "bonferroni", "none"]
COMPARISON = ("comparison_sign_only", "comparison_min_effect_equivalence")
#: what a comparison that settles nothing found (``read_as``)
OPEN = ("inconclusive", "one_side_open")
#: the conditions of a comparison rule, in the order the rule reads them
ORDER: tuple[tuple[str, Conclusion], ...] = (
    ("beyond_margin", "better_meaningful"),
    ("within_margin", "equivalent"),
    ("better", "better_size_unclear"),
    ("worse", "worse"),
)


#: the test the answer to "lower" and to "no difference" reads; no conclusion of the rule
BEYOND_WORSE = "beyond_margin_worse"


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Claimed(_Frozen):
    """One result to read: ``key`` names it (the design and the comparison), ``design`` the
    design it belongs to, ``member`` the hypothesis; ``primary`` and ``tested``: whether it is a
    primary hypothesis the family tests (not an exploratory claim)."""

    key: str
    design: str
    member: str
    rule: Rule
    evidence: Evidence
    primary: bool = True
    tested: bool = True


class Decision(_Frozen):
    key: str
    conclusion: Conclusion | None
    text: str
    interval: tuple[float, float]
    estimate: float
    #: the p-value of each test before and after the adjustment (two-sided scale)
    p: dict[str, float] = {}
    p_adjusted: dict[str, float] = {}
    alpha: float
    adjusted_by: Adjustment = "none"
    #: the other results adjusted with this one, and those of the locked family that never came
    read_with: list[str] = []
    #: read with others, the interval widened for all of them (Bonferroni): what a claim on the
    #: size that matters is read on, since the tests above are of zero and of both sides
    interval_together: tuple[float, float] | None = Field(default=None, exclude_if=_none)
    why_not_tested: str | None = None


Kind = Literal["yes", "more_unclear_size", "no", "inconclusive", "not_answerable"]


#: the answer, by what a row of the plan's readings says of the hypothesis (``reading.says``)
ANSWER: dict[str, Kind] = {
    "fits": "yes", "fits_side": "more_unclear_size", "against": "no", "not_settled": "inconclusive",
}  # fmt: skip


def _beyond_worse(d: Decision, rule: Rule) -> bool:
    """Whether the difference lies beyond the size that matters on the worse side, by a test
    adjusted with the others as the one on the better side is."""
    if rule.sesoi is None:
        return False
    if BEYOND_WORSE in d.p_adjusted:
        return d.p_adjusted[BEYOND_WORSE] < d.alpha
    low, high = d.interval_together or d.interval  # a decision kept before it had this test
    return (high if rule.higher_is_better else -low) < -rule.sesoi


def read_as(d: Decision, p: Protocol) -> str:
    """The row of the plan's readings a decision falls in: its conclusion, but for a hypothesis
    read on the size that matters where the conclusion does not say on which side of it."""
    side, rule = predicts(p.question, p.analysis.rule), p.analysis.rule
    if side.startswith("short") and rule.sesoi is not None:
        # "less than the size that matters" is read on that size, not on zero: +4 [-46; 54]
        # against 250 holds, and [-300; 100] too, which the rule calls inconclusive
        low, high = d.interval_together or d.interval
        if (p.question.hypothesis or {}).get("direction") == "above_minus_size":
            low, high = -high, -low
        return (
            "one_side_fits" if high < rule.sesoi
            else "one_side_against" if low > rule.sesoi else "one_side_open"
        )  # fmt: skip
    if d.conclusion == "worse" and _beyond_worse(d, rule):
        return "worse_meaningful"
    return str(d.conclusion)


def answer_of(d: Decision | None, p: Protocol) -> Kind:
    """One decision against what its hypothesis predicted."""
    if d is None or d.conclusion is None:
        return "not_answerable"
    rule = p.analysis.rule
    if rule.template not in COMPARISON:  # a description tests no hypothesis: is it what was asked?
        aims: dict[str, Kind] = {"precise_enough": "yes", "stable": "yes", "not_stable": "no"}
        return aims.get(d.conclusion, "inconclusive")
    if rule.sesoi is None and predicts(p.question, rule).startswith("short"):
        return "not_answerable"  # no size was given to be short of
    return ANSWER[says(p.question, rule, read_as(d, p))]


#: a hypothesis that says the difference is missing or too small, and the one that says it is there
ITS_CONTRARY = {
    "below_size": "increase", "above_minus_size": "decrease", "no_difference": "differ",
}  # fmt: skip


def asked_of(d: Decision | None, p: Protocol) -> Kind | None:
    """One decision against what the person asks: is the difference there, and big enough to matter?
    Not what its hypothesis predicted: one that says "less than the size" and holds is the person's
    no (1229-014036-7df9 told them to pay for what the result spoke against). None for a
    description, which finds no difference."""
    if p.analysis.rule.template not in COMPARISON:
        return None
    answer = answer_of(d, p)
    given = p.question.hypothesis or {}
    if (contrary := ITS_CONTRARY.get(given.get("direction") or "")) is None:
        return answer
    if answer == "yes":
        return "no"
    asks = p.question.model_copy(update={"hypothesis": {**given, "direction": contrary}})
    return answer_of(d, p.model_copy(update={"question": asks}))


def behind(rule: Rule, evidence: Evidence) -> dict[str, float]:
    """The p-value of each test behind a comparison rule, on the two-sided scale."""
    if rule.template not in COMPARISON:
        raise ValueError(f"the rule {rule.template!r} is not a comparison")
    ev = evidence if rule.higher_is_better else evidence.flipped()
    two = lambda p: min(1.0, 2 * p)  # noqa: E731 - the two-sided scale, said once
    found = {"better": two(ev.p_above(0.0)), "worse": two(ev.p_below(0.0))}
    if rule.template == "comparison_min_effect_equivalence":
        assert rule.sesoi is not None
        s = rule.sesoi
        found["beyond_margin"] = two(ev.p_above(s))
        found[BEYOND_WORSE] = two(ev.p_below(-s))
        found["within_margin"] = max(two(ev.p_above(-s)), two(ev.p_below(s)))
    return found


def conclude(p: dict[str, float], alpha: float) -> Conclusion:
    """The first condition of the rule whose test passes; inconclusive when none does."""
    for test, conclusion in ORDER:
        if test in p and p[test] < alpha:
            return conclusion
    return "inconclusive"


def adjust(p: dict[str, float], method: Adjustment) -> dict[str, float]:
    """Adjusted p-values: Holm's step-down (Holm 1979), Benjamini & Hochberg's step-up (1995),
    Bonferroni; each capped at 1 and kept in the order of the raw ones."""
    keys = sorted(p, key=lambda k: p[k])
    m = len(keys)
    if method == "none" or m <= 1:
        return dict(p)
    if method == "bonferroni":
        return {k: min(1.0, p[k] * m) for k in p}
    out: dict[str, float] = {}
    if method == "holm":
        running = 0.0
        for i, k in enumerate(keys):
            running = max(running, min(1.0, (m - i) * p[k]))
            out[k] = running
        return out
    return dict(zip(keys, benjamini_hochberg([p[k] for k in keys]), strict=True))


def _sets(
    tests: list[Claimed],
    within: dict[str, Adjustment],
    family: Literal["holm", "all", "separate"] | None,
    level: str,
    absent: Sequence[str],
) -> list[tuple[list[Claimed], Adjustment, Sequence[str]]]:
    """The groups of comparisons read together, each with its adjustment and what it still counts
    though no result came (``absent``)."""
    compared = [t for t in tests if t.rule.template in COMPARISON and t.evidence.tested]
    shared = [t for t in compared if t.primary and t.tested]
    others = {t.design for t in shared} | {*absent}
    if level == "confirmation" and family == "holm" and shared and len(others) > 1:
        rest = [t for t in compared if t not in shared]
        return [(shared, "holm", absent), *_by_design(rest, within)]
    return _by_design(compared, within)


def _by_design(tests: Iterable[Claimed], within: dict[str, Adjustment]):
    groups: dict[str, list[Claimed]] = {}
    for t in tests:
        groups.setdefault(t.design, []).append(t)
    return [(g, within.get(d, "none") if len(g) > 1 else "none", ()) for d, g in groups.items()]


def decide(
    tests: list[Claimed],
    *,
    within: dict[str, Adjustment],
    family: Literal["holm", "all", "separate"] | None,
    level: str,
    alpha: float = ALPHA,
    absent: Sequence[str] = (),
) -> list[Decision]:
    """The conclusion of every result, each kind of test adjusted within its group. ``absent``: the
    tests of the locked family with no usable result, which Holm counts as not passed (p = 1)."""
    decisions: dict[str, Decision] = {}
    for group, method, lost in _sets(tests, within, family, level, absent):
        raw = {t.key: behind(t.rule, t.evidence) for t in group}
        adjusted: dict[str, dict[str, float]] = {t.key: {} for t in group}
        for name in {n for p in raw.values() for n in p}:
            here = {k: p[name] for k, p in raw.items() if name in p}
            done = adjust(here | dict.fromkeys(lost, 1.0), method)
            for k in here:
                adjusted[k][name] = done[k]
        for t in group:
            conclusion = conclude(adjusted[t.key], alpha)
            decisions[t.key] = Decision(
                key=t.key,
                conclusion=conclusion,
                text=text_of(t.rule, conclusion),
                interval=t.evidence.interval(1 - alpha),
                estimate=t.evidence.estimate,
                p=raw[t.key],
                p_adjusted=adjusted[t.key],
                alpha=alpha,
                adjusted_by=method,
                read_with=(
                    sorted([*(x.key for x in group if x.key != t.key), *lost])
                    if method != "none" else []
                ),
                interval_together=None if method == "none"
                else t.evidence.interval(1 - alpha / (len(group) + len(lost))),
            )
    for t in tests:
        if t.key in decisions:
            continue
        low, high = t.evidence.interval(1 - alpha)
        if t.rule.template == "stability":
            # the mean stability over the resamples is read against the threshold (Hennig 2007)
            conclusion = apply(t.rule, t.evidence.estimate, t.evidence.estimate)
            decisions[t.key] = Decision(
                key=t.key, conclusion=conclusion, text=text_of(t.rule, conclusion),
                interval=(low, high),
                estimate=t.evidence.estimate, alpha=alpha,
            )  # fmt: skip
            continue
        conclusion = apply(t.rule, low, high)
        decisions[t.key] = Decision(
            key=t.key, conclusion=conclusion, text=text_of(t.rule, conclusion),
            interval=(low, high),
            estimate=t.evidence.estimate, alpha=alpha,
        )  # fmt: skip
    return [decisions[t.key] for t in tests]
