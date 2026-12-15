"""The rule written before any result, applied to the result by its tests.

A comparison rule of the standard (``logos_design.rules``) reads the 95% interval of the
difference against zero and the smallest difference that matters. Each condition is a test
(Lakens, Scheel & Isager 2018): beyond zero on the better side, beyond the smallest difference,
within it (two one-sided tests), beyond zero on the worse side. Each p-value is written on the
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

from collections.abc import Iterable
from typing import Literal

from logos_design.model import Rule
from logos_design.rules import TEXTS, Conclusion, apply
from pydantic import BaseModel, ConfigDict

from logos_execution.evidence import Evidence

Adjustment = Literal["holm", "benjamini_hochberg", "bonferroni", "none"]
COMPARISON = ("comparison_sign_only", "comparison_min_effect_equivalence")
#: the conditions of a comparison rule, in the order the rule reads them
ORDER: tuple[tuple[str, Conclusion], ...] = (
    ("beyond_margin", "better_meaningful"),
    ("within_margin", "equivalent"),
    ("better", "better_size_unclear"),
    ("worse", "worse"),
)


class _M(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Claimed(_M):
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


class Decision(_M):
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
    #: the other results adjusted with this one
    read_with: list[str] = []
    why_not_tested: str | None = None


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
    running = 1.0
    for i in range(m - 1, -1, -1):
        k = keys[i]
        running = min(running, p[k] * m / (i + 1))
        out[k] = min(1.0, running)
    return out


def _sets(
    tests: list[Claimed],
    within: dict[str, Adjustment],
    family: Literal["holm", "all", "separate"] | None,
    level: str,
) -> list[tuple[list[Claimed], Adjustment]]:
    """The groups of comparisons read together, each with its adjustment."""
    compared = [t for t in tests if t.rule.template in COMPARISON and t.evidence.tested]
    shared = [t for t in compared if t.primary and t.tested]
    if level == "confirmation" and family == "holm" and len({t.design for t in shared}) > 1:
        rest = [t for t in compared if t not in shared]
        return [(shared, "holm"), *_by_design(rest, within)]
    return _by_design(compared, within)


def _by_design(tests: Iterable[Claimed], within: dict[str, Adjustment]):
    groups: dict[str, list[Claimed]] = {}
    for t in tests:
        groups.setdefault(t.design, []).append(t)
    return [(g, within.get(d, "none") if len(g) > 1 else "none") for d, g in groups.items()]


def decide(
    tests: list[Claimed],
    *,
    within: dict[str, Adjustment],
    family: Literal["holm", "all", "separate"] | None,
    level: str,
    alpha: float = 0.05,
) -> list[Decision]:
    """The conclusion of every result, each kind of test adjusted within its group."""
    decisions: dict[str, Decision] = {}
    for group, method in _sets(tests, within, family, level):
        raw = {t.key: behind(t.rule, t.evidence) for t in group}
        adjusted: dict[str, dict[str, float]] = {t.key: {} for t in group}
        for name in {n for p in raw.values() for n in p}:
            done = adjust({k: p[name] for k, p in raw.items() if name in p}, method)
            for k, v in done.items():
                adjusted[k][name] = v
        for t in group:
            conclusion = conclude(adjusted[t.key], alpha)
            decisions[t.key] = Decision(
                key=t.key,
                conclusion=conclusion,
                text=TEXTS[conclusion],
                interval=t.evidence.interval(1 - alpha),
                estimate=t.evidence.estimate,
                p=raw[t.key],
                p_adjusted=adjusted[t.key],
                alpha=alpha,
                adjusted_by=method,
                read_with=(
                    sorted(x.key for x in group if x.key != t.key) if method != "none" else []
                ),
            )
    for t in tests:
        if t.key in decisions:
            continue
        low, high = t.evidence.interval(1 - alpha)
        if t.rule.template == "stability":
            # the mean stability over the resamples is read against the threshold (Hennig 2007)
            conclusion = apply(t.rule, t.evidence.estimate, t.evidence.estimate)
            decisions[t.key] = Decision(
                key=t.key, conclusion=conclusion, text=TEXTS[conclusion], interval=(low, high),
                estimate=t.evidence.estimate, alpha=alpha,
            )  # fmt: skip
            continue
        if not t.evidence.tested:
            decisions[t.key] = Decision(
                key=t.key, conclusion=None, text="The spread over the origins, not a test",
                interval=(low, high), estimate=t.evidence.estimate, alpha=alpha,
                why_not_tested="A few time origins are read by their spread; the confirmation "
                "on the sealed rows decides (the standard's spread_over_origins).",
            )  # fmt: skip
            continue
        conclusion = apply(t.rule, low, high)
        decisions[t.key] = Decision(
            key=t.key, conclusion=conclusion, text=TEXTS[conclusion], interval=(low, high),
            estimate=t.evidence.estimate, alpha=alpha,
        )  # fmt: skip
    return [decisions[t.key] for t in tests]
