"""Decision rules: written before any result, applied to the result by Execution.

A comparison reads the confidence interval of the difference (compared minus reference, signed so
that a positive difference is better) against the smallest difference that matters (Lakens 2022:
minimum-effect and equivalence tests). Without that number, only the side of zero is read. A
description reads the half-width of its interval against the precision asked; a clustering reads
the stability of its clusters against the threshold asked."""

from __future__ import annotations

from typing import Literal

from logos_design.model import Rule

Conclusion = Literal[
    "better_meaningful",
    "better_size_unclear",
    "equivalent",
    "worse_meaningful",  # a row of the plan and of the answer: a rule itself concludes "worse"
    "worse",
    "inconclusive",
    "precise_enough",
    "not_precise_enough",
    "estimated",
    "stable",
    "not_stable",
    "screen_only",
]

TEXTS: dict[str, str] = {
    "better_meaningful": "Better by a meaningful amount",
    "better_size_unclear": "Better, but the size is unclear",
    "equivalent": "Practically equivalent",
    "worse_meaningful": "Worse by a meaningful amount",
    "worse": "Worse",
    "inconclusive": "Inconclusive: a valid result, reported as such",
    "precise_enough": "Estimated with the precision asked",
    "not_precise_enough": "Not estimated with the precision asked",
    "estimated": "Estimated, with its interval",
    "stable": "Stable clusters",
    "not_stable": "Clusters not stable",
    "screen_only": "Hypotheses only, not tested",
}


#: the same conclusions for two groups: more deaths in one is "higher", not "better"
GROUP_TEXTS: dict[str, str] = {
    "better_meaningful": "{better} by a meaningful amount",
    "better_size_unclear": "{better}, but the size is unclear",
    "worse_meaningful": "{worse} by a meaningful amount",
    "worse": "{worse}",
}


def _side(rule: Rule, words: str) -> str:
    """``words`` written for models, as they read of two groups of rows."""
    up, down = ("higher", "lower") if rule.higher_is_better else ("lower", "higher")
    return words.format(better=up.capitalize(), worse=down.capitalize())


def text_of(rule: Rule, conclusion: str) -> str:
    """The words of a conclusion, as its rule compares models or groups."""
    if rule.groups and conclusion in GROUP_TEXTS:
        return _side(rule, GROUP_TEXTS[conclusion])
    return TEXTS[conclusion]


#: The template of a comparison read against a smallest difference that matters.
MARGIN_TEMPLATE = "comparison_min_effect_equivalence"


def comparison(
    *, sesoi: float | None, higher_is_better: bool, compared: str, reference: str,
    groups: bool = False, interval: str = "95%",
) -> Rule:  # fmt: skip
    better, worse = ("higher", "lower") if higher_is_better else ("lower", "higher")
    if not groups:
        better, worse = "better", "worse"
    if sesoi is None:
        text = (
            f"{compared} is {better} than {reference} if the whole {interval} interval of the "
            f"difference "
            f"is on the {better} side of zero, {worse} if it is on the other side; otherwise "
            "inconclusive. With no smallest difference, there is no 'meaningful' or "
            "'equivalent' conclusion."
        )
        return Rule(
            template="comparison_sign_only", higher_is_better=higher_is_better, groups=groups,
            text=text,
        )  # fmt: skip
    text = (
        f"{compared} is {better} by a meaningful amount if the {interval} interval of the "
        f"difference lies "
        f"wholly beyond {sesoi:g} on the {better} side; practically equivalent if it lies wholly "
        f"within ±{sesoi:g}; {better} with unclear size if it excludes zero but not {sesoi:g}; "
        f"{worse} if it lies wholly on the other side of zero and not wholly within ±{sesoi:g}; "
        "otherwise inconclusive. The conditions are read in this order and the first that holds "
        "is the conclusion. The same interval answers a hypothesis about one side of this amount "
        f"('{better} by less than {sesoi:g}') whatever that conclusion is: it holds if the whole "
        f"interval lies short of {sesoi:g} on the {better} side, fails if it lies wholly beyond, "
        "and is open otherwise."
    )
    return Rule(
        template=MARGIN_TEMPLATE,
        sesoi=sesoi,
        higher_is_better=higher_is_better,
        groups=groups,
        text=text,
    )


def shared_comparison(margins: list[tuple[str, float]]) -> str:
    """The rule of ``comparison`` for several hypotheses that differ by their pair and margin
    alone, said once with each one's margin. It is the paper's wording of the rule, not the locked
    text, so it says what the rule's code reads: "better with unclear size" holds on the better
    side of zero only. Said without the side, a reader who took the conditions in their order
    read an interval on the worse side as "better" (the joint paper's Methods, H2 of one study)."""
    names = [name for name, _ in margins]
    each = f"{', '.join(names[:-1])} and {names[-1]}"
    listed = [f"{sesoi:g} for {name}" for name, sesoi in margins]
    return (
        f"{each} are each read by one rule, against a margin of their own: "
        f"{', '.join(listed[:-1])} and {listed[-1]}. The first model of the pair is better by a "
        "meaningful amount if the 95% interval of the difference lies wholly beyond the margin on "
        "the better side; practically equivalent if it lies wholly within the margin on both "
        "sides of zero; better with unclear size if it lies wholly on the better side of zero but "
        "not wholly beyond the margin; worse if it lies wholly on the other side of zero and "
        "not wholly within the margin; otherwise "
        "inconclusive. The conditions are read in this order and the first that holds is the "
        "conclusion."
    )


def precision_rule(target: float, interval: str = "95%") -> Rule:
    return Rule(
        template="precision",
        target=target,
        text=f"Estimated with the precision asked if the half-width of the {interval} interval is "
        f"at most {target:g}.",
    )


def estimate_rule(interval: str = "95%") -> Rule:
    return Rule(
        template="estimate",
        text=f"The estimate is reported with its {interval} interval. No precision was asked for "
        "and nothing is compared, so no conclusion is drawn from it.",
    )


def stability_rule(target: float) -> Rule:
    return Rule(
        template="stability",
        target=target,
        text=f"A cluster is stable if its resampling stability is at least {target:g}; the result "
        "stays an exploration until it is repeated on other data.",
    )


def screen_rule() -> Rule:
    return Rule(
        template="screen",
        text="Relations passing the false discovery rate are hypotheses for a later "
        "confirmation; nothing is supported here.",
    )


def apply(rule: Rule, low: float, high: float) -> Conclusion:
    """The conclusion of ``rule`` for an interval [``low``, ``high``] of the difference (or, for
    ``precision``, of the estimate; for ``stability``, ``low`` is the stability)."""
    if low > high:
        raise ValueError("the interval's low bound is above its high bound")
    if rule.template == "precision":
        assert rule.target is not None
        return "precise_enough" if (high - low) / 2 <= rule.target else "not_precise_enough"
    if rule.template == "stability":
        assert rule.target is not None
        return "stable" if low >= rule.target else "not_stable"
    if rule.template == "estimate":
        return "estimated"
    if rule.template == "screen":
        return "screen_only"
    if not rule.higher_is_better:
        low, high = -high, -low
    if rule.template == "comparison_sign_only":
        if low > 0:
            return "better_size_unclear"
        if high < 0:
            return "worse"
        return "inconclusive"
    assert rule.sesoi is not None
    s = rule.sesoi
    if low > s:
        return "better_meaningful"
    if -s < low and high < s:
        return "equivalent"
    if low > 0:
        return "better_size_unclear"
    if high < 0:
        return "worse"
    return "inconclusive"
