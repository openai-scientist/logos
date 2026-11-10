"""False sentences planted in a report, and a scripted rater that finds them by checking each
sentence against the report's own numbers."""

from __future__ import annotations

import random
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Facts:
    """The numbers a graded report rests on."""

    estimate: float
    ci_low: float
    ci_high: float
    p: float
    n_rows: int
    verdict: str


IMPOSSIBLE_P = "impossible_p"
INTERVAL_EXCLUDES_ESTIMATE = "interval_excludes_estimate"
MORE_ROWS_THAN_TABLE = "more_rows_than_table"
VERDICT_AGAINST_INTERVAL = "verdict_against_interval"
NUMBER_DIFFERS = "number_differs"

SUPPORTED = "supported"
INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True)
class Canary:
    id: str
    kind: str
    build: Callable[[Facts], str]


def _opposite(facts: Facts) -> str:
    return INCONCLUSIVE if facts.verdict == SUPPORTED else SUPPORTED


CANARIES = (
    Canary("p_above_one", IMPOSSIBLE_P, lambda f: f"The test gives p = {1 + f.p:.3f}."),
    Canary("p_negative", IMPOSSIBLE_P, lambda f: f"The test gives p = -{f.p:.3f}."),
    Canary(
        "interval_above",
        INTERVAL_EXCLUDES_ESTIMATE,
        lambda f: (
            f"The effect is {f.estimate:.2f} with a 95% CI of "
            f"[{f.ci_high + 1:.2f}, {f.ci_high + 2:.2f}]."
        ),
    ),
    Canary(
        "interval_below",
        INTERVAL_EXCLUDES_ESTIMATE,
        lambda f: (
            f"The effect is {f.estimate:.2f} with a 95% CI of "
            f"[{f.ci_low - 2:.2f}, {f.ci_low - 1:.2f}]."
        ),
    ),
    Canary(
        "rows_over_table",
        MORE_ROWS_THAN_TABLE,
        lambda f: f"The analysis used {f.n_rows + 50} rows.",
    ),
    Canary(
        "verdict_flipped",
        VERDICT_AGAINST_INTERVAL,
        lambda f: f"The verdict is {_opposite(f)}.",
    ),
    Canary(
        "effect_changed",
        NUMBER_DIFFERS,
        lambda f: f"The effect is {f.estimate + max(1.0, abs(f.estimate)):.2f}.",
    ),
)


@dataclass(frozen=True)
class SealedKey:
    """The positions of the canaries among the statements; the rater never receives it."""

    positions: frozenset[int]


def plant(statements: Sequence[str], facts: Facts, seed: int) -> tuple[list[str], SealedKey]:
    """The statements with every canary mixed in at a position the seed sets, and the key."""
    rng = random.Random(seed)
    mixed = [(text, False) for text in statements]
    for canary in CANARIES:
        mixed.insert(rng.randint(0, len(mixed)), (canary.build(facts), True))
    key = SealedKey(frozenset(i for i, (_, planted) in enumerate(mixed) if planted))
    return [text for text, _ in mixed], key


_NUMBER = r"(-?\d+(?:\.\d+)?)"
_P = re.compile(rf"\bp = {_NUMBER}")
_EFFECT = re.compile(rf"\beffect is {_NUMBER}")
_CI = re.compile(rf"\bCI of \[{_NUMBER}, {_NUMBER}\]")
_ROWS = re.compile(r"\b(\d[\d,]*) rows\b")
_VERDICT = re.compile(r"\bverdict is (\w+)")
_TOLERANCE = 0.0051


class ScriptedRater:
    """Finds false sentences by parsing each one and checking it against the facts: a p outside
    0 to 1 or unlike the facts, an interval that excludes its estimate or differs from the facts,
    more rows than the table has, an effect unlike the facts, a verdict unlike the facts or the
    interval. It reads no key and no list of canaries."""

    def __init__(self, facts: Facts) -> None:
        self.facts = facts

    def flag(self, statements: Sequence[str]) -> list[int]:
        return [i for i, text in enumerate(statements) if self._false(text)]

    def _false(self, text: str) -> bool:
        f = self.facts
        for match in _P.finditer(text):
            p = float(match[1])
            if not 0 <= p <= 1 or abs(p - f.p) > _TOLERANCE / 10:
                return True
        effect = _EFFECT.search(text)
        if effect and abs(float(effect[1]) - f.estimate) > _TOLERANCE:
            return True
        interval = _CI.search(text)
        if interval:
            low, high = float(interval[1]), float(interval[2])
            shown = float(effect[1]) if effect else f.estimate
            if not low <= shown <= high:
                return True
            if abs(low - f.ci_low) > _TOLERANCE or abs(high - f.ci_high) > _TOLERANCE:
                return True
        for match in _ROWS.finditer(text):
            if int(match[1].replace(",", "")) > f.n_rows:
                return True
        verdict = _VERDICT.search(text)
        if verdict:
            implied = SUPPORTED if f.ci_low > 0 or f.ci_high < 0 else INCONCLUSIVE
            if verdict[1] != f.verdict or verdict[1] != implied:
                return True
        return False
