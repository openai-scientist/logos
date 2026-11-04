"""Scores for the simulated-human bench: gold from the frame of a question, the understanding
check, agreement between raters and the miss rate of a rater."""

from __future__ import annotations

import re
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from typing import Any

from logos_engine.harness.checkpoint import FRAME_LABELS

#: Share of the gold's content words an explanation must repeat to count as understood.
UNDERSTANDING_BAR = 0.5
#: A rater that misses more than this share of the planted false sentences is excluded.
MAX_MISS_RATE = 0.2

_WORDS = re.compile(r"[a-z0-9]+")
_STOP = frozenset(
    {
        *("a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from", "has", "have"),
        *("if", "in", "is", "it", "its", "not", "of", "on", "or", "so", "that", "the", "this"),
        *("to", "was", "were", "will", "with", "you", "your", "then", "than", "they", "them"),
        *("their", "which", "when", "what", "who"),
    }
)


def frame_lines(prompt: str) -> dict[str, str]:
    """The text after each frame label found at the start of a line of the prompt."""
    found: dict[str, str] = {}
    for line in prompt.splitlines():
        for label in FRAME_LABELS:
            if line.startswith(f"{label}:"):
                found.setdefault(label, line[len(label) + 1 :].strip())
    return found


@dataclass(frozen=True)
class Gold:
    why: str
    if_wrong: str


def gold_of(gate: dict[str, Any]) -> Gold | None:
    """The suggested line and the otherwise line of the frame. ``None`` when the prompt has no
    frame or lacks either line: such a question has no gold and never counts as a pass."""
    lines = frame_lines(gate.get("prompt") or "")
    why, if_wrong = lines.get("Suggested"), lines.get("If you choose otherwise")
    return Gold(why, if_wrong) if why and if_wrong else None


def content_words(text: str) -> set[str]:
    return {w for w in _WORDS.findall(text.lower()) if w not in _STOP and len(w) > 1}


def _share(gold_text: str, said: str) -> float:
    gold_words = content_words(gold_text)
    if not gold_words:
        return 1.0
    return len(gold_words & content_words(said)) / len(gold_words)


@dataclass(frozen=True)
class Understanding:
    #: "pass", "fail" or "no_gold" (nothing to score against; not a pass).
    status: str
    chosen_ok: bool
    why_share: float | None
    if_wrong_share: float | None
    bar: float = UNDERSTANDING_BAR

    @property
    def score(self) -> float | None:
        """The weaker of the two shares; 0 when the chosen option is wrong; ``None`` with no
        gold."""
        if self.status == "no_gold":
            return None
        if not self.chosen_ok:
            return 0.0
        return min(self.why_share or 0.0, self.if_wrong_share or 0.0)


def understanding(
    explanation: Any, body: dict[str, Any], gold: Gold | None, bar: float = UNDERSTANDING_BAR
) -> Understanding:
    """``explanation.chosen`` must equal the option posted; ``why`` and ``if_wrong`` must each
    repeat at least ``bar`` (default ``UNDERSTANDING_BAR``, half) of the gold's content words."""
    posted = str(body.get("option_id") or body["action"])
    chosen_ok = explanation.chosen == posted
    if gold is None:
        return Understanding("no_gold", chosen_ok, None, None, bar)
    why = _share(gold.why, explanation.why)
    wrong = _share(gold.if_wrong, explanation.if_wrong)
    passed = chosen_ok and why >= bar and wrong >= bar
    return Understanding("pass" if passed else "fail", chosen_ok, why, wrong, bar)


def cohen_kappa(a: Sequence[str], b: Sequence[str]) -> float:
    """Cohen's kappa of two raters over paired labels. When both raters use one and the same
    constant label, chance agreement is 1 and kappa is undefined; this returns 1.0 because they
    agree on every item."""
    if len(a) != len(b) or not a:
        raise ValueError("kappa needs two label lists of the same non-zero length")
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    chance = sum((a.count(k) / n) * (b.count(k) / n) for k in set(a) | set(b))
    if chance == 1.0:
        return 1.0
    return (observed - chance) / (1 - chance)


def route_disagreements(
    a: Sequence[str], b: Sequence[str], third: Callable[[int], str]
) -> list[str]:
    """The final label of each item: the shared label, or the third rater's label (asked with the
    item's index) when the first two differ. Only differing items reach ``third``."""
    if len(a) != len(b):
        raise ValueError("the two raters must label the same items")
    return [x if x == y else third(i) for i, (x, y) in enumerate(zip(a, b, strict=True))]


@dataclass(frozen=True)
class RaterResult:
    planted: int
    missed: int
    miss_rate: float
    excluded: bool
    max_miss_rate: float = MAX_MISS_RATE


def rater_passes(
    found: Collection[int], planted: Collection[int], max_miss_rate: float = MAX_MISS_RATE
) -> RaterResult:
    """The miss rate of a rater over the planted positions. A rater above ``max_miss_rate``
    (default ``MAX_MISS_RATE``, 20%) is excluded; the result keeps the number."""
    planted_set = set(planted)
    missed = len(planted_set - set(found))
    rate = missed / len(planted_set) if planted_set else 0.0
    return RaterResult(len(planted_set), missed, rate, rate > max_miss_rate, max_miss_rate)
