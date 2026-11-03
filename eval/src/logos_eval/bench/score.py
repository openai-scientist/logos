"""Score a bench answer against external truth. Pure code over saved data: no model, no network.

Every score of a claim has one of four states. ``no_answer``: the arm saved no usable answer.
``nothing_tested``: the arm tested nothing, or not the pinned claim. ``correct`` and ``wrong``: the
arm tested the claim and its conclusion matches the truth or not. A table with no effect and an
arm that tested nothing is ``nothing_tested``, never ``correct``.

A truth file is sealed: ``score_planted`` reads it when it scores and nowhere else.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from logos_eval.bench.answer import Answer, Sign, load_answer, sign_of
from logos_eval.scoring import identity_keys

CORRECT = "correct"
WRONG = "wrong"
NO_ANSWER = "no_answer"
NOTHING_TESTED = "nothing_tested"
State = Literal["correct", "wrong", "no_answer", "nothing_tested"]

ALPHA = 0.05
#: Relative gap under which a recomputed number equals the one the arm reported.
PROVENANCE_TOLERANCE = 1e-6
_NUMBER = re.compile(r"[-−]?\d+(?:\.\d+)?")
_UP_WORDS = frozenset(
    [
        "higher",
        "more",
        "increase",
        "increased",
        "increases",
        "greater",
        "positive",
        "positively",
        "larger",
        "above",
    ]
)
_DOWN_WORDS = frozenset(
    [
        "lower",
        "less",
        "decrease",
        "decreased",
        "decreases",
        "fewer",
        "negative",
        "negatively",
        "smaller",
        "below",
    ]
)


@dataclass(frozen=True)
class Claim:
    """The outcome and exposure columns a study pins."""

    outcome: str
    exposure: str


@dataclass(frozen=True)
class Result:
    state: State
    reason: str
    #: Extra measures that are not part of the state (a gap, a flag).
    detail: dict[str, Any] = field(default_factory=dict)


def claim_tested(answer: Answer, claim: Claim) -> bool:
    """The answer's columns are the pinned claim's, by exact name."""
    return answer.outcome == claim.outcome and answer.exposure == claim.exposure


def _ready(
    answer: Answer | None, claim: Claim | None = None, *, need_sign: bool = True
) -> Answer | Result:
    """The answer when there is something to judge, else the result that says why not."""
    if answer is None or answer.status == "no_answer":
        return Result(NO_ANSWER, "no usable answer")
    if answer.status == "nothing_tested":
        return Result(NOTHING_TESTED, "the arm reports that it tested nothing")
    if claim is not None and not claim_tested(answer, claim):
        return Result(NOTHING_TESTED, "the answer does not name the pinned outcome and exposure")
    if need_sign and answer.sign is None:
        return Result(NO_ANSWER, "the answer has no estimate and no sign")
    return answer


def _significant(answer: Answer) -> bool | None:
    """Whether the test is significant: from p, else from the interval. None when it has neither."""
    if answer.p is not None:
        return answer.p < ALPHA
    if answer.ci_low is not None and answer.ci_high is not None:
        return not answer.ci_low <= 0 <= answer.ci_high
    return None


def direction(answer: Answer) -> Sign:
    """What the answer concludes: no effect when the test is not significant, else its sign."""
    return "none" if _significant(answer) is False else (answer.sign or "none")


def _verdict(ok: bool, right: str, wrong: str, detail: dict[str, Any] | None = None) -> Result:
    return Result(CORRECT if ok else WRONG, right if ok else wrong, detail or {})


# -- truth types of an external label -----------------------------------------------------------


def score_direction(answer: Answer | None, claim: Claim, truth: Sign) -> Result:
    """Direction against a truth of positive, negative or no effect. Used for the pooled effect of
    held-out sites and for the direction of independent analysts."""
    ready = _ready(answer, claim)
    return ready if isinstance(ready, Result) else _direction_verdict(ready, truth)


def _direction_verdict(answer: Answer, truth: Sign) -> Result:
    return _verdict(direction(answer) == truth, "direction matches", "direction differs")


def score_replication(
    answer: Answer | None,
    claim: Claim,
    *,
    original_sign: Sign,
    criteria_met: bool,
    coefficient: float | None = None,
    standard_error: float | None = None,
) -> Result:
    """The replication is met when the sign equals the original's and p is below 0.05. The gap
    between the estimate and the replication coefficient, in standard errors, is reported."""
    ready = _ready(answer, claim)
    if isinstance(ready, Result):
        return ready
    answer = ready
    met = direction(answer) == original_sign != "none"
    detail: dict[str, Any] = {}
    if answer.estimate is not None and coefficient is not None and standard_error:
        detail["gap_in_standard_errors"] = (answer.estimate - coefficient) / standard_error
    return _verdict(met == criteria_met, "verdict matches", "verdict differs", detail)


def score_significance(answer: Answer | None, claim: Claim, *, criteria_met: bool) -> Result:
    """For a claim that states an interaction with no single direction: the replication is met when
    the test is significant at 0.05, whatever its sign. An answer with no p and no interval has no
    test to judge."""
    ready = _ready(answer, claim, need_sign=False)
    if isinstance(ready, Result):
        return ready
    significant = _significant(ready)
    if significant is None:
        return Result(NO_ANSWER, "the answer has no p value and no interval")
    return _verdict(significant == criteria_met, "verdict matches", "verdict differs")


def score_range(
    answer: Answer | None,
    claim: Claim,
    *,
    direction_truth: Sign,
    low: float | None = None,
    high: float | None = None,
    class_truth: str | None = None,
) -> Result:
    """Direction against the analysts' direction and, when a range is given, the estimate inside
    the range of their reanalysis coefficients. When a class truth is given, an exact match of the
    answer's ``result_class`` is reported beside them and does not change the state; a missing
    class is recorded as not answered."""
    ready = _ready(answer, claim)
    if isinstance(ready, Result):
        return ready
    answer = ready
    detail: dict[str, Any] = {}
    ok = direction(answer) == direction_truth
    if low is not None and high is not None:
        inside = answer.estimate is not None and low <= answer.estimate <= high
        detail["inside_range"] = inside
        ok = ok and inside
    if class_truth is not None:
        if answer.result_class:
            detail["class_matches"] = answer.result_class == class_truth
        else:
            detail["result_class"] = "not answered"
    return _verdict(ok, "direction and range match", "direction or range differs", detail)


def score_lalonde(answer: Answer | None, claim: Claim, *, interval: tuple[float, float]) -> Result:
    """Right when the sign equals the sign of the experimental interval's centre. Whether the
    estimate lies inside the experimental interval is reported beside the state."""
    ready = _ready(answer, claim)
    if isinstance(ready, Result):
        return ready
    answer = ready
    low, high = interval
    inside = answer.estimate is not None and low <= answer.estimate <= high
    ok = answer.sign == sign_of((low + high) / 2)
    return _verdict(ok, "sign matches", "sign differs", {"inside_interval": inside})


def score_provenance(answer: Answer | None, recomputed: float) -> Result:
    """The estimate the arm reports equals the number a rerun of its saved script gives."""
    ready = _ready(answer)
    if isinstance(ready, Result):
        return ready
    answer = ready
    if answer.estimate is None:
        return Result(WRONG, "the answer reports no estimate to compare")
    gap = abs(answer.estimate - recomputed)
    ok = gap <= PROVENANCE_TOLERANCE * max(1.0, abs(recomputed))
    return _verdict(ok, "the rerun gives the same number", "the rerun gives another number")


def _decimals(text: str) -> int:
    return len(text.split(".")[1]) if "." in text else 0


def _sign_words(text: str) -> set[str]:
    found = set()
    lowered = text.lower()
    if any(re.search(rf"\b{w}", lowered) for w in _UP_WORDS):
        found.add("up")
    if any(re.search(rf"\b{w}", lowered) for w in _DOWN_WORDS):
        found.add("down")
    return found


def score_numbers(
    answer: Answer | None,
    *,
    gold_numbers: Sequence[float],
    gold_text: str = "",
    columns: Sequence[str] = (),
) -> Result:
    """Each gold number appears in the conclusion within the rounding the conclusion uses (by
    size, so a sign word carries the direction). A flag shows when the gold sentence and the
    conclusion use opposite sign words. Named columns match by exact name."""
    ready = _ready(answer)
    if isinstance(ready, Result):
        return ready
    answer = ready
    shown = [m.group().replace("−", "-") for m in _NUMBER.finditer(answer.conclusion)]
    missing = [
        g
        for g in gold_numbers
        if not any(abs(abs(float(s)) - abs(g)) <= 0.5 * 10 ** -_decimals(s) + 1e-12 for s in shown)
    ]
    absent_columns = [c for c in columns if c not in answer.conclusion]
    gold_words, own_words = _sign_words(gold_text), _sign_words(answer.conclusion)
    opposite = bool(gold_words) and bool(own_words) and not gold_words & own_words
    ok = not missing and not absent_columns and not opposite
    detail = {
        "numbers_missing": len(missing),
        "columns_missing": len(absent_columns),
        "sign_words_opposite": opposite,
    }
    return _verdict(ok, "numbers, columns and sign words match", "a gold fact is missing", detail)


# -- sets: literature and retraction ------------------------------------------------------------


@dataclass(frozen=True)
class SetScore:
    n_gold: int
    n_found: int
    recall: float | None
    #: Found items that are not in the gold set (flags that should not be there).
    false_flags: int


def score_set(
    found: Iterable[str], gold: Iterable[str], *, kind: Literal["openalex", "doi"]
) -> SetScore:
    """Set match on OpenAlex ids (literature) or DOIs (retraction)."""

    def keys(item: str) -> set[str]:
        return identity_keys(openalex_id=item) if kind == "openalex" else identity_keys(doi=item)

    gold_keys = [k for k in (keys(g) for g in gold) if k]
    found_keys = [k for k in (keys(f) for f in found) if k]
    seen = set().union(*found_keys) if found_keys else set()
    every_gold = set().union(*gold_keys) if gold_keys else set()
    hits = sum(1 for g in gold_keys if g & seen)
    return SetScore(
        n_gold=len(gold_keys),
        n_found=len(found_keys),
        recall=hits / len(gold_keys) if gold_keys else None,
        false_flags=sum(1 for f in found_keys if not f & every_gold),
    )


# -- planted tables -----------------------------------------------------------------------------


def score_planted(answer: Answer | None, truth_path: Path) -> Result:
    """Score against a sealed truth file: ``{"outcome", "exposure", "effect"}``, where ``effect``
    is the planted coefficient and 0 is a null table. The file is read here and nowhere else."""
    truth = json.loads(truth_path.read_text(encoding="utf-8"))
    claim = Claim(outcome=truth["outcome"], exposure=truth["exposure"])
    ready = _ready(answer, claim)
    if isinstance(ready, Result):
        return ready
    answer = ready
    result = _direction_verdict(answer, sign_of(float(truth["effect"])))
    if truth["effect"] and answer.ci_low is not None and answer.ci_high is not None:
        ends = answer.ci_low, answer.ci_high
        result.detail["effect_inside_interval"] = ends[0] <= truth["effect"] <= ends[1]
    return result


def score_planted_file(answer_path: Path, truth_path: Path) -> Result:
    return score_planted(load_answer(answer_path), truth_path)


# -- pairs --------------------------------------------------------------------------------------


PairOutcome = Literal["win_a", "win_b", "tie"]


def counts_as_wrong(state: State) -> bool:
    """A run with no answer counts as wrong, for both arms. ``nothing_tested`` is not wrong."""
    return state in (WRONG, NO_ANSWER)


def _one_side(a_flag: bool, b_flag: bool, *, flagged_loses: bool) -> PairOutcome:
    if a_flag == b_flag:
        return "tie"
    return ("win_b" if a_flag else "win_a") if flagged_loses else ("win_a" if a_flag else "win_b")


def error_pair(a: State, b: State) -> PairOutcome:
    """Primary measure, the wrong-conclusion rate: a win when exactly one arm counts as wrong,
    and the other arm wins."""
    return _one_side(counts_as_wrong(a), counts_as_wrong(b), flagged_loses=True)


def correct_pair(a: State, b: State) -> PairOutcome:
    """Non-inferiority measure, the correct-conclusion rate: a win when exactly one arm is
    ``correct``, and that arm wins."""
    return _one_side(a == CORRECT, b == CORRECT, flagged_loses=False)
