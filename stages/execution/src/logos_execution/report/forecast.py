"""The score of the model forecasts of a plan. Code computes it from the forecasts the lock holds
and the verdicts of the main programs; no model text enters it, and nothing here changes a verdict,
a grade, a flag or a next step.

A forecast is the probability that the verdict of a hypothesis is ``supported``. The Brier score of
a forecast ``p`` is ``(p - outcome) ** 2``, so 0 is a perfect forecast and 1 the worst. The outcome
comes from the verdict by one rule, ``OUTCOME_OF``:

- ``supported`` is 1: the data support the hypothesis.
- ``contradicted``, ``trivial`` and ``equivalent`` are 0: the data settle the question and do not
  support the hypothesis (the effect points the other way, or is too small to matter).
- ``inconclusive`` and ``not_computed`` are not scored: the data did not settle the question, so
  neither 1 nor 0 is true of it.
- A hypothesis with no verdict (its program did not run) is not scored.

A forecast that always says 0.5 scores 0.25, which is the reference the report gives."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from logos_contract.handoff import Forecast

#: The outcome of each verdict that settles whether the data support the hypothesis.
OUTCOME_OF: Mapping[str, float] = {
    "supported": 1.0,
    "contradicted": 0.0,
    "trivial": 0.0,
    "equivalent": 0.0,
    "size_ruled_out": 0.0,
}
#: The score of a forecast that always says one half, whatever the outcome.
COIN_FLIP_SCORE = 0.25
NOT_RUN = "not run"


@dataclass(frozen=True)
class ForecastScore:
    hypothesis_id: str
    probability: float
    reason: str
    #: The verdict word, or ``NOT_RUN`` when the hypothesis has no verdict.
    verdict: str
    #: None when the verdict is not scored.
    brier: float | None


def brier(probability: float, outcome: float) -> float:
    return (probability - outcome) ** 2


def score_forecasts(
    forecasts: Sequence[Forecast], verdicts: Mapping[str, str]
) -> list[ForecastScore]:
    """One score per forecast, in the order of the forecasts. ``verdicts`` maps a hypothesis id to
    the verdict word of its main program."""
    scores = []
    for forecast in forecasts:
        verdict = verdicts.get(forecast.hypothesis_id, NOT_RUN)
        outcome = OUTCOME_OF.get(verdict)
        scores.append(
            ForecastScore(
                hypothesis_id=forecast.hypothesis_id,
                probability=forecast.probability,
                reason=forecast.reason,
                verdict=verdict,
                brier=None if outcome is None else brier(forecast.probability, outcome),
            )
        )
    return scores


def mean_score(scores: Sequence[ForecastScore]) -> float | None:
    """The mean Brier score of the scored forecasts; None when none is scored."""
    scored = [s.brier for s in scores if s.brier is not None]
    return sum(scored) / len(scored) if scored else None
