"""What the result package gives back to the student after the verdicts: the Brier score of each
forecaster, and the draft of the next study. Code computes both; no model writes a word of them,
and nothing here changes a verdict, a grade, a flag or a next step."""

from __future__ import annotations

from collections.abc import Mapping
from math import sqrt
from statistics import NormalDist
from typing import Any

from logos_contract.handoff import (
    AnalysisPlan,
    ConfirmationTier,
    DatasetSnapshot,
    EvidenceBundle,
    Forecast,
    LaneCandidate,
    Lock,
)
from logos_tables.power import normal_power

from logos_execution.report.forecast import NOT_RUN, score_forecasts

#: The tiers of a candidate, strongest first.
TIER_ORDER = (
    ConfirmationTier.replicated,
    ConfirmationTier.reserve,
    ConfirmationTier.unsealed_untouched,
    ConfirmationTier.unsealed_touched,
)
NEXT_STUDY_LABEL = "data_suggested"
POWER_BASIS = (
    "normal approximation: the confirming test of the candidate gives its standard error, scaled "
    "to the rows of the validation source; it assumes the source holds the columns the candidate "
    "reads and the same effect"
)


def _verdicts(plan: AnalysisPlan, bundle: EvidenceBundle) -> dict[str, str]:
    """The verdict word of the main program of each hypothesis."""
    mains = {h["id"]: h["program"]["experiment_id"] for h in plan.hypotheses}
    return {
        v["hypothesis_id"]: v["verdict"]
        for v in bundle.verdicts
        if mains.get(v["hypothesis_id"]) == v["experiment_id"]
    }


def forecast_scores(plan: AnalysisPlan, lock: Lock, bundle: EvidenceBundle) -> list[dict[str, Any]]:
    """One entry per forecast of the lock and forecaster: the model's, then the student's when the
    student gave one. Empty when the lock holds no forecast."""
    verdicts = _verdicts(plan, bundle)
    # a lock made before ``student_forecasts`` held the number on the model's forecast
    student = {
        f.hypothesis_id: f.student_probability
        for f in lock.forecasts
        if f.student_probability is not None
    } | lock.student_forecasts
    by_forecaster = {
        "model": list(lock.forecasts),
        "student": [
            Forecast(hypothesis_id=hid, probability=p, reason="the student's forecast")
            for hid, p in student.items()
        ],
    }
    found: list[dict[str, Any]] = []
    for forecaster, forecasts in by_forecaster.items():
        for score in score_forecasts(forecasts, verdicts):
            entry: dict[str, Any] = {
                "forecaster": forecaster,
                "hypothesis_id": score.hypothesis_id,
                "probability": score.probability,
                "verdict": score.verdict,
            }
            if score.brier is not None:
                entry["brier"] = score.brier
            else:
                entry["reason"] = (
                    "the hypothesis was not run"
                    if score.verdict == NOT_RUN
                    else f"the verdict {score.verdict} does not settle whether the data support it"
                )
            found.append(entry)
    return found


def _rank(index: int, candidate: LaneCandidate) -> tuple[int, float, int]:
    p = candidate.details.get("p_adjusted")
    return (
        TIER_ORDER.index(candidate.confirmation_tier),
        1.0 if p is None else float(p),
        index,
    )


def _estimand(plan: AnalysisPlan, hid: str, card: Mapping[str, Any]) -> str:
    program = next(h for h in plan.hypotheses if h["id"] == hid)["program"]
    outcome = ", ".join(program["outcome"])
    if card.get("kind") == "screen":
        return f"association of {outcome} with {card['exposure']}"
    exposure = ", ".join(program["exposure"])
    return f"interaction of {card.get('modifier')} with {exposure} on {outcome}"


def _not_computed(reason: str, source_id: str | None = None) -> dict[str, Any]:
    return {
        "status": "not_computed",
        "source_id": source_id,
        "reason": f"power on an external validation sample: not computed ({reason})",
    }


def validation_power(
    plan: AnalysisPlan, snapshot: DatasetSnapshot, hid: str, card: Mapping[str, Any]
) -> dict[str, Any]:
    """The power of a one-sided test of the candidate on the validation source of its hypothesis,
    or the reason it cannot be computed."""
    entry = (plan.external_validation or {}).get(hid)
    if not entry:
        return _not_computed(f"the plan names no validation source for {hid}")
    source_id = entry["source_id"]
    source = next((s for s in snapshot.sources if s.get("id") == source_id), None)
    rows = int(source.get("rows") or 0) if source else 0
    if rows <= 0:
        return _not_computed(
            f"the snapshot gives no row count for the source {source_id}", source_id
        )
    test = (card.get("confirmation") or {}).get("test") or {}
    n, p = test.get("n"), test.get("p_one_sided")
    if not test.get("computed") or not n or p is None:
        return _not_computed("the confirming test of the candidate gave no number", source_id)
    if not 0 < p < 0.5:
        return _not_computed(
            "the confirming test shows no effect in the candidate's direction "
            f"(one-sided p {p:.3g})",
            source_id,
        )
    alpha = next(h for h in plan.hypotheses if h["id"] == hid)["decision_rule"].get("alpha")
    if not alpha:
        return _not_computed(f"the plan states no test level for {hid}", source_id)
    z_here = -NormalDist().inv_cdf(p)
    z_there = z_here * sqrt(rows / n)
    return {
        "status": "computed",
        "source_id": source_id,
        "rows": rows,
        "power": normal_power(z_there, alpha, two_sided=False),
        "alpha": alpha,
        "basis": POWER_BASIS,
    }


def next_study(
    plan: AnalysisPlan, snapshot: DatasetSnapshot, bundle: EvidenceBundle
) -> dict[str, Any] | None:
    """The draft of the next study: the candidate with the highest tier (the smaller adjusted p
    value, then the first, among equals) as a hypothesis labelled ``data_suggested``. A candidate
    that names no hypothesis of the plan is not drafted. None when no candidate can be. No model
    call is made."""
    known = {h["id"] for h in plan.hypotheses}
    usable = [c for c in bundle.candidates if c.details.get("hypothesis_id") in known]
    if not usable:
        return None
    _, best = min(enumerate(usable), key=lambda pair: _rank(*pair))
    card = best.details.get("card") or {}
    hid = best.details["hypothesis_id"]
    return {
        "label": NEXT_STUDY_LABEL,
        "candidate_id": str(card.get("id") or best.details.get("experiment_id") or best.claim_key),
        "hypothesis_id": hid,
        "confirmation_tier": best.confirmation_tier.value,
        "statement": card.get("statement") or best.claim_key,
        "estimand": _estimand(plan, hid, card),
        "power": validation_power(plan, snapshot, hid, card),
    }
