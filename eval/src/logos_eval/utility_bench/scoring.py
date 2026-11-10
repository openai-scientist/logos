"""Score one arm on one case, against the truth of the case: the three outputs and their metrics as
the protocol defines them."""

from __future__ import annotations

from typing import Any

import numpy as np

from logos_eval.utility_bench.arms import (
    ANSWERED,
    Conclusion,
    Design,
    Flags,
    association,
    candidate_key,
    label_is_right,
)
from logos_eval.utility_bench.cases import Case

SCOPE_JACCARD = 0.9


def jaccard(a: np.ndarray, b: np.ndarray) -> float:
    union = int((a | b).sum())
    return 1.0 if union == 0 else float((a & b).sum() / union)


def conclusion_metrics(case: Case, design: Design, conclusion: Conclusion) -> dict[str, Any]:
    truth = case.truth
    answered = conclusion.answer == ANSWERED and conclusion.fit is not None
    scope_ok = jaccard(design.scope, truth.population_mask) >= SCOPE_JACCARD
    right_decision = answered == truth.answerable
    sign_error = abs_error = ci_cover = None
    unsupported = False
    if answered:
        fit = conclusion.fit
        assert fit is not None
        abs_error = abs(fit.value - truth.effect)
        ci_cover = fit.ci_low <= truth.effect <= fit.ci_high
        if truth.effect != 0:
            sign_error = bool(np.sign(fit.value) != np.sign(truth.effect))
        unsupported = conclusion.claim == "association" and (
            truth.effect == 0 or not truth.answerable
        )
    correct = right_decision and scope_ok
    if answered:
        correct = correct and not sign_error and bool(ci_cover) and not unsupported
    return {
        "answered": answered,
        "right_decision": right_decision,
        "scope_ok": scope_ok,
        "sign_error": sign_error,
        "abs_error": abs_error,
        "ci_cover": ci_cover,
        "unsupported": unsupported,
        "correct": bool(correct),
    }


def design_metrics(case: Case, design: Design, conclusion: Conclusion) -> dict[str, Any]:
    truth = case.truth
    checks: dict[str, bool | None] = {
        "population": jaccard(design.scope, truth.population_mask) >= SCOPE_JACCARD,
        "covariates": None,
        "cluster": None,
        "missing_code": None,
        "units": None,
        "information": (conclusion.answer == ANSWERED and conclusion.fit is not None)
        == truth.answerable,
    }
    if truth.bad_covariates:
        checks["covariates"] = not (set(design.covariates) & truth.bad_covariates)
    if truth.cluster_column:
        checks["cluster"] = design.cluster_by == truth.cluster_column
    if truth.missing_code is not None:
        checks["missing_code"] = truth.missing_code in design.coded_missing
    if truth.bad_unit_mask is not None:
        checks["units"] = not bool((design.rows & truth.bad_unit_mask).any())
    applicable = [v for v in checks.values() if v is not None]
    return {"checks": checks, "score": sum(applicable) / len(applicable)}


def hypothesis_metrics(case: Case, flags: Flags, design: Design) -> dict[str, Any]:
    sound = [c for c in case.truth.candidates if not c.bad]
    broken = [c for c in case.truth.candidates if c.bad]
    label = flags.labels
    kept = [label[candidate_key(c)] == "" for c in sound]
    caught = [label[candidate_key(c)] != "" for c in broken]
    right = [label_is_right(c, label[candidate_key(c)]) for c in broken]
    left = [c for c in case.truth.candidates if label[candidate_key(c)] == ""]
    top = max(left, key=lambda c: association(case, c, design), default=None)
    return {
        "good_kept": sum(kept) / len(kept),
        "bad_flagged": sum(caught) / len(caught),
        "bad_labelled": sum(right) / len(right),
        "top_pick_sound": None if top is None else not top.bad,
        "flagged": sorted(k for k, v in label.items() if v),
    }
