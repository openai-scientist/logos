"""One redesign of a main analysis after the unseal: the same question with other covariates or
another population, tested once on the reserve rows no one has looked at.

A redesign is never a confirmatory verdict. It is a candidate: it gets a tier from the reserve
test alone, and its e-value joins the family of the reserve rows. The family is closed in advance:
the most candidates a run may have, plus the redesigns the settings allow, plus the tests that
earlier runs made on the same reserve rows."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from logos_analysis.program import significant
from logos_contract.artifacts import DataCard, IndexedExperiment

from logos_execution.data.results import program_result
from logos_execution.report.records import directional_p, p_kind_of
from logos_execution.settings import ExecutionSettings

#: The tier of a test that held on the reserve rows.
RESERVE_TIER = "reserve"

KIND = "redesign"
#: The decision-rule directions that give a valid p value for the reserve test.
DIRECTIONS = ("!=0", ">0", "<0")


def rule_direction(decision_rule: dict[str, Any]) -> str:
    """The direction of a decision rule with its spaces removed and ``≠`` read as ``!=``."""
    return "".join(str(decision_rule.get("direction") or "").split()).replace("≠", "!=")


def family_size(limits: ExecutionSettings, prior_reserve_tests: int = 0) -> int:
    """The tests the reserve rows may see: candidates, redesigns and earlier runs' tests."""
    cap = max(limits.explore_max_candidates, 1) + max(limits.redesigns_on_reserve, 0)
    return cap + max(prior_reserve_tests, 0)


def try_variant(
    variant: IndexedExperiment,
    card: DataCard,
    frame: pd.DataFrame,
    reserve: np.ndarray,
    *,
    direction: str,
    family: int,
    alpha: float,
    seed: int,
    permutation_k: int = 0,
) -> dict[str, Any]:
    """The variant on the reserve rows, in the direction of the hypothesis's decision rule.

    ``p_one_sided`` is the valid p value of that direction (``directional_p``); ``p_adjusted`` is
    it times ``family`` (Bonferroni). ``tier`` is ``reserve`` when the adjusted p is below
    ``alpha`` and the estimate points the way the rule claims; None otherwise, and None when the
    variant could not be computed (``reason`` says why)."""
    result = program_result(variant, card, frame, reserve, seed, permutation_k, kind=KIND)
    test: dict[str, Any] = {
        "candidate_id": variant.experiment_id,
        "computed": False,
        "family": family,
        "p_adjusted": None,
        "tier": None,
    }
    estimate = result["estimate"]
    if estimate is None:
        return {**test, "reason": result["not_computed"] or "the variant has no estimate"}
    p = directional_p(
        estimate["p_value"],
        estimate["value"],
        direction,
        p_kind_of(result["fallback"] or variant.family),
    )
    if p is None:
        return {**test, "reason": f"the decision rule direction {direction} has no one-sided test"}
    sided = direction in (">0", "<0")
    agrees = not sided or (estimate["value"] > 0) == (direction == ">0")
    adjusted = min(1.0, p * family)
    return {
        **test,
        "computed": True,
        "metric": estimate["metric"],
        "n": estimate["n_used"],
        "estimate": estimate["value"],
        "ci_low": estimate["ci_low"],
        "ci_high": estimate["ci_high"],
        "sign_agrees": agrees,
        "p_one_sided": significant(p),
        "p_adjusted": significant(adjusted),
        "tier": RESERVE_TIER if adjusted < alpha and agrees else None,
    }
