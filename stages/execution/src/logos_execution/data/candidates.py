"""Candidates from exploration: a subgroup cell that looked different is tested again, on rows the
scan never saw (the reserve part), then on the validation source.

A candidate is a dict with ``id``, ``program`` and ``card`` (an ``IndexedExperiment`` and a
``DataCard``, or their JSON), ``modifier``, ``level`` and ``estimate``, the interaction the scan
saw. Its sign is the direction that a later test must agree with."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from logos_analysis.program import significant
from logos_contract.artifacts import DataCard, IndexedExperiment
from scipy import stats

from logos_execution.data.subgroups import Cell, interaction_scan

RESERVE_TIER = "reserve"
REPLICATED_TIER = "replicated"


def _program(candidate: dict[str, Any]) -> IndexedExperiment:
    value = candidate["program"]
    return (
        value if isinstance(value, IndexedExperiment) else IndexedExperiment.model_validate(value)
    )


def _card(candidate: dict[str, Any]) -> DataCard:
    value = candidate["card"]
    return value if isinstance(value, DataCard) else DataCard.model_validate(value)


def _sign(candidate: dict[str, Any]) -> int:
    return 1 if candidate["estimate"] > 0 else -1


def _cell(cells: list[Cell], level: str) -> Cell | None:
    return next((c for c in cells if c.level == level), None)


def _test(
    candidate: dict[str, Any],
    program: IndexedExperiment,
    card: DataCard,
    frame: pd.DataFrame,
    keep: np.ndarray,
    modifier: str,
    level: str,
    seed: int,
) -> dict[str, Any]:
    """The candidate's interaction on ``keep``, one-sided in the direction the scan saw."""
    scan = interaction_scan(program, card, frame, keep, modifier, card.min_cell, seed)
    cell = _cell(scan.cells, level)
    if cell is None:
        return {
            "candidate_id": candidate["id"],
            "computed": False,
            "reason": f"the cell {modifier} = {level} does not have enough rows in each arm",
        }
    sign = _sign(candidate)
    return {
        "candidate_id": candidate["id"],
        "computed": True,
        "n": cell.n,
        "estimate": significant(cell.estimate),
        "z": significant(cell.z),
        "sign_agrees": cell.estimate * sign > 0,
        "p_one_sided": significant(float(stats.t.sf(sign * cell.z, cell.df))),
    }


def confirm(
    candidates: list[dict[str, Any]],
    frame: pd.DataFrame,
    keep_reserve: np.ndarray,
    alpha: float,
    seed: int,
    most_candidates: int,
    prior_reserve_tests: int = 0,
) -> list[dict[str, Any]]:
    """Test each candidate on the reserve rows. The family is closed in advance: the adjusted p of
    a candidate is ``min(1, p_one_sided * family)`` (Bonferroni), whatever the round or the number
    of candidates in this call. The family is the most candidates a run may have plus
    ``prior_reserve_tests``, the candidates that earlier runs tested on the same reserve rows (from
    the project views: ``prior_tests``); a first run has none. A candidate is tier ``reserve`` when
    its adjusted p is below ``alpha`` and the sign agrees; the tier is None otherwise."""
    tests = []
    for candidate in candidates:
        test = _test(
            candidate,
            _program(candidate),
            _card(candidate),
            frame,
            keep_reserve,
            candidate["modifier"],
            candidate["level"],
            seed,
        )
        test = {**test, "tier": None, "p_adjusted": None}
        if test["computed"]:
            family = max(most_candidates, 1) + max(prior_reserve_tests, 0)
            adjusted = min(1.0, test["p_one_sided"] * family)
            test["p_adjusted"] = significant(adjusted)
            if adjusted < alpha and test["sign_agrees"]:
                test["tier"] = RESERVE_TIER
        tests.append(test)
    return tests


def replicate(
    candidate: dict[str, Any],
    validation_frame: pd.DataFrame,
    validation_program: IndexedExperiment,
    *,
    card: DataCard,
    modifier: str,
    level: str,
    alpha: float,
    seed: int,
) -> dict[str, Any]:
    """Test the candidate on the validation rows, with ``validation_program`` (the candidate's
    program mapped to the validation source) and the validation names of its modifier and level.
    The tier is ``replicated`` when the sign agrees and the one-sided p is below ``alpha``."""
    keep = np.ones(len(validation_frame), dtype=bool)
    test = _test(candidate, validation_program, card, validation_frame, keep, modifier, level, seed)
    agrees = test["computed"] and test["sign_agrees"] and test["p_one_sided"] < alpha
    return {**test, "tier": REPLICATED_TIER if agrees else None}


def reserve_only(result: dict[str, Any], left_out: list[str]) -> dict[str, Any]:
    """``result`` of a validation test with the tier withdrawn when the validation model leaves out
    covariates that the test on the reserve rows adjusts for: it estimates another quantity, so
    it cannot replicate the candidate and the tier stays ``reserve``. The reason says why."""
    if not left_out or result.get("tier") is None:
        return result
    return {
        **result,
        "tier": None,
        "reason": f"the validation model leaves out {', '.join(left_out)}, which the test on the "
        "reserve rows adjusts for; it cannot replicate the candidate and the tier stays reserve",
    }


def _derived_from(program: IndexedExperiment, names: list[str]) -> set[str]:
    """``names`` and the table columns that the transforms made them from."""
    found = set(names)
    for transform in program.transforms:
        if transform.into in found:
            found |= set(transform.variables)
    return found


def untouched(candidate: dict[str, Any], releases: list[dict[str, Any]]) -> bool:
    """Whether no release related the candidate's modifier with its exposure or outcome.

    A release relates two columns when both are in its ``related`` list, or when one is a filter
    of its population and the other is among its columns."""
    program = _program(candidate)
    modifier = candidate["modifier"]
    targets = _derived_from(program, [*program.exposure, *program.outcome])
    for release in releases:
        related = set(release.get("related") or [])
        columns = set(release.get("columns") or [])
        filtered = {p["variable"] for p in release.get("population") or []}
        if modifier in related and targets & related:
            return False
        if modifier in filtered and targets & columns:
            return False
        if modifier in columns and targets & filtered:
            return False
    return True
