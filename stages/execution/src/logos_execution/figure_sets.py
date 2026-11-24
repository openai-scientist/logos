"""The richer figure data of each main program, after the unseal: code describes the rows the
program analysed once more, so the paper can show how the groups differ, how far the estimate
moves with what is adjusted for and where it holds. Four sets, all on the confirmation rows:

- ``balance``: the standardised difference of each covariate between the exposure groups
  (``logos_tables.balance``, outcome-blind, a group under ``min_cell`` rows is left out and no
  level of a covariate is named);
- ``spec_curve``: the program's estimate for every subset of its covariates (all of them when
  there are at most ``MAX_SPECS``, else ``MAX_SPECS`` subsets drawn with a fixed seed). It is a
  display of how the estimate moves: no verdict reads it;
- ``subgroups``: the program's estimate within each level of a categorical covariate, only where
  every exposure group of the level has ``min_cell`` rows (the same rule ``balance`` applies);
  a level with fewer rows in a group is listed as too small, with no number, and a level with
  fewer than ``min_cell`` rows is not named.

The record is kept as the object ``figure_sets`` and travels in the bundle's
``tables_and_figures``. A set that cannot be computed is recorded as a gap with its reason."""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pandas as pd
from logos_analysis.program import prepare, run_program
from logos_contract.artifacts import DataCard, IndexedExperiment
from logos_engine import RunContext
from logos_engine.harness import Workspace
from logos_tables.firewall import WITHHELD, screened_call

from logos_execution import branches, names, programs
from logos_execution.data.results import rounded
from logos_execution.data.subgroups import unit_column
from logos_execution.data.tables import part_rows
from logos_execution.workspace import DataUnavailable, held, limits_of, plan_of, put, sealed

KEY = "figure_sets"
SLOT_ID = "figure_sets"
MAX_SPECS = 1024
#: A covariate with at most this many values that is not text is read as categories too.
_FEW_VALUES = 2


def _categorical(frame: pd.DataFrame, name: str) -> bool:
    column = frame[name]
    return not pd.api.types.is_numeric_dtype(column) or column.nunique() <= _FEW_VALUES


def balance_answer(
    frame: pd.DataFrame, program: IndexedExperiment, covariates: list[str], min_cell: int
) -> dict[str, Any]:
    """The ``balance`` answer for the exposure groups of ``frame`` after the output firewall:
    ``arms`` (the rows of each group of at least ``min_cell`` rows), ``suppressed`` (the groups
    left out) and ``covariates``; or ``{"reason": ...}`` when there is none."""
    answer = screened_call(
        frame[[program.exposure[0], *covariates]],
        "balance",
        {
            "exposure": program.exposure[0],
            "covariates": covariates,
            "outcomes": list(program.outcome),
            "min_cell": min_cell,
        },
    )
    if "balance" not in answer:
        return {"reason": WITHHELD if "error" in answer else "no answer"}
    found = answer["balance"]
    return {"reason": str(found["reason"])} if found.get("reason") else found


def balance_rows(found: dict[str, Any]) -> list[dict[str, Any]]:
    """One row per covariate of a ``balance_answer`` whose standardised difference could be
    scaled."""
    return [
        {"covariate": name, "smd": entry["smd"]}
        for name, entry in (found.get("covariates") or {}).items()
        if entry["smd"] is not None
    ]


def _estimate_row(
    program: IndexedExperiment,
    card: DataCard,
    frame: pd.DataFrame,
    keep: np.ndarray,
    seed: int,
    merge_rare_below: int | None,
) -> dict[str, Any] | None:
    """The estimate of ``program`` on the rows ``keep`` selects with its interval and rows, or
    None when it does not compute."""
    analysis = prepare(
        program, card, frame, seed, keep, unit_column(frame), merge_rare_below=merge_rare_below
    )
    if isinstance(analysis, str):
        return None
    found = run_program(analysis).result
    if isinstance(found, str) or None in (found.value, found.ci_low, found.ci_high):
        return None
    return {
        "estimate": found.value,
        "ci_low": found.ci_low,
        "ci_high": found.ci_high,
        "n": found.n_used,
    }


def covariate_subsets(covariates: list[str], seed: int) -> tuple[list[tuple[str, ...]], int]:
    """The subsets of ``covariates`` to fit and how many there are in all: every subset when they
    number at most ``MAX_SPECS``, else ``MAX_SPECS`` distinct ones drawn with ``seed`` that always
    hold the full set and the empty one. Each is in the order of ``covariates``."""
    total = 2 ** len(covariates)
    if total <= MAX_SPECS:
        found = [
            subset
            for size in range(len(covariates) + 1)
            for subset in itertools.combinations(covariates, size)
        ]
        return found, total
    rng = np.random.default_rng(seed)
    chosen = {0, total - 1}
    while len(chosen) < MAX_SPECS:
        chosen.add(int(rng.integers(0, total)))
    return [
        tuple(c for i, c in enumerate(covariates) if code >> i & 1) for code in sorted(chosen)
    ], total


def spec_curve(
    program: IndexedExperiment,
    card: DataCard,
    frame: pd.DataFrame,
    keep: np.ndarray,
    seed: int,
    merge_rare_below: int | None,
) -> dict[str, Any]:
    """The estimate of ``program`` for each subset of its covariates, on the same rows: one row
    per subset that computes, with the covariates it holds in ``included`` joined by ``|``, and
    ``planned`` 1 for the full set. ``fitted`` and ``total`` say how many subsets were fitted
    and how many there are."""
    subsets, total = covariate_subsets(list(program.covariates), seed)
    rows: list[dict[str, Any]] = []
    for subset in subsets:
        found = _estimate_row(
            program.model_copy(update={"covariates": list(subset)}),
            card,
            frame,
            keep,
            seed,
            merge_rare_below,
        )
        if found is None:
            continue
        rows.append(
            {
                "n_covariates": len(subset),
                "included": "|".join(subset),
                "planned": int(len(subset) == len(program.covariates)),
                "estimate": found["estimate"],
                "ci_low": found["ci_low"],
                "ci_high": found["ci_high"],
            }
        )
    return {"rows": rows, "total": total, "fitted": len(subsets)}


def subgroup_rows(
    program: IndexedExperiment,
    card: DataCard,
    frame: pd.DataFrame,
    keep: np.ndarray,
    analysed: pd.DataFrame,
    seed: int,
    min_cell: int,
    merge_rare_below: int | None,
) -> list[dict[str, Any]]:
    """The estimate of ``program`` within each level of each categorical covariate of
    ``analysed`` (the rows the program used). A level where an exposure group has fewer than
    ``min_cell`` rows is a row with ``too_few`` 1 and no number; a level of fewer than
    ``min_cell`` rows has no row. A level where the program does not compute has none either."""
    found: list[dict[str, Any]] = []
    exposure = program.exposure[0]
    for name in (c for c in program.covariates if c in analysed and _categorical(analysed, c)):
        counts = analysed[name].astype(str).value_counts()
        for level in sorted(str(k) for k, n in counts.items() if n >= min_cell):
            inside = analysed.loc[analysed[name].astype(str) == level]
            groups = inside[exposure].nunique()
            held_back = balance_answer(inside, program, [name], min_cell)
            if "reason" not in held_back and not held_back["suppressed"] and groups > 1:
                own = frame.index.isin(inside.index) & keep
                done = _estimate_row(
                    program.model_copy(
                        update={"covariates": [c for c in program.covariates if c != name]}
                    ),
                    card,
                    frame,
                    own,
                    seed,
                    merge_rare_below,
                )
                if done is not None:
                    found.append({"covariate": name, "level": level, **done})
            elif groups > 1:
                found.append({"covariate": name, "level": level, "too_few": 1})
    return found


def describe_hypothesis(
    program: IndexedExperiment,
    card: DataCard,
    frame: pd.DataFrame,
    keep: np.ndarray,
    seed: int,
    min_cell: int,
    merge_rare_below: int | None,
) -> tuple[dict[str, Any], list[str]]:
    """The sets of one main program and the reasons a set is missing."""
    gaps: list[str] = []
    analysis = prepare(
        program, card, frame, seed, keep, unit_column(frame), merge_rare_below=merge_rare_below
    )
    if isinstance(analysis, str):
        return {}, [f"the program cannot be prepared ({analysis})"]
    if len(program.exposure) != 1:
        return {}, ["the exposure has more than one column"]
    analysed = analysis.frame
    covariates = [c for c in program.covariates if c in analysed.columns]
    found: dict[str, Any] = {"exposure": program.exposure[0], "n": len(analysed)}
    if covariates:
        shown = balance_answer(analysed, program, covariates, min_cell)
        if rows := balance_rows(shown):
            found["balance"] = {"rows": rows, "arms": shown["arms"]}
        else:
            gaps.append(f"balance: {shown.get('reason') or 'the groups have too few rows'}")
        found["spec_curve"] = spec_curve(program, card, frame, keep, seed, merge_rare_below)
        found["subgroups"] = subgroup_rows(
            program, card, frame, keep, analysed, seed, min_cell, merge_rare_below
        )
    else:
        gaps.append("the program has no covariate, so there is nothing to balance or subset")
    return rounded(found), gaps


def describe_figure_sets(ctx: RunContext, ws: Workspace) -> None:
    """Describe each main program once, and only after the unseal: the estimates here read the
    outcome of the confirmation rows. A table that cannot be read or a program that cannot be
    derived is recorded with its reason."""
    if sealed(ws) or ws.get(KEY) is not None:
        return
    plan, min_cell = plan_of(ws), limits_of(ws).min_cell
    try:
        data = held(ctx, ws)
    except DataUnavailable as error:
        put(ws, KEY, {"ran": False, "gaps": [str(error)], "hypotheses": {}})
        return
    keep = part_rows(data.labels, names.CONFIRMATION)
    found: dict[str, Any] = {}
    gaps: list[str] = []
    for slot in (s for s in programs.slots(plan) if s.kind == programs.MAIN):
        hid = slot.hypothesis_id
        try:
            program, card = programs.resolve(ctx, ws, slot)
        except (DataUnavailable, programs.NotDerived) as error:
            gaps.append(f"{hid}: {error}")
            continue
        program = branches.merged(ws, slot.entry_id, program)
        try:
            sets, why = describe_hypothesis(
                program,
                card,
                data.primary,
                keep,
                programs.seed_of(ws, slot),
                min_cell,
                branches.separation_rows(plan),
            )
        except Exception as error:  # noqa: BLE001 - a failed display is a recorded gap
            sets, why = {}, [f"the sets raised {type(error).__name__}"]
        gaps += [f"{hid}: {reason}" for reason in why]
        if set(sets) - {"exposure", "n"}:
            found[hid] = {"experiment_id": slot.entry_id, **sets}
    put(ws, KEY, {"ran": True, "gaps": gaps, "hypotheses": found})


def figure_entries(ws: Workspace) -> list[dict[str, Any]]:
    """The entry of ``tables_and_figures`` that carries the sets; none before they have run or
    when no program has one."""
    record = ws.get(KEY)
    if not record or not record.get("hypotheses"):
        return []
    return [
        {
            "slot_id": SLOT_ID,
            "chart_key": SLOT_ID,
            "data": {"hypotheses": record["hypotheses"], "gaps": record["gaps"]},
        }
    ]
