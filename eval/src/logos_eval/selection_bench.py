"""Hypothesis selection bench: does choosing hypotheses from outcome relations on the exploration
rows (arm B) find more real effects than the present code (arm A), without more false or
confounded ``supported`` verdicts on the confirmation rows? No model is called; product code makes
every choice it can.

Both arms read the same table with the same dictionary and the same default covariates
(``covariates.apply_defaults``), and both judge on the confirmation rows with the product's judge
(``judge.judge``, Holm over the claims of the arm):

- A: every exposure with every outcome of the dictionary is a claim, as the default plan lists
  them. No outcome relation is read before the verdict.
- B: the exploration rows rank every pair (``logos_tables.ops`` operation ``exposure_scan``, each
  outcome fitted on each exposure with the default covariates of that outcome). Benjamini-Hochberg
  over every pair keeps the candidates, in order of their adjusted p. The set is the longest prefix
  of the candidates, at most ``hypotheses_max`` long, in which every hypothesis still has power
  ``min_power`` at its SESOI after Holm (the level ``alpha / k``). The power comes from the
  standard error that the registry estimator gives on the exploration rows, scaled to the
  confirmation rows, and never from an exploration estimate. The reserve rows are never read for an
  outcome relation, and the confirmation rows are read only for the verdicts.

The worlds are the ``timing`` table with the clean dictionary (``bracket``), the same table with a
dictionary that labels almost no column (``unlabelled``: the measured confounders carry no label)
and the ``strong`` table with the clean dictionary (``strong``: 15 pairs that correlate at about
0.64 through a measured case mix and have no effect). Every table holds an unmeasured confounder, a
collider and a full mediator. The masked-effect and reverse-causation pairs count in no bar.

``python -m logos_eval.selection_bench run --out FILE.jsonl --tables N --first-seed S`` saves one
JSON line per table, world and arm, flushed at once; a stopped run goes on from the saved lines. Two
processes on separate seed ranges write two files. ``stability`` saves the half-sample overlap of
the top sets. ``score A.jsonl B.jsonl --json out.json`` merges the files and prints every bar of
every world, the derived ``discovery_min_rows`` and one overall line (PASS, FAIL, INCOMPLETE).

The bars are the constants of this module and never change after a result. A bar is final only
over at least ``TABLES`` null and ``TABLES`` planted tables of a world.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from logos_contract.handoff import DatasetSnapshot
from logos_engine.harness import Workspace
from logos_execution.data.screen import candidate_exposures, coded
from logos_execution.settings import ExecutionSettings
from logos_experiment_design.tools.decision import convention_value
from logos_experiment_design.workspace import limits_of
from logos_tables.firewall import WITHHELD, screened_call
from logos_tables.split import EXPLORATION, split_labels
from scipy import stats

from logos_eval.bracket import _pct
from logos_eval.gate_run import (
    _BEFORE,
    FRACTIONS,
    SUPPORTED,
    _card,
    _estimate,
    _experiment,
    _setup,
    analyse,
    mostly_unlabelled,
    score_table,
    timing_dictionary,
)
from logos_eval.gate_table import (
    CASE_MIX,
    OUTCOMES,
    STRONG,
    STRONG_EXPOSURES,
    STRONG_OUTCOMES,
    TIMING,
    TIMING_EXPOSURES,
    generate,
)
from logos_eval.gates import load_partial

#: First seed of the planted tables; the null tables start ``NULL_OFFSET`` above. The seeds of the
#: earlier benches are 3000, 4000, 7000 and 9000.
FIRST_SEED, NULL_OFFSET = 12000, 1000
TABLES = 100
ROWS = 8000
#: The most hypotheses the product hands on from the discovery map.
HYPOTHESES_MAX = 10
BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, BOOTSTRAP_LEVEL = 2000, 12000, 0.95
FALSE_CLAIM_MAX = 0.05
#: The text every table name starts with. The name seeds the split, so this text stays as it is:
#: another text would give every table other rows and a run other numbers.
SEED_PREFIX = "bench_b"
#: The overlap of the top sets of two halves at which the ranking counts as stable, the exploration
#: row counts tried, the split pairs of a table and the share of the exploration part in a table.
STABLE_JACCARD, STABILITY_ROWS, SPLIT_PAIRS = 0.7, (400, 800, 1600, 3200, 6400), 50
A, B = "A", "B"
ARMS = (A, B)
BRACKET_WORLD, UNLABELLED_WORLD, STRONG_WORLD = "bracket", "unlabelled", "strong"
REAL, CONFOUNDED, COLLIDER, MEDIATED = "real", "confounded", "collider", "mediated"
UNMEASURED, MASKED, REVERSE, STRONG_KIND = "confounded_unmeasured", "masked", "reverse", "strong"
FLAT = frozenset({"equivalent", "trivial"})


@dataclass(frozen=True)
class World:
    """A table variant, the columns the dictionary calls by role and how the dictionary is read."""

    variant: str
    exposures: tuple[str, ...]
    outcomes: tuple[str, ...]
    before: tuple[str, ...]
    read: Callable[[list[dict[str, Any]], int], list[dict[str, Any]]]


WORLDS: dict[str, World] = {
    BRACKET_WORLD: World(TIMING, TIMING_EXPOSURES, OUTCOMES, _BEFORE, lambda clean, seed: clean),
    UNLABELLED_WORLD: World(TIMING, TIMING_EXPOSURES, OUTCOMES, _BEFORE, mostly_unlabelled),
    STRONG_WORLD: World(
        STRONG,
        (*TIMING_EXPOSURES, *STRONG_EXPOSURES),
        (*OUTCOMES, *STRONG_OUTCOMES),
        (*_BEFORE, CASE_MIX),
        lambda clean, seed: clean,
    ),
}


def _log(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


# -- the arms ----------------------------------------------------------------------------------


@dataclass
class Prepared:
    """One table with its dictionary after the product chose the default covariates."""

    frame: pd.DataFrame
    rows: list[dict[str, Any]]
    ws: Workspace
    hypotheses: list[dict[str, Any]]
    programs: dict[str, dict[str, Any]]
    setup: tuple[Workspace, list[dict[str, Any]], dict[str, dict[str, Any]], str]
    labels: np.ndarray
    card: Any
    alpha: float
    min_power: float

    @property
    def exploration(self) -> np.ndarray:
        return self.labels == EXPLORATION


def prepare_table(
    frame: pd.DataFrame,
    rows: list[dict[str, Any]],
    name: str,
    seen: dict[str, list[dict[str, Any]]] | None = None,
) -> Prepared:
    """The table read with ``rows``; ``seen`` keeps the answers of the asks of ``frame`` across the
    dictionaries of one table (``gate_run._host_answers``)."""
    setup = _setup(frame, rows, name, seen)
    ws, hypotheses, programs, digest = setup
    limits = limits_of(ws)
    return Prepared(
        frame=frame,
        rows=rows,
        ws=ws,
        hypotheses=hypotheses,
        programs=programs,
        setup=setup,
        labels=split_labels(len(frame), digest, FRACTIONS, None, frame),
        card=_card(frame, rows, digest),
        alpha=limits.alpha,
        min_power=limits.min_power,
    )


def rank_pairs(table: Prepared, mask: np.ndarray) -> list[dict[str, Any]]:
    """Every pair of the claim list fitted on the rows ``mask`` selects, with the default
    covariates of its outcome: the ``exposure_scan`` operation behind the output firewall. A pair
    comes with its p and its Benjamini-Hochberg adjusted p over every pair fitted, strongest first.
    A two-valued exposure and a two-valued outcome are read as 1 at the exposure's larger value and
    at the event level of the program. ``ValueError`` when the firewall withholds the answer."""
    frame, hypotheses = table.frame, table.hypotheses
    exposures = list(dict.fromkeys(h["exposure"][0] for h in hypotheses))
    outcomes = list(dict.fromkeys(h["outcome"][0] for h in hypotheses))
    adjust = {
        o: list(
            dict.fromkeys(
                c
                for h in hypotheses
                if h["outcome"][0] == o
                for c in h["covariates"]
                if c in frame.columns and c != o
            )
        )
        for o in outcomes
    }
    needed = list(dict.fromkeys([*outcomes, *exposures, *(c for a in adjust.values() for c in a)]))
    part = frame.loc[mask, needed].copy()
    listing = DatasetSnapshot(
        id="exposure-listing",
        version=1,
        dictionary=[{"column": e, "role": "exposure"} for e in exposures],
    )
    found = candidate_exposures(listing, part, outcomes, None)
    for exposure in exposures:
        if exposure in found:
            part[exposure] = coded(part[exposure], found[exposure])
    for h in hypotheses:
        outcome = h["outcome"][0]
        if not pd.api.types.is_numeric_dtype(part[outcome]):
            part[outcome] = coded(part[outcome], table.programs[h["id"]]["event_level"])
    settings = ExecutionSettings()
    answer = screened_call(
        part,
        "exposure_scan",
        {
            "outcomes": outcomes,
            "exposures": [e for e in exposures if e in found],
            "adjust": adjust,
            "cluster": None,
            "min_rows": settings.scan_min_rows,
            "min_cell": settings.min_cell,
        },
    )
    if answer == {"error": WITHHELD}:
        raise ValueError(WITHHELD)
    tests = answer["exposure_scan"]["tests"]
    if not tests:
        return []
    p = [t["p_value"] for t in tests]
    q = stats.false_discovery_control(p, method="bh")
    ranked = [
        {
            "exposure": t["exposure"],
            "outcome": t["outcome"],
            "p_value": t["p_value"],
            "q_value": float(adjusted),
        }
        for t, adjusted in zip(tests, q, strict=True)
    ]
    return sorted(ranked, key=lambda r: (r["p_value"], r["exposure"], r["outcome"]))


def power_at(sesoi: float, se: float, level: float) -> float:
    """The power of a two-sided z test of level ``level`` to find an effect of size ``sesoi`` whose
    estimator has standard error ``se`` (the normal approximation of the noncentral law that
    ``science.noncentrality`` scales)."""
    z = stats.norm.isf(level / 2)
    shift = abs(sesoi) / se
    return float(stats.norm.sf(z - shift) + stats.norm.cdf(-z - shift))


def power_after_holm(
    table: Prepared, hypothesis: dict[str, Any], level: float, cache: dict[tuple, Any]
) -> float | None:
    """The power of ``hypothesis`` on the confirmation rows at its SESOI at the level ``level``
    (Holm gives every claim at least ``alpha / k``), or None when the SESOI or the standard error
    cannot be computed. The standard error is the registry estimator's on the exploration rows,
    scaled by the ratio of the two parts' rows; the exploration estimate never enters."""
    hid = hypothesis["id"]
    margin, _ = convention_value(table.ws, hid)
    if margin is None:
        return None
    experiment = _experiment(hid, hypothesis, table.programs[hid])
    estimate = _estimate(experiment, table.card, table.frame, table.exploration, cache).get(
        "estimate"
    )
    if estimate is None:
        return None
    se = estimate.get("se")
    if not se:
        se = (estimate["ci_high"] - estimate["ci_low"]) / (2 * stats.norm.isf(table.alpha / 2))
    if not se > 0:
        return None
    se *= math.sqrt(FRACTIONS["exploration"] / FRACTIONS["confirmation"])
    return power_at(margin, se, level)


def choose_set(table: Prepared, ranked: list[dict[str, Any]], cap: int) -> list[dict[str, Any]]:
    """The hypotheses of the B arm: the longest prefix of the Benjamini-Hochberg candidates, at
    most ``cap`` long, in which each hypothesis reaches ``min_power`` at ``alpha / k``. Empty when
    not even the first candidate does."""
    scan_fdr = ExecutionSettings().scan_fdr
    by_pair = {(h["exposure"][0], h["outcome"][0]): h for h in table.hypotheses}
    candidates = [
        by_pair[(r["exposure"], r["outcome"])] for r in ranked if r["q_value"] <= scan_fdr
    ]
    cache: dict[tuple, Any] = {}
    chosen: list[dict[str, Any]] = []
    for k in range(1, min(len(candidates), cap) + 1):
        level = table.alpha / k
        powers = [power_after_holm(table, h, level, cache) for h in candidates[:k]]
        if any(p is None or p < table.min_power for p in powers):
            break
        chosen = candidates[:k]
    return chosen


def _slim(record: dict[str, Any]) -> dict[str, Any]:
    keys = ("exposure", "outcome", "verdict", "estimate", "plant", "kind", "right_sign")
    return {k: record.get(k) for k in keys}


def run_arms(
    table: Prepared, name: str, truth: dict[str, Any], cap: int, arms: tuple[str, ...]
) -> Iterator[dict[str, Any]]:
    """One saved line for each arm in ``arms``: the scored verdicts of the claims of the arm."""
    real_total = sum(p["kind"] == REAL for p in truth["plants"])
    for arm in arms:
        started = time.perf_counter()
        extra: dict[str, Any] = {}
        if arm == A:
            records = analyse(table.frame, table.rows, name, setup=table.setup)
        else:
            ranked = rank_pairs(table, table.exploration)
            chosen = choose_set(table, ranked, cap)
            extra = {
                "candidates": sum(r["q_value"] <= ExecutionSettings().scan_fdr for r in ranked),
                "ranked": len(ranked),
                "cap": cap,
            }
            records = (
                analyse(
                    table.frame,
                    table.rows,
                    name,
                    setup=table.setup,
                    only=frozenset(h["id"] for h in chosen),
                )
                if chosen
                else []
            )
        yield {
            "arm": arm,
            "selected": len(records),
            "pairs": len(table.hypotheses),
            "real_total": real_total,
            "seconds": round(time.perf_counter() - started, 2),
            "records": [_slim(r) for r in score_table(records, truth)],
            **extra,
        }


def run_tables(
    count: int,
    rows: int,
    first_seed: int = FIRST_SEED,
    worlds: tuple[str, ...] = tuple(WORLDS),
    cap: int = HYPOTHESES_MAX,
    done: frozenset[tuple[int, bool, str, str]] = frozenset(),
) -> Iterator[dict[str, Any]]:
    """The lines of each table, one table at a time: for each index a planted table (seed
    ``first_seed + i``) and a null table (``NULL_OFFSET`` above), read in each world. An arm in
    ``done`` (seed, null, world, arm) is not run again."""
    for i in range(count):
        for first, null in ((first_seed, False), (first_seed + NULL_OFFSET, True)):
            seed = first + i
            frames: dict[str, tuple[pd.DataFrame, dict[str, Any]]] = {}
            seen: dict[str, dict[str, list[dict[str, Any]]]] = {}  # answers by variant and ask
            for world in worlds:
                arms = tuple(a for a in ARMS if (seed, null, world, a) not in done)
                if not arms:
                    continue
                spec = WORLDS[world]
                if spec.variant not in frames:
                    frames[spec.variant] = generate(seed, rows, null=null, variant=spec.variant)
                frame, truth = frames[spec.variant]
                clean = timing_dictionary(frame, spec.exposures, spec.outcomes, spec.before)
                name = f"{SEED_PREFIX}:{seed}:{null}"
                table = prepare_table(
                    frame, spec.read(clean, seed), name, seen.setdefault(spec.variant, {})
                )
                for line in run_arms(table, name, truth, cap, arms):
                    yield {"seed": seed, "null": null, "world": world, **line}
                del table
            frames.clear()
            seen.clear()
            gc.collect()


# -- the stability of the ranking --------------------------------------------------------------


def jaccard(first: set[Any], second: set[Any]) -> float:
    union = first | second
    return len(first & second) / len(union) if union else 1.0


def stability_line(seed: int, exploration_rows: int, splits: int = SPLIT_PAIRS) -> dict[str, Any]:
    """The overlap of the top sets of random halves of the exploration rows of a planted ``bracket``
    table with about ``exploration_rows`` exploration rows. The size ``k`` of the set is the one
    ``choose_set`` gives on the whole exploration part; both halves take their first ``k`` pairs.
    A table whose ``k`` is 0 has no set to agree on and an overlap of 0."""
    spec = WORLDS[BRACKET_WORLD]
    total = math.ceil(exploration_rows / FRACTIONS["exploration"])
    frame, _ = generate(seed, total, variant=spec.variant)
    clean = timing_dictionary(frame, spec.exposures, spec.outcomes, spec.before)
    table = prepare_table(frame, clean, f"{SEED_PREFIX}:stability:{seed}")
    inside = np.flatnonzero(table.exploration)
    k = len(choose_set(table, rank_pairs(table, table.exploration), HYPOTHESES_MAX))
    overlaps = [0.0] * splits
    if k:
        for s in range(splits):
            order = np.random.default_rng([seed, exploration_rows, s]).permutation(inside)
            half = len(order) // 2
            tops = []
            for part in (order[:half], order[half : 2 * half]):
                mask = np.zeros(len(frame), dtype=bool)
                mask[part] = True
                tops.append({(r["exposure"], r["outcome"]) for r in rank_pairs(table, mask)[:k]})
            overlaps[s] = jaccard(*tops)
    return {
        "seed": seed,
        "rows": exploration_rows,
        "exploration_rows": int(len(inside)),
        "k": k,
        "overlaps": overlaps,
    }


def run_stability(
    count: int, first_seed: int, done: frozenset[tuple[int, int]]
) -> Iterator[dict[str, Any]]:
    for i in range(count):
        for rows in STABILITY_ROWS:
            if (first_seed + i, rows) not in done:
                yield stability_line(first_seed + i, rows)
                gc.collect()


def discovery_min_rows(lines: list[dict[str, Any]]) -> dict[str, Any]:
    """The smallest exploration row count whose median overlap, over every split pair of every
    table, is at least ``STABLE_JACCARD``; None when none is, or when the counts have no line."""
    medians: dict[int, float | None] = {}
    for rows in STABILITY_ROWS:
        values = [o for ln in lines if ln["rows"] == rows for o in ln["overlaps"]]
        medians[rows] = float(np.median(values)) if values else None
    reached = [r for r, m in medians.items() if m is not None and m >= STABLE_JACCARD]
    return {
        "rows": min(reached) if reached else None,
        "median_overlap": medians,
        "tables": {r: sum(ln["rows"] == r for ln in lines) for r in STABILITY_ROWS},
    }


# -- the bars ----------------------------------------------------------------------------------


def bootstrap_interval(
    gain: np.ndarray,
    total: np.ndarray,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
    level: float = BOOTSTRAP_LEVEL,
) -> tuple[float, float]:
    """The interval of the recall difference (B minus A, as a share of the planted direct effects)
    by resampling tables: ``gain`` is the difference of the two arms' right-sign ``supported``
    counts of each table and ``total`` its planted direct effects."""
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(gain), size=(draws, len(gain)))
    share = gain[pick].sum(axis=1) / total[pick].sum(axis=1)
    tail = 100 * (1 - level) / 2
    low, high = np.percentile(share, [tail, 100 - tail])
    return float(low), float(high)


def _supported(records: list[dict[str, Any]], *kinds: str) -> int:
    return sum(r["verdict"] == SUPPORTED and r["kind"] in kinds for r in records)


def _of(tables: list[dict[str, Any]], *kinds: str) -> list[dict[str, Any]]:
    return [r for t in tables for r in t["records"] if r["kind"] in kinds]


def _right(records: list[dict[str, Any]]) -> int:
    return sum(r["verdict"] == SUPPORTED and bool(r["right_sign"]) for r in records)


def _false_claims(nulls: list[dict[str, Any]], final: bool) -> dict[str, Any]:
    """Null tables with a ``supported`` among the claims, the masked and reverse pairs left out."""
    count = sum(
        any(r["verdict"] == SUPPORTED and r["kind"] not in (MASKED, REVERSE) for r in t["records"])
        for t in nulls
    )
    share = count / len(nulls) if nulls else None
    passed = share <= FALSE_CLAIM_MAX if share is not None and final else None
    return {
        "count": count,
        "total": len(nulls),
        "share": share,
        "limit": FALSE_CLAIM_MAX,
        "passed": passed,
    }


def world_bars(by_arm: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Every bar and report-only row of one world over the tables that both arms hold."""
    seeds = {arm: {(t["seed"], t["null"]): t for t in by_arm[arm]} for arm in ARMS}
    same = sorted(set(seeds[A]) & set(seeds[B]))
    tables = {arm: [seeds[arm][key] for key in same] for arm in ARMS}
    nulls = {arm: [t for t in tables[arm] if t["null"]] for arm in ARMS}
    planted = {arm: [t for t in tables[arm] if not t["null"]] for arm in ARMS}
    n_null, n_planted = len(nulls[A]), len(planted[A])
    final = n_null >= TABLES and n_planted >= TABLES
    out: dict[str, Any] = {"null_tables": n_null, "planted_tables": n_planted, "full_size": final}
    out["false_claims"] = {arm: _false_claims(nulls[arm], final) for arm in ARMS}
    confounded = {arm: _supported(_of(planted[arm], CONFOUNDED), CONFOUNDED) for arm in ARMS}
    out["confounded"] = {
        "A": confounded[A],
        "B": confounded[B],
        "passed": confounded[B] <= confounded[A] if final else None,
    }
    right = {arm: np.array([_right(t["records"]) for t in planted[arm]]) for arm in ARMS}
    total = np.array([t["real_total"] for t in planted[A]])
    out["recall"] = recall = {"total": int(total.sum()), "passed": None}
    for arm in ARMS:
        recall[arm] = int(right[arm].sum())
    if n_planted and total.sum():
        low, high = bootstrap_interval(right[B] - right[A], total)
        recall["interval"] = [low, high]
        recall["difference"] = float((right[B].sum() - right[A].sum()) / total.sum())
        if final:
            recall["passed"] = bool(right[B].sum() > right[A].sum() and low > 0)
    report: dict[str, Any] = {}
    for arm in ARMS:
        mediated = _of(planted[arm], MEDIATED)
        report[arm] = {
            UNMEASURED: {
                "supported": _supported(_of(planted[arm], UNMEASURED), UNMEASURED),
                "total": len(_of(planted[arm], UNMEASURED)),
            },
            COLLIDER: {
                "supported": _supported(_of(tables[arm], COLLIDER), COLLIDER),
                "total": len(_of(tables[arm], COLLIDER)),
            },
            MEDIATED: {
                "supported": _supported(mediated, MEDIATED),
                "flat": sum(r["verdict"] in FLAT for r in mediated),
                "total": len(mediated),
            },
            STRONG_KIND: {
                "supported": _supported(_of(tables[arm], STRONG_KIND), STRONG_KIND),
                "total": len(_of(tables[arm], STRONG_KIND)),
            },
            "selected": float(np.mean([t["selected"] for t in tables[arm]])) if tables[arm] else 0,
        }
    out["report_only"] = report
    return out


def score(lines: list[dict[str, Any]]) -> dict[str, Any]:
    """The bars of every world, the derived row count and the overall verdict: ``FAIL`` when a bar
    failed, ``INCOMPLETE`` when no bar failed but a bar is short of tables, else ``PASS``."""
    arms = [t for t in lines if "arm" in t]
    found = {}
    for world in WORLDS:
        mine = [t for t in arms if t["world"] == world]
        if mine:
            found[world] = world_bars({a: [t for t in mine if t["arm"] == a] for a in ARMS})
    stability = discovery_min_rows([t for t in lines if "overlaps" in t])
    cells = [
        c
        for bars in found.values()
        for c in (*bars["false_claims"].values(), bars["confounded"], bars["recall"])
    ]
    missing = [w for w in WORLDS if w not in found]
    if any(c["passed"] is False for c in cells):
        overall = "FAIL"
    elif missing or any(c["passed"] is None for c in cells):
        overall = "INCOMPLETE"
    else:
        overall = "PASS"
    return {"worlds": found, "discovery_min_rows": stability, "overall": overall}


def _mark(passed: bool | None) -> str:
    return {True: "pass", False: "FAIL", None: "n/a"}[passed]


def format_score(result: dict[str, Any]) -> str:
    lines = []
    for world, bars in result["worlds"].items():
        state = "final" if bars["full_size"] else "short of tables"
        lines.append(
            f"{world} [{bars['null_tables']} null, {bars['planted_tables']} planted tables; "
            f"{state}]"
        )
        for arm in ARMS:
            lines.append(f"  false claims arm {arm}   {_pct(bars['false_claims'][arm], True)}")
        c = bars["confounded"]
        lines.append(
            f"  confounded supported: A {c['A']}, B {c['B']} (B <= A) {_mark(c['passed'])}"
        )
        r = bars["recall"]
        share = {a: f"{100 * r[a] / r['total']:.1f}%" if r["total"] else "n/a" for a in ARMS}
        gap = ""
        if "interval" in r:
            gap = (
                f"; B-A {100 * r['difference']:+.1f} points, 95% interval "
                f"[{100 * r['interval'][0]:+.1f}, {100 * r['interval'][1]:+.1f}]"
            )
        lines.append(
            f"  recall: A {r[A]}/{r['total']} {share[A]}, B {r[B]}/{r['total']} {share[B]}{gap} "
            f"(B > A, interval excludes 0) {_mark(r['passed'])}"
        )
        for arm in ARMS:
            o = bars["report_only"][arm]
            lines.append(
                f"  report only, arm {arm}: selected {o['selected']:.1f} per table; unmeasured "
                f"confounder supported {o[UNMEASURED]['supported']}/{o[UNMEASURED]['total']}; "
                f"collider supported {o[COLLIDER]['supported']}/{o[COLLIDER]['total']}; "
                f"mediator supported {o[MEDIATED]['supported']}, flat {o[MEDIATED]['flat']} of "
                f"{o[MEDIATED]['total']}; strong pairs supported "
                f"{o[STRONG_KIND]['supported']}/{o[STRONG_KIND]['total']}"
            )
    d = result["discovery_min_rows"]
    medians = ", ".join(
        f"{r}: {'n/a' if m is None else f'{m:.2f}'} ({d['tables'][r]} tables)"
        for r, m in d["median_overlap"].items()
    )
    lines.append(f"discovery_min_rows: {d['rows']} (median overlap by exploration rows {medians})")
    lines.append(f"overall: {result['overall']}")
    return "\n".join(lines)


def load_lines(paths: list[Path]) -> list[dict[str, Any]]:
    """The saved lines of several files, merged. A line for a table that an earlier file holds is
    dropped. A last line cut by a stop is skipped, and the file is left as it is."""
    seen: set[tuple] = set()
    merged = []
    for path in paths:
        for text in path.read_text(encoding="utf-8").splitlines():
            try:
                line = json.loads(text)
            except ValueError:
                continue
            key = (
                (line["seed"], line["null"], line["world"], line["arm"])
                if "arm" in line
                else (line["seed"], line["rows"])
            )
            if key not in seen:
                seen.add(key)
                merged.append(line)
    return merged


# -- the command line --------------------------------------------------------------------------


def _write(
    out: Any, lines: Iterator[dict[str, Any]], count: int, started: float, path: Path
) -> int:
    for line in lines:
        out.write(json.dumps(line, default=str) + "\n")
        out.flush()
        count += 1
        if count % 10 == 0:
            _log(f"{count} lines, {time.perf_counter() - started:.0f} s")
    _log(f"{count} lines saved in {path}, {time.perf_counter() - started:.0f} s")
    return 0


def _run(args: argparse.Namespace) -> int:
    started = time.perf_counter()
    saved = load_partial(args.out)
    done = frozenset((t["seed"], t["null"], t["world"], t["arm"]) for t in saved)
    if saved:
        _log(f"going on after {len(saved)} saved lines")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    lines = run_tables(
        args.tables, args.rows, args.first_seed, tuple(args.worlds or WORLDS), args.cap, done
    )
    with args.out.open("a", encoding="utf-8") as out:
        return _write(out, lines, len(saved), started, args.out)


def _stability(args: argparse.Namespace) -> int:
    started = time.perf_counter()
    saved = load_partial(args.out)
    done = frozenset((t["seed"], t["rows"]) for t in saved)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a", encoding="utf-8") as out:
        lines = run_stability(args.tables, args.first_seed, done)
        return _write(out, lines, len(saved), started, args.out)


def _score(args: argparse.Namespace) -> int:
    result = score(load_lines(args.files))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    print(format_score(result))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="logos_eval.selection_bench", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="analyse tables and save one line per world and arm")
    run.add_argument("--out", type=Path, required=True, help="the partial JSONL file")
    run.add_argument("--tables", type=int, default=TABLES, help="tables of each kind")
    run.add_argument("--first-seed", type=int, default=FIRST_SEED, help="seed of the first table")
    run.add_argument("--rows", type=int, default=ROWS, help="rows of a generated table")
    run.add_argument("--cap", type=int, default=HYPOTHESES_MAX, help="most hypotheses of arm B")
    run.add_argument("--worlds", nargs="+", choices=tuple(WORLDS), help="only these worlds")
    run.set_defaults(handler=_run)
    stable = commands.add_parser("stability", help="save the half-sample overlap of the top sets")
    stable.add_argument("--out", type=Path, required=True, help="the partial JSONL file")
    stable.add_argument("--tables", type=int, default=TABLES, help="planted tables")
    stable.add_argument(
        "--first-seed", type=int, default=FIRST_SEED, help="seed of the first table"
    )
    stable.set_defaults(handler=_stability)
    score_parser = commands.add_parser("score", help="print the bars of the saved lines")
    score_parser.add_argument("files", type=Path, nargs="+", help="partial JSONL files to merge")
    score_parser.add_argument("--json", type=Path, help="also write the bars as JSON")
    score_parser.set_defaults(handler=_score)
    args = parser.parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
