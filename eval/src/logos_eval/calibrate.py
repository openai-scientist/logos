"""The calibration bench of three settings, with no model and no network.

Each setting is a value picked from a small grid by simulation:

- ``collinearity_vif`` (experiment design): the variance inflation factor above which the plan lists
  covariates as collinear. The tables are the gate table with four blocks of two covariates that
  correlate at 0.5, 0.8, 0.9 and 0.95, each block with one exposure and one outcome, in a planted
  and a null world. The product code makes every choice and every verdict (``gate_run.analyse``);
  the limit only decides which hypotheses raise the ``collinear_covariates`` signal, so verdicts do
  not move with it and the bench counts the signals that each limit raises.
- ``rehearsal_permutations`` (experiment design): the runs of the planned analysis on a twin with
  the exposure scrambled. The twins are generated with a planted model misfit (a wrong family, a
  heavy tail, a separation) or with none, and ``science.rehearsal.rehearse`` runs on them.
- ``reserve_fraction`` (dataset): the share of rows kept as a reserve. The tables are the gate table
  with a planted main effect and one planted candidate; the split is the dataset stage's
  ``decide_split`` and the tier of a candidate follows the exposure screen and the reserve test of
  the execution stage (``data.screen``).

``python -m logos_eval.calibrate run KNOB --set dev|confirm --out FILE.jsonl`` saves one JSON line
per table or twin, flushed at once; a stopped run goes on from the saved lines. ``python -m
logos_eval.calibrate score KNOB --dev FILE [--confirm FILE]`` prints the bars of the dev grid, the
value they pick, and, with ``--confirm``, the bars of that value on the confirm seeds.

The bars are the constants of this module and never change after a result. The dev seeds may be
used as often as needed; the confirm seeds run once on the final commit.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from logos_analysis.program import estimate_program, prepare
from logos_contract.artifacts import IndexedExperiment
from logos_contract.handoff import DatasetSnapshot
from logos_dataset.data.split import decide_split
from logos_dataset.settings import DatasetSettings
from logos_engine.harness import Actor
from logos_execution.data.screen import (
    RESERVE_TIER,
    candidate_exposures,
    fit_pair,
    level_of,
    one_sided,
    reaches_margin,
)
from logos_execution.settings import ExecutionSettings
from logos_experiment_design.collinearity import prelude_collinearity
from logos_experiment_design.science.rehearsal import rehearse
from logos_experiment_design.settings import ExperimentDesignSettings
from logos_experiment_design.workspace import mapping, put
from logos_tables.split import CONFIRMATION, RESERVE, split_labels
from scipy import stats

from logos_eval import gate_run
from logos_eval.gate_run import (
    _BEFORE,
    SUPPORTED,
    _card,
    _digest,
    _host_answers,
    _setup,
    analyse,
    dictionary_of,
    score_table,
    timeline_of_rows,
)
from logos_eval.gate_table import (
    BASE,
    BINARY_OUTCOME,
    EXPOSURES,
    KEY_COLUMN,
    NUMERIC_OUTCOME,
    generate,
)

ALPHA = 0.05
#: The seed ranges of the two sets. No other seed is used.
DEV_FIRST, DEV_COUNT = 17000, 100
CONFIRM_FIRST, CONFIRM_COUNT = 18000, 200
SETS = {"dev": (DEV_FIRST, DEV_COUNT), "confirm": (CONFIRM_FIRST, CONFIRM_COUNT)}

VIF_GRID = (5.0, 10.0, 20.0)
REHEARSAL_GRID = (10, 20, 50)
RESERVE_GRID = (0.15, 0.2, 0.3)

#: Each knob's current default, read from its settings model.
CURRENT = {
    "vif": ExperimentDesignSettings().collinearity_vif,
    "rehearsal": ExperimentDesignSettings().rehearsal_permutations,
    "reserve": DatasetSettings().reserve_fraction,
}

# -- the bars ------------------------------------------------------------------------------------

#: The least recall of planted effects, in points below the best value of the grid, that a value
#: may lose.
RECALL_GAP = 0.03
#: The least misfit detection rate, the most false misfit rate.
DETECTION_MIN, FALSE_MISFIT_MAX = 0.80, 0.10
#: The least confirmation power of the main effect, the least share of planted candidates that the
#: reserve confirms.
POWER_MIN, CANDIDATE_MIN = 0.80, 0.50


def false_claim_limit(tables: int) -> float:
    """The most false ``supported`` claims on null tables a setting may allow: the level plus two
    Monte Carlo standard errors."""
    return ALPHA + 2 * math.sqrt(ALPHA * (1 - ALPHA) / tables)


def _cell(count: int, total: int, limit: float, at_most: bool) -> dict[str, Any]:
    """One bar: ``count`` of ``total`` against ``limit``; ``passed`` is None when nothing counts."""
    share = count / total if total else None
    passed = None if share is None else (share <= limit if at_most else share >= limit)
    return {"count": count, "total": total, "share": share, "limit": limit, "passed": passed}


def _ok(cell: dict[str, Any]) -> bool:
    return cell["passed"] is True


def _log(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


# -- collinearity_vif ----------------------------------------------------------------------------

#: The correlation of the two covariates of each block, and the names that block gives its columns.
RHOS = (0.5, 0.8, 0.9, 0.95)
VIF_ROWS = 3000
#: The loading of the block's confounder on its exposure and its outcome, the effect of the exposure
#: on the outcome in standard deviations per standard deviation, in the planted world.
LOAD_BLOCK, D_BLOCK = 0.5, 0.2


def _tag(rho: float) -> str:
    return f"{round(rho * 100)}"


def _z(values: np.ndarray) -> np.ndarray:
    return (values - values.mean()) / values.std()


def _block_columns(seed: int, n: int, null: bool) -> dict[str, np.ndarray]:
    """For each correlation, two measured covariates that correlate at that value, an exposure and
    an outcome. The confounder is a combination of the two covariates, so adjusting for both
    removes the confounding. The generator is not the one of the gate table, so its columns keep
    their values. In the null world the exposure has no effect on the outcome."""
    rng = np.random.default_rng([seed, 53])
    effect = 0.0 if null else 1.0
    columns: dict[str, np.ndarray] = {}
    for rho in RHOS:
        tag = _tag(rho)
        shared = rng.normal(0, 1, n)
        u = math.sqrt(rho) * shared + math.sqrt(1 - rho) * rng.normal(0, 1, n)
        v = math.sqrt(rho) * shared + math.sqrt(1 - rho) * rng.normal(0, 1, n)
        confounder = _z(u + v)
        x = LOAD_BLOCK * confounder + math.sqrt(1 - LOAD_BLOCK**2) * rng.normal(0, 1, n)
        noise = math.sqrt(1 - LOAD_BLOCK**2) * rng.normal(0, 1, n)
        y = LOAD_BLOCK * confounder + effect * D_BLOCK * _z(x) + noise
        columns |= {
            f"u{tag}": np.round(50 + 10 * u, 2),
            f"v{tag}": np.round(50 + 10 * v, 2),
            f"x{tag}": np.round(50 + 10 * x, 2),
            f"y{tag}": np.round(50 + 10 * y, 2),
        }
    return columns


def vif_table(seed: int, null: bool) -> tuple[pd.DataFrame, dict[str, Any]]:
    """The gate table's background columns and the four blocks, with the truth of the pairs."""
    base, _ = generate(seed, VIF_ROWS, null=null, variant=BASE)
    frame = base[[KEY_COLUMN, *_BEFORE]].copy()
    for name, values in _block_columns(seed, VIF_ROWS, null).items():
        frame[name] = values
    plants = [
        {
            "id": f"block_{_tag(rho)}",
            "kind": "absent" if null else "real",
            "exposure": f"x{_tag(rho)}",
            "outcome": f"y{_tag(rho)}",
            "sign": 0 if null else 1,
        }
        for rho in RHOS
    ]
    return frame, {"seed": seed, "null": null, "plants": plants}


def run_vif(seed: int, null: bool) -> dict[str, Any]:
    """The verdicts of the four block claims under the default plan and, for each limit of the grid,
    the blocks whose hypothesis raises the ``collinear_covariates`` signal."""
    frame, truth = vif_table(seed, null)
    tags = [_tag(r) for r in RHOS]
    exposures = tuple(f"x{t}" for t in tags)
    outcomes = tuple(f"y{t}" for t in tags)
    covariates = tuple(f"{c}{t}" for t in tags for c in "uv")
    rows = dictionary_of(frame, exposures, outcomes, before=(*_BEFORE, *covariates))
    name = f"collinearity:{seed}:{null}"
    setup = _setup(frame, rows, name)
    ws, hypotheses, _, _ = setup
    ids = {
        f"x{t}": h["id"]
        for t in tags
        for h in hypotheses
        if h["exposure"] == [f"x{t}"] and h["outcome"] == [f"y{t}"]
    }
    records = score_table(analyse(frame, rows, name, setup, frozenset(ids.values())), truth)
    flagged: dict[str, list[str]] = {}
    largest: dict[str, float] = {}
    with _host_answers(frame):
        for limit in VIF_GRID:
            put(ws, "limits", {"collinearity_vif": limit}, Actor.code)
            prelude_collinearity(ws.ctx, ws)
            found = mapping(ws, "collinearity")
            flagged[f"{limit:g}"] = [x for x, hid in ids.items() if found[hid]["flagged"]]
            largest = {x: max(found[hid]["vif"].values(), default=0.0) for x, hid in ids.items()}
    return {
        "knob": "vif",
        "seed": seed,
        "null": null,
        "claims": [
            {
                "exposure": r["exposure"],
                "kind": r["kind"],
                "verdict": r["verdict"],
                "right_sign": r["right_sign"],
            }
            for r in records
        ],
        "flagged": flagged,
        "largest_vif": largest,
    }


def vif_stats(lines: list[dict[str, Any]]) -> dict[str, Any]:
    """The bars of every limit of the grid over the saved tables. The verdicts do not depend on the
    limit, so the false claims and recall are the same for every limit; the signals are not."""
    nulls = [t for t in lines if t["null"]]
    planted = [t for t in lines if not t["null"]]
    false_tables = sum(any(c["verdict"] == SUPPORTED for c in t["claims"]) for t in nulls)
    real = [c for t in planted for c in t["claims"] if c["kind"] == "real"]
    found = sum(c["verdict"] == SUPPORTED and bool(c["right_sign"]) for c in real)
    recall = found / len(real) if real else None
    per_limit = {}
    for limit in VIF_GRID:
        key = f"{limit:g}"
        signals = sum(len(t["flagged"][key]) for t in lines)
        per_limit[key] = {
            "false_claims": _cell(false_tables, len(nulls), false_claim_limit(len(nulls)), True)
            if nulls
            else None,
            "recall": {"count": found, "total": len(real), "share": recall},
            "signals": signals,
            "signals_per_table": signals / len(lines) if lines else None,
        }
    return {"null_tables": len(nulls), "planted_tables": len(planted), "limits": per_limit}


def vif_bars(stats: Mapping[str, Any], limit: float) -> dict[str, Any]:
    """The two bars at ``limit``: the false claims within their hard limit, and recall at most
    ``RECALL_GAP`` below the best value of the grid."""
    own = stats["limits"][f"{limit:g}"]
    best = max(
        (
            v["recall"]["share"]
            for v in stats["limits"].values()
            if v["recall"]["share"] is not None
        ),
        default=None,
    )
    recall = own["recall"]
    gap = None if best is None or recall["share"] is None else best - recall["share"]
    return {
        "A_false_claims": own["false_claims"],
        "B_recall": {
            **recall,
            "best": best,
            "gap": gap,
            "limit": RECALL_GAP,
            "passed": None if gap is None else gap <= RECALL_GAP + 1e-12,
        },
        "signals": own["signals"],
    }


def vif_choice(stats: Mapping[str, Any]) -> float | None:
    """The value that passes both bars and raises the fewest signals; the lowest on a tie. None when
    no value passes."""
    passing = [
        limit
        for limit in VIF_GRID
        if all(_ok(bar) for key, bar in vif_bars(stats, limit).items() if key != "signals")
    ]
    return min(passing, key=lambda v: (stats["limits"][f"{v:g}"]["signals"], v), default=None)


# -- rehearsal_permutations ----------------------------------------------------------------------

TWIN_ROWS = 300
#: The twin kinds, each with its model family, whether a misfit is planted, and the reference and
#: event level of its program.
TWINS: dict[str, dict[str, Any]] = {
    "wrong_family": {
        "family": "mean_difference",
        "misfit": True,
        "reference": "No",
        "event": None,
    },
    "heavy_tail": {"family": "linear_regression", "misfit": True, "reference": None, "event": None},
    "separation": {
        "family": "logistic_regression",
        "misfit": True,
        "reference": "No",
        "event": "Yes",
    },
    "clean_linear": {
        "family": "linear_regression",
        "misfit": False,
        "reference": None,
        "event": None,
    },
    "clean_difference": {
        "family": "mean_difference",
        "misfit": False,
        "reference": "No",
        "event": None,
    },
    "clean_logistic": {
        "family": "logistic_regression",
        "misfit": False,
        "reference": None,
        "event": "Yes",
    },
}
#: Keys that name an estimate of a relation; a rehearsal result holds none.
ESTIMATE_KEYS = frozenset(
    {"estimate", "value", "ci_low", "ci_high", "p_value", "theta", "effect", "se", "slope", "coef"}
)


def _yes_no(flags: np.ndarray) -> np.ndarray:
    return np.where(flags, "Yes", "No").astype(object)


def draw_twin(kind: str, n: int, seed: int) -> pd.DataFrame:
    """A twin of ``n`` rows with columns ``x`` (the exposure) and ``y`` (the outcome). Every twin
    holds a weak real relation, which the rehearsal scrambles away.

    - ``wrong_family``: a rare binary exposure (8%) and a heavily skewed outcome, read as a
      difference of means.
    - ``heavy_tail``: an exposure and an outcome that are both log-normal with a log spread of 2.
    - ``separation``: a rare exposure (3%) and a rare event (4%) in a logistic regression.
    - the clean twins: normal columns, a balanced binary exposure, a common event."""
    rng = np.random.default_rng(seed)
    if kind == "wrong_family":
        x = rng.random(n) < 0.08
        return pd.DataFrame({"x": _yes_no(x), "y": rng.lognormal(0, 2.0, n) * (1 + 0.2 * x)})
    if kind == "heavy_tail":
        x = rng.lognormal(0, 2.0, n)
        return pd.DataFrame({"x": x, "y": rng.lognormal(0, 2.0, n) + 0.2 * x})
    if kind == "separation":
        return pd.DataFrame(
            {"x": _yes_no(rng.random(n) < 0.03), "y": _yes_no(rng.random(n) < 0.04)}
        )
    if kind == "clean_linear":
        x = rng.normal(size=n)
        return pd.DataFrame({"x": x, "y": 0.2 * x + rng.normal(size=n)})
    if kind == "clean_difference":
        x = rng.random(n) < 0.5
        return pd.DataFrame({"x": _yes_no(x), "y": 0.2 * x + rng.normal(size=n)})
    if kind == "clean_logistic":
        x = rng.normal(size=n)
        return pd.DataFrame({"x": x, "y": _yes_no(rng.random(n) < 1 / (1 + np.exp(0.8 - 0.2 * x)))})
    raise ValueError(f"unknown twin kind {kind!r}")


def _program(kind: str) -> IndexedExperiment:
    spec = TWINS[kind]
    return IndexedExperiment(
        experiment_id="E-twin",
        type="analysis",
        hypothesis_ids=["H1"],
        datasets=["D1"],
        baselines=[],
        metrics=[],
        controls=[],
        plan_section="rehearsal",
        family=spec["family"],
        outcome=["y"],
        exposure=["x"],
        reference_level=spec["reference"],
        event_level=spec["event"],
        rows="all",
    )


def holds_estimate(value: Any, real: float | None) -> bool:
    """Whether ``value`` (a rehearsal result) holds an estimate of the relation: a key that names an
    estimate, or a number equal to ``real``, the estimate on the unscrambled twin."""
    if isinstance(value, Mapping):
        return any(str(k) in ESTIMATE_KEYS or holds_estimate(v, real) for k, v in value.items())
    if isinstance(value, list | tuple):
        return any(holds_estimate(v, real) for v in value)
    if isinstance(value, float) and real is not None:
        return abs(value - real) <= 1e-9 * max(1.0, abs(real))
    return False


def run_rehearsal(seed: int, kind: str) -> dict[str, Any]:
    """The rehearsal of one twin at every value of the grid: whether it flags a misfit, the wall
    time, and whether the result holds an estimate (with two positive controls, a result that is
    given a key that names an estimate and one that is given the real estimate)."""
    program = _program(kind)
    twin = draw_twin(kind, TWIN_ROWS, seed)
    card = _card(twin, twin_rows(twin), _digest(f"twin:{kind}"))
    analysis = prepare(program, card, twin, seed)
    real = None
    if not isinstance(analysis, str):
        result = estimate_program(analysis)
        real = None if isinstance(result, str) else float(result.value)
    runs: dict[str, Any] = {}
    for permutations in REHEARSAL_GRID:
        started = time.perf_counter()
        found = rehearse(
            program,
            card,
            lambda size, s, kind=kind: draw_twin(kind, size, s),
            TWIN_ROWS,
            permutations,
            ALPHA,
            seed,
        )
        seconds = time.perf_counter() - started
        controls = [holds_estimate({**found, "estimate": 0.5}, real)]
        if real is not None:
            controls.append(holds_estimate({**found, "note": real}, real))
        runs[str(permutations)] = {
            "flagged": bool(found["misfit"]),
            "seconds": round(seconds, 3),
            "rejections": found["rejections"],
            "failed": found["failed"],
            "leak": holds_estimate(found, real),
            "controls": controls,
        }
    return {
        "knob": "rehearsal",
        "seed": seed,
        "kind": kind,
        "misfit": TWINS[kind]["misfit"],
        "real": real,
        "runs": runs,
    }


def twin_rows(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """The dictionary rows of a twin: ``x`` the exposure, ``y`` the outcome."""
    return dictionary_of(frame, ("x",), ("y",), before=())


def rehearsal_stats(lines: list[dict[str, Any]]) -> dict[str, Any]:
    """The three bars at every value of the grid, the detection by kind, and the mean wall time of
    a rehearsal."""
    out: dict[str, Any] = {}
    bad = [t for t in lines if t["misfit"]]
    clean = [t for t in lines if not t["misfit"]]
    for permutations in REHEARSAL_GRID:
        key = str(permutations)
        runs_bad = [t["runs"][key] for t in bad]
        runs_clean = [t["runs"][key] for t in clean]
        every = [t["runs"][key] for t in lines]
        controls = [c for r in every for c in r["controls"]]
        by_kind = {}
        for kind, spec in TWINS.items():
            if spec["misfit"]:
                of_kind = [t["runs"][key]["flagged"] for t in lines if t["kind"] == kind]
                by_kind[kind] = {"count": sum(of_kind), "total": len(of_kind)}
        out[key] = {
            "A_detection": _cell(sum(r["flagged"] for r in runs_bad), len(runs_bad), 0.8, False),
            "B_false_misfit": _cell(
                sum(r["flagged"] for r in runs_clean), len(runs_clean), FALSE_MISFIT_MAX, True
            ),
            "C_no_estimate": {
                "leaks": sum(r["leak"] for r in every),
                "total": len(every),
                "controls_found": sum(controls),
                "controls": len(controls),
                "passed": (
                    bool(every)
                    and not any(r["leak"] for r in every)
                    and all(controls)
                    and len(controls) > 0
                ),
            },
            "by_kind": by_kind,
            "seconds_per_rehearsal": (
                sum(r["seconds"] for r in every) / len(every) if every else None
            ),
        }
    return out


def rehearsal_passes(stats: Mapping[str, Any], permutations: int) -> bool:
    own = stats[str(permutations)]
    return _ok(own["A_detection"]) and _ok(own["B_false_misfit"]) and own["C_no_estimate"]["passed"]


def rehearsal_choice(stats: Mapping[str, Any]) -> int | None:
    """The smallest value of the grid that passes all three bars; None when none does."""
    return next((n for n in REHEARSAL_GRID if rehearsal_passes(stats, n)), None)


# -- reserve_fraction ----------------------------------------------------------------------------

#: The rows of a table: the smallest round number that leaves the confirmation part at least the
#: rows the split needs for the largest fraction of the grid.
RESERVE_ROWS = 1200
MAIN_EXPOSURE, MAIN_OUTCOME = "physio_hours", NUMERIC_OUTCOME
#: The candidate that the table plants: an exposure with a real effect on the main outcome.
CANDIDATE = "rehab_sessions"
_DATASET_DEFAULTS = {
    "exploration_fraction": 0.3,
    "min_rows": 200,
    "effect_size": 0.2,
    "alpha": 0.05,
    "power": 0.8,
}


@contextmanager
def _split(fractions: Mapping[str, float]) -> Iterator[None]:
    """Have ``gate_run`` split the rows into ``fractions`` for the length of the block."""
    held = dict(gate_run.FRACTIONS)
    gate_run.FRACTIONS.clear()
    gate_run.FRACTIONS.update(fractions)
    try:
        yield
    finally:
        gate_run.FRACTIONS.clear()
        gate_run.FRACTIONS.update(held)


def _scan_and_confirm(
    frame: pd.DataFrame,
    rows: list[dict[str, Any]],
    labels: np.ndarray,
    adjust: list[str],
    settings: ExecutionSettings,
) -> dict[str, Any]:
    """The exposure screen on the confirmation rows (the split has no exploration rows) and the
    reserve test of each card, with the screen's and the test's own functions: a card is a pair
    outside the plan whose Benjamini-Hochberg adjusted p is at most the level and whose interval
    reaches the margin; its test on the reserve rows multiplies the one-sided p by the family of the
    cards, and a card that passes with the signs agreeing has the reserve tier."""
    snapshot = DatasetSnapshot(
        id="calibration", version=1, dictionary=rows, timeline=timeline_of_rows(rows)
    )
    exposures = candidate_exposures(snapshot, frame, [MAIN_OUTCOME], None)
    exposures.pop(MAIN_EXPOSURE, None)
    scan = frame.loc[labels == CONFIRMATION]
    tests = []
    for name, one in exposures.items():
        kept = [c for c in adjust if c != name]
        found = fit_pair(
            scan,
            exposure=name,
            outcome=MAIN_OUTCOME,
            one=one,
            adjust=kept,
            categorical=set(),
            cluster=None,
            min_rows=settings.scan_min_rows,
            min_cell=settings.min_cell,
        )
        if found is not None:
            tests.append({"exposure": name, "one": one, "adjust": kept, **found})
    if not tests:
        return {"cards": []}
    q = stats.false_discovery_control([t["p_value"] for t in tests], method="bh")
    level = level_of(settings.scan_fdr, 0)
    cards = sorted(
        (
            t
            for t, adjusted in zip(tests, q, strict=True)
            if adjusted <= level and reaches_margin(t, settings.scan_margin)
        ),
        key=lambda t: (t["p_value"], t["exposure"]),
    )[: settings.explore_max_candidates]
    family = max(settings.explore_max_candidates, 1)
    reserve = frame.loc[labels == RESERVE]
    out = []
    for card in cards:
        tier = None
        if len(reserve):
            found = fit_pair(
                reserve,
                exposure=card["exposure"],
                outcome=MAIN_OUTCOME,
                one=card["one"],
                adjust=card["adjust"],
                categorical=set(),
                cluster=None,
                min_rows=settings.scan_min_rows,
                min_cell=settings.min_cell,
            )
            if found is not None:
                direction = "positive" if card["estimate"] > 0 else "negative"
                test = one_sided(found, direction)
                if min(1.0, test["p_one_sided"] * family) < ALPHA and test["sign_agrees"]:
                    tier = RESERVE_TIER
        out.append({"exposure": card["exposure"], "tier": tier})
    return {"cards": out}


def run_reserve(seed: int, null: bool) -> dict[str, Any]:
    """For each fraction of the grid: the split of the dataset stage, the verdict of the main claim
    on the confirmation rows, and the cards of the screen with their tier."""
    frame, _ = generate(seed, RESERVE_ROWS, null=null, variant=BASE)
    main = frame[[KEY_COLUMN, *_BEFORE, MAIN_EXPOSURE, MAIN_OUTCOME]]
    main_rows = dictionary_of(main, (MAIN_EXPOSURE,), (MAIN_OUTCOME,))
    scan_rows = dictionary_of(frame, EXPOSURES, (NUMERIC_OUTCOME, BINARY_OUTCOME))
    complete = int(main[[MAIN_EXPOSURE, MAIN_OUTCOME]].dropna().shape[0])
    settings = ExecutionSettings()
    name = f"reserve:{seed}:{null}"
    fractions_found: dict[str, Any] = {}
    for fraction in RESERVE_GRID:
        decision = decide_split(
            len(frame), complete, False, _DATASET_DEFAULTS["exploration_fraction"], fraction,
            _DATASET_DEFAULTS["min_rows"], _DATASET_DEFAULTS["effect_size"],
            _DATASET_DEFAULTS["alpha"], _DATASET_DEFAULTS["power"],
        )  # fmt: skip
        with _split(decision.fractions):
            setup = _setup(main, main_rows, name)
            record = analyse(main, main_rows, name, setup)[0]
            labels = split_labels(len(frame), _digest(name), decision.fractions, None, frame)
        cards = _scan_and_confirm(frame, scan_rows, labels, list(record["covariates"]), settings)
        fractions_found[f"{fraction:g}"] = {
            "split": decision.kind.value,
            "confirmation_rows": int((labels == CONFIRMATION).sum()),
            "reserve_rows": int((labels == RESERVE).sum()),
            "verdict": record["verdict"],
            "right_sign": record["estimate"] is not None and record["estimate"] > 0,
            "cards": cards["cards"],
        }
    return {"knob": "reserve", "seed": seed, "null": null, "fractions": fractions_found}


def reserve_stats(lines: list[dict[str, Any]]) -> dict[str, Any]:
    """The three bars at every fraction of the grid."""
    nulls = [t for t in lines if t["null"]]
    planted = [t for t in lines if not t["null"]]
    out = {}
    for fraction in RESERVE_GRID:
        key = f"{fraction:g}"
        power = sum(
            t["fractions"][key]["verdict"] == SUPPORTED and t["fractions"][key]["right_sign"]
            for t in planted
        )
        confirmed = sum(
            any(
                c["exposure"] == CANDIDATE and c["tier"] == RESERVE_TIER
                for c in t["fractions"][key]["cards"]
            )
            for t in planted
        )
        false_tables = sum(t["fractions"][key]["verdict"] == SUPPORTED for t in nulls)
        false_cards = sum(
            any(c["tier"] == RESERVE_TIER for c in t["fractions"][key]["cards"]) for t in nulls
        )
        out[key] = {
            "A_power": _cell(power, len(planted), POWER_MIN, False),
            "B_candidate": _cell(confirmed, len(planted), CANDIDATE_MIN, False),
            "C_false_claims": _cell(false_tables, len(nulls), false_claim_limit(len(nulls)), True)
            if nulls
            else _cell(0, 0, 0.0, True),
            "report_only": {
                "null_tables_with_reserve_card": {"count": false_cards, "total": len(nulls)},
                "splits": {
                    kind: sum(t["fractions"][key]["split"] == kind for t in lines)
                    for kind in {t["fractions"][key]["split"] for t in lines}
                },
            },
        }
    return out


def reserve_passes(stats: Mapping[str, Any], fraction: float) -> bool:
    own = stats[f"{fraction:g}"]
    return _ok(own["A_power"]) and _ok(own["B_candidate"]) and _ok(own["C_false_claims"])


def reserve_choice(stats: Mapping[str, Any]) -> float | None:
    """The smallest fraction that passes all three bars; None when none does."""
    return next((f for f in RESERVE_GRID if reserve_passes(stats, f)), None)


# -- the run and the score -----------------------------------------------------------------------


def _key(line: Mapping[str, Any]) -> tuple[Any, ...]:
    return (line["seed"], line.get("null"), line.get("kind"))


def _jobs(
    knob: str, seeds: range
) -> Iterator[tuple[tuple[Any, ...], Callable[[], dict[str, Any]]]]:
    for seed in seeds:
        if knob == "rehearsal":
            for kind in TWINS:
                yield (seed, None, kind), lambda s=seed, k=kind: run_rehearsal(s, k)
        else:
            run = run_vif if knob == "vif" else run_reserve
            for null in (False, True):
                yield (seed, null, None), lambda s=seed, n=null, r=run: r(s, n)


def load(path: Path) -> list[dict[str, Any]]:
    """The saved lines of a file; a last line cut by a stop is skipped."""
    lines = []
    for text in path.read_text(encoding="utf-8").splitlines() if path.exists() else []:
        try:
            lines.append(json.loads(text))
        except ValueError:
            continue
    return lines


def _run(args: argparse.Namespace) -> int:
    first, count = SETS[args.set]
    saved = load(args.out)
    done = {_key(line) for line in saved}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    started, written = time.perf_counter(), len(saved)
    with args.out.open("a", encoding="utf-8") as out:
        for key, job in _jobs(args.knob, range(first, first + count)):
            if key in done:
                continue
            out.write(json.dumps(job(), default=str) + "\n")
            out.flush()
            written += 1
            gc.collect()
            if written % 10 == 0:
                _log(f"{written} lines, {time.perf_counter() - started:.0f} s")
    _log(f"{written} lines saved in {args.out}, {time.perf_counter() - started:.0f} s")
    return 0


def _pct(cell: Mapping[str, Any], at_most: bool) -> str:
    mark = {True: "pass", False: "FAIL", None: "n/a"}[cell["passed"]]
    share = "n/a" if cell["share"] is None else f"{100 * cell['share']:.1f}%"
    sign = "<=" if at_most else ">="
    return f"{cell['count']}/{cell['total']} {share} ({sign}{100 * cell['limit']:.1f}%) {mark}"


def _vif_text(stats: Mapping[str, Any], chosen: float | None, title: str) -> list[str]:
    lines = [f"{title}: {stats['null_tables']} null, {stats['planted_tables']} planted tables"]
    for limit in VIF_GRID:
        bars = vif_bars(stats, limit)
        recall = bars["B_recall"]
        per_table = stats["limits"][f"{limit:g}"]["signals_per_table"]
        share = "n/a" if recall["share"] is None else f"{100 * recall['share']:.1f}%"
        gap = "n/a" if recall["gap"] is None else f"{100 * recall['gap']:.1f} points"
        mark = {True: "pass", False: "FAIL", None: "n/a"}[recall["passed"]]
        lines += [
            f"  vif {limit:g}:",
            "    A false claims "
            + (_pct(bars["A_false_claims"], True) if bars["A_false_claims"] else "n/a"),
            f"    B recall {recall['count']}/{recall['total']} {share}, {gap} below the best "
            f"(<={100 * RECALL_GAP:.0f} points) {mark}",
            f"    signals {bars['signals']} ({per_table:.2f} per table)",
        ]
    lines.append(f"  picked: {chosen if chosen is not None else 'none passes'}")
    return lines


def _rehearsal_text(stats: Mapping[str, Any], chosen: int | None, title: str) -> list[str]:
    lines = [title]
    for n in REHEARSAL_GRID:
        own = stats[str(n)]
        c = own["C_no_estimate"]
        kinds = ", ".join(f"{k} {v['count']}/{v['total']}" for k, v in own["by_kind"].items())
        lines += [
            f"  permutations {n}:",
            f"    A detection {_pct(own['A_detection'], False)} ({kinds})",
            f"    B false misfit {_pct(own['B_false_misfit'], True)}",
            f"    C no estimate: {c['leaks']}/{c['total']} results hold an estimate; positive "
            f"controls found {c['controls_found']}/{c['controls']} "
            f"{'pass' if c['passed'] else 'FAIL'}",
            f"    wall time {own['seconds_per_rehearsal']:.3f} s per rehearsal",
        ]
    lines.append(f"  picked: {chosen if chosen is not None else 'none passes'}")
    return lines


def _reserve_text(stats: Mapping[str, Any], chosen: float | None, title: str) -> list[str]:
    lines = [title]
    for fraction in RESERVE_GRID:
        own = stats[f"{fraction:g}"]
        only = own["report_only"]
        cards = only["null_tables_with_reserve_card"]
        lines += [
            f"  reserve_fraction {fraction:g}:",
            f"    A main effect power {_pct(own['A_power'], False)}",
            f"    B planted candidate confirmed {_pct(own['B_candidate'], False)}",
            f"    C false claims {_pct(own['C_false_claims'], True)}",
            f"    report only: null tables with a reserve-tier card {cards['count']}/"
            f"{cards['total']}; splits {only['splits']}",
        ]
    lines.append(f"  picked: {chosen if chosen is not None else 'none passes'}")
    return lines


def score_text(knob: str, dev: list[dict[str, Any]], confirm: list[dict[str, Any]] | None) -> str:
    """The bars of the dev grid and the value they pick; with ``confirm``, the bars of that value
    on the confirm seeds and whether the default changes."""
    stats_of, choice_of, text_of = {
        "vif": (vif_stats, vif_choice, _vif_text),
        "rehearsal": (rehearsal_stats, rehearsal_choice, _rehearsal_text),
        "reserve": (reserve_stats, reserve_choice, _reserve_text),
    }[knob]
    dev_stats = stats_of(dev)
    chosen = choice_of(dev_stats)
    lines = [f"== {knob}: current default {CURRENT[knob]}"]
    lines += text_of(dev_stats, chosen, "dev seeds 17000-17099")
    if confirm is not None:
        confirm_stats = stats_of(confirm)
        lines += text_of(confirm_stats, chosen, "confirm seeds 18000-18199 (chosen value on dev)")
        if chosen is None:
            lines.append("result: no value passed on dev; the default stays")
        else:
            held = _confirmed(knob, confirm_stats, chosen)
            lines.append(
                f"result: {chosen} {'passes' if held else 'FAILS'} its bars on the confirm seeds; "
                f"the default {'becomes ' + str(chosen) if held else 'stays ' + str(CURRENT[knob])}"
            )
    return "\n".join(lines)


def _confirmed(knob: str, stats: Mapping[str, Any], chosen: float) -> bool:
    """Whether the chosen value passes every bar on the confirm seeds."""
    if knob == "vif":
        return all(_ok(bar) for k, bar in vif_bars(stats, chosen).items() if k != "signals")
    if knob == "rehearsal":
        return rehearsal_passes(stats, int(chosen))
    return reserve_passes(stats, chosen)


def _score(args: argparse.Namespace) -> int:
    dev = load(args.dev)
    confirm = load(args.confirm) if args.confirm else None
    print(score_text(args.knob, dev, confirm))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="logos_eval.calibrate", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run a knob on a seed set and save one line per job")
    run.add_argument("knob", choices=sorted(CURRENT))
    run.add_argument("--set", choices=sorted(SETS), required=True, help="the seeds to use")
    run.add_argument("--out", type=Path, required=True, help="the JSONL file")
    run.set_defaults(handler=_run)
    score = commands.add_parser("score", help="print the bars of the saved lines")
    score.add_argument("knob", choices=sorted(CURRENT))
    score.add_argument("--dev", type=Path, required=True)
    score.add_argument("--confirm", type=Path)
    score.set_defaults(handler=_score)
    args = parser.parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
