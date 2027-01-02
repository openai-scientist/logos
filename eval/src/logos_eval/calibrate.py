"""How often the platform's statistics conclude something false, with no model called.

A plan is locked by Design's own ``fill``, its run is the platform's own harness and scorer, and
its conclusion is read by Execution's own ``read_family``. Only the data are ours: rows drawn
again from a public table, an outcome drawn from a model we wrote down, so the true difference is
known. Each cell of ``CELLS`` repeats that many times and counts:

- false conclusions, each held against the 2.5% its test promises, where it is hardest: at a true
  difference of 0, and exactly at the margin;
- how often the interval holds the truth, against the 95% it promises;
- how often a true difference is found, beside the power Design promised when it locked the plan.

What is true, by what the plan reads:

- groups: the difference in the population the rows are drawn from, fixed by us;
- models on the sealed rows: what the two fitted models score in the population, computed from
  what is expected of each of many rows the platform never sees, never from drawn outcomes, so the
  truth has no noise of its own (``population``); 0 when no column says anything of the outcome,
  since every model is then worth the same in ROC AUC and average precision. A bootstrap of the
  sealed rows speaks of these fitted models, not of the ones another training set would give;
- models on the folds of the development rows: 0 when no column says anything of the outcome;
  with a signal, unknown, and only the spread is read.

Each comparison reports the false conclusions and the wrong answers, the coverage with the misses
on each side, the bias of the estimate and the spread of the estimates beside the spread the
intervals imply, each with its Monte Carlo error (Morris, White & Crowther 2019).

Two cells leave out on purpose a fact the platform needs (rows that repeat their unit): they must
come out wrong, or this code could not see a fault."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import math
import os
import runpy
import subprocess
import tempfile
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from logos_eval import plant, tables, truth

Json = dict[str, Any]
RAW = tables.CACHE / "calibration"
KEPT = tables.ROOT / "eval" / "calibration.jsonl"
#: rows the platform never sees, on which two fitted models are compared to know the truth
MORE = 60_000
#: what one test may get wrong, and what one study may
TEST, STUDY, COVERAGE = 0.025, 0.05, 0.95
#: a count this unlikely under the promised rate is a finding (there are about a hundred counts)
RARE = 0.001
#: the share of rows that say yes in the rare table
RARE_SHARE = 0.03
WORKERS = 5
#: bootstrap draws of one study, as the platform takes them. With 500 an end of an interval of
#: average precision on 200 rows moved by 0.014 against 2000 in the same study: not only noise
#: around the same ends, so the bench takes what the platform takes
BOOTSTRAP = 2000


@dataclass(frozen=True)
class Cell:
    name: str
    table: str  # bank, rare (Bank with 3% saying yes), wine, concrete, or skewed
    margin: float
    rows: int  # the rows the confirmation reads
    #: groups: the true difference, in margins
    true: float = 0.0
    share: float = 0.5  # of the rows in the first group
    skew: float = 1.5  # the spread of the log of a skewed outcome
    adjust: tuple[str, ...] = ()
    hypotheses: int = 1
    #: how many units the rows repeat, and whether the platform is told
    units: int = 0
    told: bool = True
    #: models read by RMSE: how unequal the units are (the spread of the log of their own error)
    uneven: float = 0.0
    #: a subgroup of this many levels, declared in the plan, with one effect in them all
    levels: int = 0
    #: models: what is compared, read by which metric, learned on how many rows
    models: tuple[str, ...] = ()
    nested: bool = False
    metric: str = ""
    learn: int = 0
    signal: bool = False
    ordered: bool = False
    part: str = "sealed"
    #: rows only the bench reads, to know what the fitted models are worth
    more: int = MORE
    #: the share of outcomes lost, and how: "random" (MCAR), or "by_outcome" (in the first group
    #: the larger the outcome the likelier it is lost; the second loses at random, as many)
    missing: float = 0.0
    missing_by: str = "random"
    #: models searched for their settings inside each training fold, as the standard does
    tuned: bool = False
    draws: int = 2000
    must_fail: bool = False

    @property
    def groups(self) -> bool:
        return not (self.models or self.nested)


def _cells() -> list[Cell]:
    at = {"none": 0.0, "half": 0.5, "margin": 1.0, "double": 2.0}
    found = [
        Cell(f"bank-{n}-{name}", "bank", 0.02, n, true=t)
        for n in (300, 1000, 8238)
        for name, t in at.items()
    ]
    adjust = ("age", "job", "poutcome", "euribor3m")
    found += [
        Cell(f"bank-adjusted-{n}-{name}", "bank", 0.02, n, true=at[name], adjust=adjust, draws=d)
        for n, d in ((1000, 2000), (8238, 1000))
        for name in ("none", "margin")
    ]
    found += [
        Cell(f"{table}-{name}", table, m, n, true=at[name])
        for table, m, n in (("wine", 0.03, 1300), ("concrete", 3.0, 206))
        for name in ("none", "margin", "double")
    ]
    mix = ("Cement", "Age")
    found += [
        Cell(f"concrete-adjusted-{name}", "concrete", 3.0, 206, true=at[name], adjust=mix)
        for name in ("none", "margin")
    ]
    found += [
        Cell(f"skewed-few-{name}", "skewed", 1.0, 200, true=at[name], share=0.1)
        for name in ("none", "margin")
    ]
    # where a skew starts to matter: a milder spread, a less unequal split
    found += [
        Cell(f"skewed-{s:g}-{share:g}-none", "skewed", 1.0, 200, share=share, skew=s)
        for s in (0.5, 1.0)
        for share in (0.1, 0.25)
    ]
    # where a person chooses a size: about 80% promised on a skewed outcome
    found += [
        Cell(f"skewed-1-{share:g}-{n}-margin", "skewed", 1.0, n, true=1.0, share=share, skew=1.0)
        for share, n in ((0.5, 120), (0.25, 200))
    ]
    found += [
        Cell(f"units-{u}-{name}", "concrete", 3.0, 600, true=at[name], units=u)
        for u in (12, 40)
        for name in ("none", "margin")
    ]
    found.append(Cell("units-40-not-told", "concrete", 3.0, 600, units=40, told=False,
                      must_fail=True))  # fmt: skip
    found += [
        Cell(f"family-of-3-{name}", "concrete", 3.0, 400, true=at[name], hypotheses=3)
        for name in ("none", "margin")
    ]
    two = ("constant", "logistic_regression")
    # a null cell reads a false rate: 2000 studies see one from about 3.5% (400 from 5.3%, 200
    # from 7%). A study on 8238 rows takes 37 s with 2000 bootstrap draws: those stay at 200
    for n, learn in ((200, 800), (1000, 3000), (8238, 8000)):
        d, null = (400, 2000) if n < 5000 else (200, 200)
        found += [
            Cell(f"models-null-auc-{n}", "bank", 0.02, n, models=two, metric="roc_auc",
                 learn=learn, draws=null),
            Cell(f"models-null-ap-{n}", "bank", 0.02, n, models=two, metric="average_precision",
                 learn=learn, draws=null),
            Cell(f"models-signal-ap-{n}", "bank", 0.02, n, models=two,
                 metric="average_precision", learn=learn, signal=True, draws=d),
        ]  # fmt: skip
    found += [
        Cell("models-nested-noise", "bank", 0.02, 1000, nested=True, metric="roc_auc", learn=3000,
             signal=True, draws=400),
        Cell("models-menu", "bank", 0.02, 1000, models=("menu",), metric="average_precision",
             learn=3000, signal=True, draws=400),
        Cell("models-rmse", "concrete", 1.0, 206, models=("constant", "linear_regression"),
             metric="rmse", learn=824, draws=400),
        Cell("models-units", "bank", 0.02, 1000, models=two, metric="roc_auc", learn=3000,
             units=100, draws=400),
        # few units: a percentile interval alone missed the truth in 8% of simulated studies of 10
        Cell("models-units-10", "bank", 0.02, 1000, models=two, metric="roc_auc", learn=3000,
             units=10, draws=1000),
        Cell("models-units-not-told", "bank", 0.02, 1000, models=two, metric="roc_auc",
             learn=3000, units=100, told=False, draws=400, must_fail=True),
        Cell("folds-null", "bank", 0.02, 0, models=two, metric="roc_auc", learn=1000,
             part="development", draws=400),
        Cell("folds-signal", "bank", 0.02, 0, models=two, metric="average_precision", learn=1000,
             signal=True, part="development", draws=400),
        Cell("origins-null", "bank", 0.02, 0, models=two, metric="roc_auc", learn=3000,
             ordered=True, part="development", draws=400),
        Cell("origins-signal", "bank", 0.02, 0, models=two, metric="average_precision",
             learn=3000, signal=True, ordered=True, part="development", draws=400),
    ]  # fmt: skip
    # a rare outcome: a few positives in each group, or among the rows that confirm
    found += [
        Cell(f"rare-{n}-{name}", "rare", 0.01, n, true=at[name])
        for n in (300, 1000)
        for name in ("none", "margin")
    ]
    found += [
        Cell("models-rare-null-auc-1000", "rare", 0.02, 1000, models=two, metric="roc_auc",
             learn=3000, draws=2000),
        Cell("models-rare-null-ap-1000", "rare", 0.02, 1000, models=two,
             metric="average_precision", learn=3000, draws=2000),
        Cell("models-rare-signal-ap-1000", "rare", 0.02, 1000, models=two,
             metric="average_precision", learn=3000, signal=True, draws=400),
    ]  # fmt: skip
    # outcomes lost: at random the rows left still estimate the difference; lost by their own
    # value in one group they do not, and nothing in the rows that are left shows it
    found += [
        Cell(f"concrete-missing-random-{name}", "concrete", 3.0, 206, true=at[name], missing=0.3)
        for name in ("none", "margin")
    ]
    found.append(Cell("concrete-missing-by-outcome-none", "concrete", 3.0, 206, missing=0.3,
                      missing_by="by_outcome", must_fail=True))  # fmt: skip
    # a declared subgroup in which the effect is the same: the test of the difference between its
    # levels may find one in 5% of studies, also where every unit has rows in each level
    found += [
        Cell("subgroup-rows", "concrete", 3.0, 400, true=1.0, levels=3),
        Cell("subgroup-shared-units", "concrete", 3.0, 600, true=1.0, units=12, levels=3),
        Cell("subgroup-models-auc", "bank", 0.02, 1000, models=two, metric="roc_auc", learn=3000,
             signal=True, levels=3, draws=400),
    ]  # fmt: skip
    # a few units err far more than the rest
    found += [
        Cell(f"models-uneven-units-{u}", "concrete", 1.0, 600, metric="rmse", learn=1800,
             models=("constant", "linear_regression"), units=u, uneven=0.7, draws=1000)
        for u in (12, 30)
    ]
    # settings searched inside each training fold: the folds' difference stays honest
    found += [
        Cell("folds-tuned-null", "bank", 0.02, 0, models=two, metric="roc_auc", learn=1000,
             part="development", tuned=True, draws=400),
        Cell("models-tuned-signal-ap-1000", "bank", 0.02, 1000, models=two,
             metric="average_precision", learn=3000, signal=True, tuned=True, draws=400),
    ]  # fmt: skip
    return found


CELLS = {c.name: c for c in _cells()}


# ---- the population ----------------------------------------------------------------------------


@dataclass(frozen=True)
class World:
    """Rows to draw from, and what to expect of the outcome of each."""

    frame: pd.DataFrame
    p: np.ndarray | None = None  # the probability of "yes"
    mean: np.ndarray | None = None
    sd: float = 0.0


@cache
def world(table: str) -> World:
    if table == "skewed":  # a few large values carry the mean
        return World(pd.DataFrame({"x": np.arange(1000)}), mean=np.zeros(1000), sd=-1.0)
    if table == "rare":  # Bank with its odds lowered so that RARE_SHARE of the rows say yes
        from scipy.optimize import brentq

        p = world("bank").p
        assert p is not None
        lowered = lambda e: plant._expit(plant._logit(p) + e).mean() - RARE_SHARE  # noqa: E731
        return World(world("bank").frame, p=plant._expit(plant._logit(p) + brentq(lowered, -10, 5)))
    case = {"bank": "bank_signal", "wine": "wine_grades", "concrete": "concrete_signal"}[table]
    outcome = plant.spec_of(case)["outcome"]
    raw, _ = tables.load(plant.spec_of(case)["table"])
    known = plant._fitted(raw, outcome)
    frame = raw.drop(columns=[outcome["column"], *outcome.get("drop_from_model", [])])
    typed = {c: pd.to_numeric(frame[c], errors="coerce") for c in frame.columns}
    frame = frame.assign(**{c: v for c, v in typed.items() if v.notna().all()})
    if "mean" in known:
        return World(frame, mean=known["mean"].to_numpy(), sd=float(known["sd"].iloc[0]))
    return World(frame, p=known[f"p:{outcome.get('raised') or outcome['positive']}"].to_numpy())


@cache
def _lift(table: str, difference: float) -> float:
    """The log odds that raise the mean probability of the whole population by ``difference``."""
    from scipy.optimize import brentq

    p = world(table).p
    assert p is not None
    raised = lambda e: plant._expit(plant._logit(p) + e).mean() - p.mean()  # noqa: E731
    return float(brentq(lambda e: raised(e) - difference, -5, 5)) if difference else 0.0


def group_rows(cell: Cell, rng: np.random.Generator) -> pd.DataFrame:
    """The rows of a comparison of groups: each group assigned at random, its effect known."""
    w = world(cell.table)
    n = cell.rows
    at = rng.integers(0, len(w.frame), n)
    made = w.frame.iloc[at].reset_index(drop=True)
    unit = np.arange(n) * cell.units // n if cell.units else None
    sides = []
    for h in range(cell.hypotheses):
        if unit is None:
            side = rng.random(n) < cell.share
        else:  # the unit is what is assigned, as many on each side
            side = rng.permutation(np.arange(cell.units) % 2 == 0)[unit]
        sides.append(side)
        made[f"g{h + 1}"] = np.where(side, "a", "b")
    effect = cell.true * cell.margin
    if unit is not None:
        made["unit"] = [f"u{u}" for u in unit]
    if w.p is not None:
        if cell.hypotheses > 1 or unit is not None or cell.missing:
            # a lift on the log odds gives each group the risk difference asked only alone
            raise ValueError(
                "a binary outcome is drawn for one hypothesis of independent rows, none lost"
            )
        lift = _lift(cell.table, effect) * sides[0]
        yes = rng.random(n) < plant._expit(plant._logit(w.p[at]) + lift)
        made["y"] = np.where(yes, "yes", "no")
        return made
    assert w.mean is not None
    noise = np.exp(rng.normal(0, cell.skew, n)) if w.sd < 0 else rng.normal(0, w.sd, n)
    made["y"] = w.mean[at] + noise + effect * np.sum(sides, axis=0)
    if unit is not None:
        made["y"] += rng.normal(0, w.sd, cell.units)[unit]
    if cell.missing:
        lose = rng.random(n) < cell.missing
        if cell.missing_by == "by_outcome":
            first = sides[0]
            rank = made["y"][first].rank(pct=True).to_numpy()
            lose[first] = rng.random(first.sum()) < 2 * cell.missing * rank
        made.loc[lose, "y"] = np.nan
    return _with_levels(cell, made, rng)


def _with_levels(cell: Cell, made: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """The rows with the level of the subgroup each is in, drawn apart from everything else."""
    if cell.levels:
        made["level"] = [f"l{x}" for x in rng.integers(0, cell.levels, len(made))]
    return made


#: the answers ``kind_of`` gives, as the scorer judges them
ANSWERS = ("yes", "no", "more_unclear_size", "inconclusive", "not_answerable")

#: the columns a comparison of models reads, and those that only add noise
COLUMNS = {
    "bank": ["age", "job", "poutcome", "euribor3m", "contact"],
    "rare": ["age", "job", "poutcome", "euribor3m", "contact"],
    "concrete": ["Cement", "Age"],
}
NOISE = [f"noise{i}" for i in range(1, 6)]


def model_rows(cell: Cell, rng: np.random.Generator) -> tuple[pd.DataFrame, np.ndarray]:
    """The rows to learn on, the rows to confirm on, then the rows only the bench reads; and
    what is expected of each row's outcome (the probability of "yes", or the mean)."""
    w = world(cell.table)
    n = cell.learn + cell.rows + (cell.more if cell.part == "sealed" else 0)
    if cell.units:  # every unit has one row of columns, repeated, and an effect of its own
        size = cell.rows // cell.units
        unit = np.arange(n) // size
        at = rng.integers(0, len(w.frame), unit[-1] + 1)[unit]
    else:
        at = rng.integers(0, len(w.frame), n)
    made = w.frame.iloc[at][COLUMNS[cell.table]].reset_index(drop=True)
    if cell.nested:
        made = made.assign(**{c: rng.normal(size=n) for c in NOISE})
    if w.p is not None:
        odds = plant._logit(w.p[at] if cell.signal else np.full(n, w.p.mean()))
        if cell.units:
            made["unit"] = [f"u{u}" for u in unit]
            odds = odds + rng.normal(0, 1.5, unit[-1] + 1)[unit]
        expected = plant._expit(odds)
        made["y"] = np.where(rng.random(n) < expected, "yes", "no")
    else:
        assert w.mean is not None
        expected = w.mean[at] if cell.signal else np.full(n, w.mean.mean())
        if cell.units:
            made["unit"] = [f"u{u}" for u in unit]
            own = np.exp(rng.normal(0, cell.uneven, unit[-1] + 1)) * w.sd
            expected = expected + (rng.normal(0, 1, unit[-1] + 1) * own)[unit]
        made["y"] = expected + rng.normal(0, w.sd, n)
    return _with_levels(cell, made, rng), expected


# ---- the plan, locked by the platform ----------------------------------------------------------


def shaped(quantiles: np.ndarray, sd: float) -> list[float]:
    """The quantiles the app hands Design, copied from
    ``services/management/src/management/workspace/design/aggregates.py`` (``_shaped``): the bench
    does not depend on the app. Midpoint quantiles of few rows pull the tails in; they are scaled
    around their mean to the spread of the rows (ddof 1)."""
    mean, spread = float(quantiles.mean()), float(quantiles.std(ddof=1))
    scaled = mean + (quantiles - mean) * (sd / spread) if spread > 0 else quantiles
    return [round(float(v), 6) for v in scaled]


@cache
def protocols(name: str) -> dict[str, Any]:
    """The plan of each hypothesis of a cell, as Design fills it from what a person decided."""
    from logos_design import fill
    from logos_design.fill import Aggregates
    from logos_design.model import (
        ColumnFact,
        DataFacts,
        Decisions,
        Deviation,
        FamilyFacts,
        FamilyMember,
        FeatureSet,
        Groups,
        HandedRule,
        QuestionFacts,
        RowFilter,
        Sealed,
        VariableAnswer,
    )

    cell = CELLS[name]
    w = world(cell.table)
    binary = w.p is not None
    unit = ["unit"] if cell.units and cell.told else []
    level = ["level"] if cell.levels else []
    sealed = cell.part == "sealed"
    learn = cell.learn or 4 * cell.rows
    if cell.groups:
        columns = [*cell.adjust, *(f"g{h + 1}" for h in range(cell.hypotheses)), *unit, *level]
    else:
        columns = [*COLUMNS[cell.table], *(NOISE if cell.nested else []), *unit, *level]
    rules = [HandedRule(kind="sealed_part", columns=[])] if sealed else []
    if unit:
        rules.append(HandedRule(kind="split_by_group", columns=unit))
    if cell.ordered:
        rules.append(HandedRule(kind="keep_row_order", columns=[]))
    data = DataFacts(
        handoff_schema_version="1.2", workspace_id="bench", data_version_id="bench",
        clean_version_id="bench", clean_sha256="0" * 64, rows=learn + cell.rows, outcome="y",
        outcome_kind="binary" if binary else "continuous", positive_class="yes" if binary else None,
        columns=[ColumnFact(name="y", role="outcome"), *(ColumnFact(name=c) for c in columns)],
        constraints=rules, readiness="confirmation" if sealed else "exploration",
        sealed=Sealed(method="random", rows=cell.rows) if sealed else None, published=True,
    )  # fmt: skip
    ids = [f"H{h + 1}" for h in range(cell.hypotheses)]
    family = None
    if len(ids) > 1:
        family = FamilyFacts(key="f", members=[
            FamilyMember(id=i, statement=f"{i}: the groups differ", claim="associational")
            for i in ids
        ])  # fmt: skip
    common = dict(
        level="confirmation" if sealed else "exploration", outcome="y", sesoi=cell.margin,
        known_before="Only the list of columns.", sesoi_basis="practical",
        sesoi_source="Set by the bench.",
        subgroups=[{"column": c, "reason": "Set by the bench."} for c in level],
    )  # fmt: skip
    found = {}
    for h, i in enumerate(ids):
        question = QuestionFacts(
            object_id=f"q-{i}", version=1, status="approved", text="Does it differ?",
            question_type="compare_groups" if cell.groups else "predict", looked="before",
            hypothesis={"id": i, "direction": "increase"}, family=family,
        )  # fmt: skip
        counts, changes = None, []
        if cell.groups:
            sides = [[RowFilter(column=f"g{h + 1}", op="==", value=v)] for v in "ab"]
            decisions = Decisions(
                **common, primary_metric="risk_difference" if binary else "mean_difference",
                groups=Groups(a=sides[0], b=sides[1], a_label="a", b_label="b"),
                variables=[VariableAnswer(column=c, before="yes", changed_by_exposure="no")
                           for c in cell.adjust],
            )  # fmt: skip
            # the outcome's share or spread over the exploration rows Data declares, as Design
            # counts them there: no relation
            seen = replace(cell, rows=learn)
            sample = group_rows(seen, np.random.default_rng(99)) if not cell.units else None
            if sample is not None:
                known = sample["y"].dropna()
                p = float((known == "yes").mean()) if binary else None
                kept = cell.rows * (1 - cell.missing)  # Design counts the outcomes there are
                # as the app reads them (design/aggregates.py): the share, or the spread and the
                # shape, pooled over both groups, and the rows they were counted on
                sd = None if binary else round(float(known.std(ddof=1)), 6)
                shape = None
                if not binary:
                    k = min(len(known), 400)
                    shape = shaped(known.quantile((np.arange(k) + 0.5) / k).to_numpy(), sd)
                counts = Aggregates(
                    n_a=round(kept * cell.share), n_b=round(kept * (1 - cell.share)),
                    p_a=p, p_b=p, sd=sd,
                    share_rows=len(known), outcome_quantiles=shape,
                    missing={"y": float(sample["y"].isna().mean())} if cell.missing else None,
                )  # fmt: skip
        else:
            named = (
                {"feature_sets": [
                    FeatureSet(id="few", label="Few", columns=COLUMNS[cell.table]),
                    FeatureSet(id="more", label="More", columns=COLUMNS[cell.table] + NOISE)]}
                if cell.nested
                else {} if cell.models == ("menu",)
                else {"arms": [f"model:{m}" for m in cell.models]}
            )  # fmt: skip
            decisions = Decisions(**common, primary_metric=cell.metric, **named)
            changes = [] if cell.tuned else [Deviation(
                field="validation.tuning", standard_value="small_random_search", value="none",
                reason="The bench checks how a result is read, not how a model is tuned.",
            )]  # fmt: skip
        filled = fill(question, data, decisions, aggregates=counts, deviations=changes)
        if stopped := [p.message for p in filled.problems if p.blocking]:
            raise ValueError(f"{name}: Design refuses the plan: {' '.join(stopped)}")
        found[i] = filled.protocol
    return found


# ---- one study ---------------------------------------------------------------------------------


def _script(name: str) -> None:
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        runpy.run_path(name, run_name="__main__")


def population(metric: str, expected: np.ndarray, score: np.ndarray, sd: float = 0.0) -> float:
    """What a fitted model scores in the population, from what is expected of each row rather
    than from drawn outcomes: no sampling noise in the truth. ROC AUC: the chance a positive is
    ranked above a negative, ties counted half. Average precision: precision at each threshold
    of the model, weighted by the recall it adds (as scikit-learn reads it), with expected
    counts. RMSE: from the expected squared error, ``(mean - prediction)**2 + sd**2``."""
    if metric == "rmse":
        return float(np.sqrt(np.mean((expected - score) ** 2) + sd**2))
    values, group = np.unique(score, return_inverse=True)
    yes = np.bincount(group, weights=expected, minlength=len(values))
    no = np.bincount(group, weights=1 - expected, minlength=len(values))
    if metric == "roc_auc":
        below = np.cumsum(no) - no  # negatives ranked strictly below each group
        return float((yes * (below + no / 2)).sum() / (yes.sum() * no.sum()))
    if metric == "average_precision":
        tp, fp = np.cumsum(yes[::-1]), np.cumsum(no[::-1])  # from the highest score down
        return float(((tp / (tp + fp)) * yes[::-1]).sum() / yes.sum())
    raise KeyError(metric)


def _keep_unseen(cell: Cell, pairs: list[tuple[str, str]], expected: np.ndarray) -> dict:
    """The true difference of the fitted models on the rows the platform never sees, from what
    is expected of them; their predictions are then taken out of what its scorer reads. With no
    signal every model is worth the same in AUC and average precision: the truth is 0."""
    last = cell.learn + cell.rows
    scores = {}
    for path in sorted(Path().glob("pred_*.parquet")):
        made = pd.read_parquet(path)
        unseen = made[made["row"] >= last]
        if cell.signal or cell.metric == "rmse":
            scores[path.stem[5:]] = population(
                cell.metric, expected[unseen["row"].to_numpy()], unseen["value"].to_numpy(),
                world(cell.table).sd,
            )  # fmt: skip
        made[made["row"] < last].to_parquet(path)
    if not scores:
        return {f"{a}-{b}": 0.0 for a, b in pairs}
    return {f"{a}-{b}": scores[a] - scores[b] for a, b in pairs}


def study(name: str, seed: int) -> list[Json]:
    """One study of a cell: the rows drawn, the plan run, every conclusion beside its truth."""
    from logos_design.check import sandbox_files
    from logos_design.runfn import source
    from logos_execution.answer import kind_of
    from logos_execution.family import Member, read_family
    from logos_execution.label import label
    from logos_execution.plan import pairs, run_plan
    from logos_execution.results import read

    cell = CELLS[name]
    digest = hashlib.sha256(name.encode()).digest()
    rng = np.random.default_rng([int.from_bytes(digest[:4], "big"), seed])
    table, expected = (group_rows(cell, rng), None) if cell.groups else model_rows(cell, rng)
    part = cell.part
    members, true, missing, apart = [], {}, [], {}
    for i, protocol in protocols(name).items():
        plan = run_plan(protocol, part, **({} if cell.groups else {"train_rows": cell.learn}))
        if plan.get("paired"):
            plan["paired"]["draws"] = BOOTSTRAP
        with tempfile.TemporaryDirectory() as folder, contextlib.chdir(folder):
            for file, body in sandbox_files().items():
                Path(file).write_bytes(body)
            if not cell.groups:
                Path("runfn.py").write_text(source(protocol), encoding="utf-8")
            Path("plan.json").write_text(json.dumps(plan), encoding="utf-8")
            table.to_parquet("table.parquet")
            _script("harness.py")
            if cell.groups:
                true[f"{i}/{part}/E1"] = cell.true * cell.margin
            elif part == "sealed":
                for key, value in _keep_unseen(cell, pairs(protocol), expected).items():
                    true[f"{i}/{part}/{key}"] = value
            elif not cell.signal:
                true |= {f"{i}/{part}/{a}-{b}": 0.0 for a, b in pairs(protocol)}
            _script("score.py")
            facts, scores = (json.loads(Path(f"{x}.json").read_text()) for x in ("facts", "scores"))
        result = read(protocol, design=i, member=i, part=part, facts=facts, scores=scores)
        missing += result.not_computed
        apart |= {f"{i}/{part}/{x.key}": g["p"] for x in result.items for g in x.subgroups
                  if g["column"] == "level"}  # fmt: skip
        members.append(Member(design=i, protocol=protocol, result=result,
                              label=label(protocol, part)))  # fmt: skip
    found = []
    for reading in read_family(members):
        d, p = reading.decision, protocols(name)[reading.design]
        rule = p.analysis.rule
        found.append(
            {"seed": seed, "key": reading.key, "level": reading.level,
             "estimate": d.estimate, "low": d.interval[0], "high": d.interval[1],
             "true": true.get(reading.key), "conclusion": d.conclusion,
             "adjusted_by": d.adjusted_by, "answer": kind_of(reading, p),
             **({"levels_differ_p": apart.get(reading.key)} if cell.levels else {}),
             "again": truth.conclude(*d.interval, rule.sesoi, rule.higher_is_better,
                                     rule.template)}
        )  # fmt: skip
    if missing or not found:
        found.append({"seed": seed, "not_computed": missing or ["no result"]})
    return found


def _study(job: tuple[str, int]) -> list[Json]:
    try:
        return study(*job)
    except Exception as error:  # noqa: BLE001 - a study that breaks stays in the denominator
        return [{"seed": job[1], "error": f"{type(error).__name__}: {error}"[:300]}]


# ---- what the studies say together -------------------------------------------------------------


def false(conclusion: str, true: float, margin: float) -> bool:
    """Whether a conclusion says what is not so. ``true``: signed so that more is better. On the
    margin itself neither "by more than it" nor "within it" holds: that is where a test is
    hardest."""
    if conclusion == "better_meaningful":
        return true <= margin + truth.ZERO
    if conclusion == "better_size_unclear":
        return true <= truth.ZERO
    if conclusion == "equivalent":
        return abs(true) >= margin - truth.ZERO
    return conclusion == "worse" and true >= -truth.ZERO


def share(count: int, of: int) -> Json:
    """A rate with its 95% Wilson interval."""
    if not of:
        return {"count": 0, "of": 0}
    z, p = truth.Z, count / of
    middle = (p + z * z / (2 * of)) / (1 + z * z / of)
    half = z * math.sqrt(p * (1 - p) / of + z * z / (4 * of * of)) / (1 + z * z / of)
    low, high = max(0.0, middle - half), min(1.0, middle + half)
    return {"count": count, "of": of, "rate": round(p, 4), "low": round(low, 4),
            "high": round(high, 4)}  # fmt: skip


def _beyond(count: int, of: int, promised: float, side: str) -> bool:
    from scipy.stats import binomtest

    return bool(of) and binomtest(count, of, promised, alternative=side).pvalue < RARE


def summary(cell: Cell, rows: list[Json], studies: int) -> Json:
    """One line for a cell: every study asked for is in it, also the ones that broke."""
    protocol = next(iter(protocols(cell.name).values()))
    sign = 1 if protocol.analysis.rule.higher_is_better else -1
    read = [r for r in rows if "conclusion" in r]
    out: Json = {
        "cell": cell.name, "studies": studies, "must_fail": cell.must_fail,
        "plan": {**{k: v for k, v in asdict(cell).items() if v not in ((), "", 0, False, None)},
                 "test": protocol.analysis.test, "multiplicity": protocol.analysis.multiplicity},
        "broke": sorted({r["error"] for r in rows if "error" in r})[:3],
        "broken_studies": len({r["seed"] for r in rows if "error" in r}),
        "not_computed_studies": len({r["seed"] for r in rows if "not_computed" in r}),
        "levels": dict(Counter(r["level"] for r in read)), "comparisons": {}, "findings": [],
    }  # fmt: skip
    wrong: dict[int, bool] = dict.fromkeys((r["seed"] for r in read), False)
    for key in sorted({r["key"] for r in read}):
        of = [r for r in read if r["key"] == key]
        known = of[0]["true"] is not None
        mean = float(np.mean([r["estimate"] for r in of]))
        trues = [r["true"] if known else mean for r in of]
        said = Counter(r["conclusion"] for r in of)
        bad: Counter[str] = Counter()
        for r, t in zip(of, trues, strict=True):
            if false(r["conclusion"], sign * t, cell.margin):
                bad[r["conclusion"]] += 1
                wrong[r["seed"]] = True
        held = sum(r["low"] <= t <= r["high"] for r, t in zip(of, trues, strict=True))
        below = sum(t < r["low"] for r, t in zip(of, trues, strict=True))
        estimates = np.array([r["estimate"] for r in of])
        gaps = estimates - np.array(trues)
        implied = np.array([(r["high"] - r["low"]) / (2 * truth.Z) for r in of])
        side = "better" if cell.groups or not cell.nested else "either"
        judged = Counter(truth.judge(r["answer"], sign * t, 0.0, cell.margin, side,
                                     sorted((sign * r["low"], sign * r["high"])))
                         if r["answer"] in ANSWERS else f"answer {r['answer']}"
                         for r, t in zip(of, trues, strict=True))  # fmt: skip
        # the same fitted models or not: what another training set would have given on average
        average = float(np.mean(trues))
        line: Json = {
            "true": {"mean": round(average, 5), "sd": round(float(np.std(trues)), 5),
                     "known": known},
            "estimate": {"mean": round(mean, 5),
                         "sd": round(float(np.std([r["estimate"] for r in of])), 5)},
            "conclusions": dict(said.most_common()),
            "answers": dict(Counter(r["answer"] for r in of).most_common()),
            "false": {c: share(n, len(of)) for c, n in bad.items()},
            "answers_judged": dict(judged.most_common()),
            "interval_holds_truth": share(held, len(of)),
            "truth_below_the_interval": below,
            "truth_above_the_interval": len(of) - held - below,
            "bias": {"mean": round(float(gaps.mean()), 6),
                     "monte_carlo_se": round(float(gaps.std(ddof=1) / math.sqrt(len(of))), 6)}
            if known and len(of) > 1 else None,
            "spread": {"of_the_estimates": round(float(estimates.std(ddof=1)), 6),
                       "the_intervals_imply": round(float(np.sqrt(np.mean(implied**2))), 6)}
            if len(of) > 1 else None,
            "found_beyond_zero": share(sum(r["low"] > 0 or r["high"] < 0 for r in of), len(of)),
            "other_than_the_rule_read_again": sum(
                r["conclusion"] != r["again"] for r in of if r["adjusted_by"] == "none"),
        }  # fmt: skip
        if cell.levels:
            p = [r["levels_differ_p"] for r in of if r["levels_differ_p"] is not None]
            line["levels_said_to_differ"] = share(sum(x < STUDY for x in p), len(p))
            line["levels_not_tested"] = len(of) - len(p)
            if _beyond(sum(x < STUDY for x in p), len(p), STUDY, "greater") or len(p) < len(of) / 2:
                out["findings"].append(f"{key}: levels with one effect are said to differ in "
                                       f"{sum(x < STUDY for x in p)} of {len(p)} tested, of "
                                       f"{len(of)}: 5% promised")  # fmt: skip
        out["comparisons"][key] = line
        clear = len(of) > 1 and abs(gaps.mean()) > 3 * gaps.std(ddof=1) / math.sqrt(len(of))
        if known and clear and abs(gaps.mean()) > cell.margin / 4:
            out["findings"].append(f"{key}: the estimate is off the truth by "
                                   f"{gaps.mean():.4g} on average, a quarter of the margin "
                                   f"is {cell.margin / 4:g}")  # fmt: skip
        for c, n in bad.items():
            if _beyond(n, len(of), TEST, "greater"):
                out["findings"].append(f"{key}: {c} is false in {n} of {len(of)}, 2.5% promised")
        if _beyond(judged["wrong"], len(of), TEST, "greater"):
            out["findings"].append(
                f"{key}: the answer is wrong in {judged['wrong']} of {len(of)}, 2.5% promised"
            )
        if _beyond(held, len(of), COVERAGE, "less"):
            out["findings"].append(
                f"{key}: the interval holds the truth in {held} of {len(of)}, 95% promised"
            )
    any_false = sum(wrong.values())
    out["studies_with_a_false_conclusion"] = share(any_false, len(wrong))
    if _beyond(any_false, len(wrong), STUDY, "greater"):
        out["findings"].append(f"{any_false} of {len(wrong)} studies say something false")
    diagnosis = protocol.diagnosis
    # a simulated promise has its own small error: a finding still needs p < RARE against it
    if cell.groups and diagnosis and diagnosis.method in ("analytic", "simulated") and read:
        point = next((c for c in diagnosis.curve if math.isclose(c.margin, cell.true * cell.margin,
                                                                 abs_tol=1e-9)), None)  # fmt: skip
        if point is not None:
            said = Counter(r["conclusion"] for r in read)
            first = out["comparisons"][read[0]["key"]]["found_beyond_zero"]
            out["power"] = {
                "method": diagnosis.method,
                "promised": {"beyond_zero": point.power, "by_more_than_the_margin":
                             point.meaningful, "within_the_margin": point.equivalent},
                "found": {"beyond_zero": first,
                          "by_more_than_the_margin": share(said["better_meaningful"], len(read)),
                          "within_the_margin": share(said["equivalent"], len(read))},
            }  # fmt: skip
            from scipy.stats import binomtest

            # with no difference, power is the false rate, read above
            for what, promised in out["power"]["promised"].items() if cell.true else ():
                got = out["power"]["found"][what]
                if promised is None or not 0 < promised < 1 or not got["of"]:
                    continue
                said = (f"power {what}: {promised:.3f} promised, {got['rate']:.3f} found, "
                        f"{got['rate'] - promised:+.3f}")  # fmt: skip
                # a promise too high lets a study too small be locked; too low only costs rows
                if binomtest(got["count"], got["of"], promised, alternative="less").pvalue < RARE:
                    out["findings"].append(said)
                elif binomtest(got["count"], got["of"], promised, "greater").pvalue < RARE:
                    out.setdefault("notes", []).append(said)
    out["as_expected"] = bool(out["findings"]) == cell.must_fail and not out["broken_studies"]
    return out


def platform() -> Json:
    """Which code was read: the platform's Design and Execution, this bench and the libraries.
    Another session may be writing the platform, and HEAD is not what ran when the tree is not
    clean, so the files themselves are hashed."""
    from importlib import metadata

    folders = ("packages/design/src", "stages/execution/src", "eval/src")
    files = sorted(p for f in folders for p in (tables.ROOT / f).rglob("*")
                   if p.suffix in (".py", ".toml"))  # fmt: skip
    whole = hashlib.sha256()
    for path in files:
        whole.update(path.relative_to(tables.ROOT).as_posix().encode() + path.read_bytes())
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=tables.ROOT, capture_output=True,
                          text=True).stdout.strip()  # fmt: skip
    libraries = {n: metadata.version(n) for n in ("numpy", "pandas", "scipy", "scikit-learn",
                                                    "statsmodels")}  # fmt: skip
    return {"commit": head, "code_sha256": whole.hexdigest(), "libraries": libraries,
            "bootstrap_draws": BOOTSTRAP}  # fmt: skip


def _kept(name: str, line: Json) -> None:
    kept = {}
    if KEPT.exists():
        kept = {x["cell"]: x for x in map(json.loads, KEPT.read_text("utf-8").splitlines())}
    kept[name] = line
    lines = [json.dumps(kept[c], ensure_ascii=False) for c in CELLS if c in kept]
    KEPT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(names: list[str], draws: int | None = None, workers: int = WORKERS):
    """Each cell's line, kept in ``eval/calibration.jsonl``; every study in ``.cache``. A run with
    fewer studies than the cell asks (a quick look) is printed, never kept over a full one."""
    RAW.mkdir(parents=True, exist_ok=True)
    # each study is small: more threads in each would only wait for each other
    os.environ |= {f"{k}_NUM_THREADS": "1" for k in ("OMP", "OPENBLAS", "MKL")}
    with ProcessPoolExecutor(workers) as pool:
        for name in names:
            cell, before = CELLS[name], platform()
            n = draws or cell.draws
            made = list(pool.map(_study, [(name, s) for s in range(n)], chunksize=4))
            rows = [r for one in made for r in one]
            line = summary(cell, rows, n)
            line["platform"] = before | {"changed_while_running": platform() != before}
            if n >= cell.draws:
                text = "".join(json.dumps(r) + "\n" for r in rows)
                (RAW / f"{name}.jsonl").write_text(text, encoding="utf-8")
                _kept(name, line)
            yield line


def again(names: list[str]):
    """Each kept cell read again from its studies in ``.cache``, with no study run: for a change
    of how the studies are read. A null comparison of models has a truth of exactly 0 in ROC AUC
    and average precision, whatever an older run of the bench wrote."""
    held = {x["cell"]: x for x in map(json.loads, KEPT.read_text("utf-8").splitlines())}
    for name in names:
        cell, path = CELLS[name], RAW / f"{name}.jsonl"
        if not path.is_file() or name not in held:
            continue
        rows = [json.loads(t) for t in path.read_text("utf-8").splitlines()]
        exact = not (cell.groups or cell.signal) and cell.metric in ("roc_auc", "average_precision")
        if exact:
            rows = [{**r, "true": 0.0} if "conclusion" in r else r for r in rows]
        line = summary(cell, rows, held[name]["studies"])
        line["platform"] = held[name]["platform"] | {"read_again_with": platform()}
        _kept(name, line)
        yield line
