"""Faults planted in the main number of a study, and how many bring its claim down.

A study of two groups is run as Execution runs it: the plan of ``logos_design.fill``, the
platform's harness and the second computation. The fault is put in the main run alone, or in the
table every run reads. It is *caught* when ``read_family`` makes the claim no confirmation any more:
a second computation that differs, weights the plan asked for and the run left out. A clean study
brought down is a *false alarm*. A fault in the table both computations read is what this misses.
The analyses planned beside the main one move no level, so they are not run here. No model is
called."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from logos_eval import plan_faults

Json = dict[str, Any]

SEEDS = range(3)
WEIGHTS = {"constraints": [{"kind": "weights", "columns": ["w"]}]}
BASES: dict[str, Json] = {
    "a mean": {"kind": "continuous", "metric": "mean_difference"},
    "a share": {},
    "a weighted mean": {"kind": "continuous", "metric": "mean_difference", **WEIGHTS},
}
#: each fault, and where it is put: the main run alone, or the table every run reads
FAULTS = {
    "blanks filled wrongly": ("main", "table"),
    "weights dropped": ("main",),
    "units swapped": ("main", "table"),
    "estimate edited": ("main",),
    "fit not converged": ("main",),
}


def _table(base: Json, seed: int, rows: int = 1200) -> pd.DataFrame:
    """Older units get the new arm more and score higher; age is blank more where z is high."""
    rng = np.random.default_rng([seed, 7])
    age, z = rng.normal(50, 10, rows), rng.normal(size=rows)
    new = rng.random(rows) < 1 / (1 + np.exp(-(age - 50) / 10))
    heavy = rng.random(rows) < 0.3
    score = (age - 50) / 10 + 0.3 * z + new * (0.8 - 0.6 * heavy)
    y = (score + rng.normal(size=rows) if base.get("kind")
         else (rng.random(rows) < 1 / (1 + np.exp(-score))).astype(int))  # fmt: skip
    return pd.DataFrame({
        "y": y, "arm": np.where(new, "new", "old"), "z": z, "w": np.where(heavy, 6.0, 1.0),
        "age": np.where(rng.random(rows) < 0.3 / (1 + np.exp(-z)), np.nan, age),
    })  # fmt: skip


def _protocol(base: Json):
    from logos_design.model import Fork, HandedRule, MissingPlan, MissingRow

    p = plan_faults.made(base).protocol
    data = p.data.model_copy(update={
        "constraints": [HandedRule(**r) for r in base.get("constraints", [])]})  # fmt: skip
    missing = MissingPlan(
        rows=[MissingRow(column="age", use="adjust", share=0.15)], primary="complete_case",
        primary_text="The full rows.", complete=0.85,
    )  # fmt: skip
    rival = Fork(id="rival:2", name="z", change="z held equal too", why="z", source="rival",
                 check={"adjust_for": "z"})  # fmt: skip
    return p.model_copy(update={"data": data, "missing": missing, "forks": [*p.forks, rival]})


def _wrong_cells(table: pd.DataFrame, fault: str) -> pd.DataFrame:
    if fault == "blanks filled wrongly":  # the code of a blank read as an age
        return table.assign(age=table.age.fillna(999.0))
    # ages of the new arm in months for a part of its rows
    months = (table.arm == "new") & (np.arange(len(table)) % 3 == 0)
    return table.assign(age=table.age.where(~months, table.age * 12))


def _not_converged(table: pd.DataFrame, base: Json) -> float:
    """The adjusted difference of a fit stopped after three small steps from zero."""
    full = table.dropna(subset=["age"])
    new = (full.arm == "new").to_numpy(dtype=float)
    x = np.column_stack([np.ones(len(full)), new, (full.age - full.age.mean()) / full.age.std()])
    share = (lambda v: 1 / (1 + np.exp(-v))) if not base.get("kind") else (lambda v: v)
    beta = np.zeros(3)
    for _ in range(3):
        beta += 0.1 * x.T @ (full.y.to_numpy() - share(x @ beta)) / len(full)
    sides = [share(np.column_stack([x[:, 0], np.full(len(x), s), x[:, 2]]) @ beta) for s in (1, 0)]
    return float((sides[0] - sides[1]).mean())


class Study:
    """One plan on one table, its runs made by the platform's harness in ``folder``."""

    def __init__(self, base: Json, seed: int, folder: Path) -> None:
        from logos_design.check import sandbox_files
        from logos_execution.plan import run_plan

        self.base, self.folder = base, folder
        self.table, self.protocol = _table(base, seed), _protocol(base)
        self.plan = run_plan(self.protocol, "sealed")
        self.harness = compile(sandbox_files()["harness.py"], "harness.py", "exec")

    def run(self, table: pd.DataFrame, plan: Json):
        from logos_execution.results import read

        (self.folder / "plan.json").write_text(json.dumps(plan))
        table.to_parquet(self.folder / "table.parquet")
        with contextlib.chdir(self.folder), contextlib.redirect_stdout(io.StringIO()):
            exec(self.harness, {"__name__": "__main__"})  # noqa: S102 - the platform's own file
        facts = json.loads((self.folder / "facts.json").read_text())
        values = [float(v) for v in np.load(self.folder / "estimate.npy")]
        return read(self.protocol, design="D", member="H1", part="sealed", facts=facts,
                    scores={"estimate": {"values": values, "finite": True}})  # fmt: skip

    def main(self, fault: str | None):
        """The main result with ``fault`` in its own run."""
        if fault in ("blanks filled wrongly", "units swapped"):
            return self.run(_wrong_cells(self.table, fault), self.plan)
        if fault == "weights dropped":
            unweighted = {**self.plan["survey"], "weight": None}
            return self.run(self.table, {**self.plan, "survey": unweighted})
        result = self.run(self.table, self.plan)
        if fault is None:
            return result
        (item,), ev = result.items, result.items[0].evidence
        at = 3 * ev.estimate if fault == "estimate edited" else _not_converged(
            self.table, self.base)  # fmt: skip
        edited = ev.model_copy(update={"estimate": at, "centre": None})
        return result.model_copy(update={"items": [item.model_copy(update={"evidence": edited})]})

    def told(self, main, table: pd.DataFrame) -> Json:
        """Whether the claim of ``main`` comes down."""
        from logos_execution import recount
        from logos_execution.family import Member, read_family
        from logos_execution.label import label

        second = recount.check(table, self.protocol.model_dump(mode="json"),
                               main.model_dump(mode="json"))  # fmt: skip
        member = Member(design="D", protocol=self.protocol, result=main,
                        label=label(self.protocol, "sealed"), second=second)  # fmt: skip
        (one,) = read_family([member])
        return {"caught": one.level != "confirmation", "estimate": one.decision.estimate}


def measure() -> Json:
    """Every fault in every study it can be put in, and the same studies clean."""
    rows, clean = [], []
    with tempfile.TemporaryDirectory() as folder:
        for name, base in BASES.items():
            for seed in SEEDS:
                study = Study(base, seed, Path(folder))
                right = study.told(study.main(None), study.table)
                clean.append({"study": f"{name} {seed}", **right})
                for fault, places in FAULTS.items():
                    if fault == "weights dropped" and not base.get("constraints"):
                        continue
                    for place in places:
                        table = study.table
                        if place == "table":
                            table = _wrong_cells(table, fault)
                            found = study.told(study.run(table, study.plan), table)
                        else:
                            found = study.told(study.main(fault), table)
                        rows.append({"fault": fault, "in": place, "study": f"{name} {seed}",
                                     "right": right["estimate"], **found})  # fmt: skip
    return {"faults": rows, "clean": clean}
