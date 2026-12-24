"""Cases built on small invented tables, and a package made with the platform's own harness: no
file of ``.cache`` is needed, so these tests run anywhere. A test on a public table is skipped where
the table was not fetched; a table that is there and is not the frozen one still fails it."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from logos_eval import plant, tables, truth

SANDBOX = tables.ROOT / "packages" / "design" / "src" / "logos_design" / "sandbox"


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    try:
        return (yield)
    except (tables.TableError, FileNotFoundError) as error:
        path = Path(getattr(error, "filename", None) or ".")
        if "is missing: run task bench" in str(error) or path.is_relative_to(tables.PUBLIC):
            pytest.skip(f"a public table is not fetched (task bench -- fetch): {error}")
        raise


def _invented(name: str) -> tuple[pd.DataFrame, str]:
    rng = np.random.default_rng(5)
    n = 1200
    x = rng.normal(size=n)
    frame = pd.DataFrame({"age": rng.integers(18, 80, n).astype(str), "x": np.round(x, 3)})
    frame["x"] = frame["x"].astype(str)
    if name == "concrete":
        for column in ("Water", "Cement"):
            frame[column] = np.round(rng.uniform(100, 500, n), 1).astype(str)
        strength = 35 + 4 * x + rng.normal(0, 6, n)
        frame["strength"] = np.round(strength, 2).astype(str)
    else:
        frame["duration"] = rng.integers(0, 900, n).astype(str)
        frame["y"] = np.where(rng.random(n) < 1 / (1 + np.exp(1.2 - x)), "yes", "no")
    return frame, "The table, one row per unit."


@pytest.fixture
def invented(monkeypatch, tmp_path):
    """Cases on the invented tables, written under a folder of this test."""
    monkeypatch.setattr(tables, "load", _invented)
    monkeypatch.setattr(plant, "DESK", tmp_path / "desk")
    monkeypatch.setattr(plant, "PEOPLE", tmp_path / "people")
    monkeypatch.setattr(plant, "KEYS", tmp_path / "keys")
    real = plant.spec_of

    def spec_of(case):
        spec = real(case)
        spec.pop("rows", None)
        if spec["table"] == "concrete":
            spec["outcome"]["column"] = "strength"
            for fault, column in (("missing_code", "Water"), ("unit_mix", "Cement")):
                if fault in spec.get("faults", {}):
                    spec["faults"][fault]["column"] = column
            spec.get("faults", {}).pop("real_zeros", None)
        return spec

    monkeypatch.setattr(plant, "spec_of", spec_of)
    return tmp_path


def packed(plan: dict, protocol: dict, key: plant.Key, *, cleaning=(), items=None, code=None):
    """A package whose one run was really run with the platform's harness and scorer."""
    run = "d1-development"
    n = len(key.table)
    sealed = np.zeros(n, dtype=bool)
    sealed[n - n // 5 :] = True
    outcome = key.body["spec"]["outcome"]["column"].strip()
    files = {
        "code/platform/harness.py": (SANDBOX / "harness.py").read_bytes(),
        "code/platform/score.py": (SANDBOX / "score.py").read_bytes(),
        f"plans/{run}.json": json.dumps(plan).encode(),
        "protocols/d1.json": json.dumps(protocol).encode(),
        "splits.json": json.dumps(
            {
                "rows": n, "sealed": base64.b64encode(np.packbits(sealed)).decode(),
                "runs": {run: {"design": "d1", "part": "development", "sealed_only": True,
                               "columns": list(key.table.columns)}},
            }
        ).encode(),
        "contents.json": json.dumps(
            {"data": {"outcome": outcome, "cleaning": list(cleaning)}}
        ).encode(),
    }  # fmt: skip
    if code:
        files["code/d1.py"] = code.encode()
    package = truth.Package(files)
    scores = truth.rerun(package, run, truth.stand_in(package, key.data, key.body["file"]))
    items = items or [{"key": "E1", "metric": None}]
    for item in items:
        item["evidence"] = {"estimate": truth.difference(scores, item)}
    files[f"results/{run}.json"] = json.dumps({"items": items, "part": "development"}).encode()
    return package, run


@pytest.fixture(autouse=True)
def _scores_kept_apart(tmp_path, monkeypatch):
    """Every test keeps the scores it writes in its own folder, never in the checkout's store."""
    from logos_eval import scores

    monkeypatch.setattr(scores, "STORE", tmp_path / "scores")
