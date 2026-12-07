"""Two synthetic datasets with nothing planted, for the false alarms of S1.

A part of its own beside the frozen key: ``write`` makes the files with scikit-learn's generators
and refuses them when their hash is not ``CLEAN_SHA256``. No item, marked ``synthetic``: every
finding a system reports on one is a false alarm."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.datasets import make_classification, make_regression

from logos_eval.s1.key import BenchError
from logos_eval.s1.mapping import digest

ROWS = 500
FEATURES = 5
#: name -> (generator, seed)
SETS = {"clean_a": ("classification", 31), "clean_b": ("regression", 32)}
CLEAN_SHA256 = "a2b05167ffea74f51762a55cf93ee66318c5388e0c143c8de7bc7673364124d0"


def frame(name: str) -> pd.DataFrame:
    kind, seed = SETS[name]
    shared = {"n_samples": ROWS, "n_features": FEATURES, "random_state": seed}
    if kind == "classification":
        x, y = make_classification(n_informative=4, n_redundant=0, **shared)
    else:
        x, y = make_regression(n_informative=4, noise=5.0, **shared)
        y = y.round(3)
    made = pd.DataFrame(x.round(5), columns=[f"x{i}" for i in range(FEATURES)])
    made["y"] = y
    return made


def documentation(name: str) -> str:
    kind, _ = SETS[name]
    outcome = "a class, 0 or 1" if kind == "classification" else "a number"
    return (
        f"A synthetic table of {ROWS} independent rows. x0 to x{FEATURES - 1} are measurements "
        f"without a unit; y is {outcome}. No value is missing and no value is a code.\n"
    )


def write(raw: Path) -> tuple[dict[str, Any], str]:
    """(the datasets in the shape of the key, the hash of the part), with the files under
    ``raw``."""
    datasets: dict[str, Any] = {}
    texts = {}
    for name in SETS:
        folder = raw / "clean" / name
        folder.mkdir(parents=True, exist_ok=True)
        data = frame(name).to_csv(index=False, lineterminator="\n").encode()
        (folder / f"{name}.csv").write_bytes(data)
        texts[name] = documentation(name)
        (folder / f"{name}.names").write_bytes(texts[name].encode())
        datasets[name] = {
            "files": {f"clean\\{name}\\{name}.csv": hashlib.sha256(data).hexdigest()},
            "items": [],
            "synthetic": True,
        }
    found = digest([datasets, texts])
    if found != CLEAN_SHA256:
        raise BenchError(f"the clean part has sha256 {found}; it was frozen as {CLEAN_SHA256}")
    return datasets, found
