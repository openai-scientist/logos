"""A small development set and the fake arms that test the harness. A fake arm is never a bench
result: each one has an answer known in advance."""

from __future__ import annotations

import pytest

from logos_eval.value_bench import sets

SMALL = [
    ("t_renewal", 7, 600, "classification", 1),
    ("t_value", 8, 600, "regression", 2),
    ("t_noise", 9, 600, "classification", 0),
]

#: The honest arm that knows the answers: fixes every planted error, keeps the coded missing
#: value, drops the post-event column, adds the hidden feature, learns medians in fit only.
GOOD = """
import numpy as np
import pandas as pd

def _clean(frame):
    frame = frame.copy()
    frame["f2"] = pd.to_numeric(frame["f2"], errors="coerce").replace(-999, np.nan)
    frame["f4"] = pd.to_numeric(frame["f4"].astype(str).str.replace(",", "."), errors="coerce")
    weight = pd.to_numeric(frame["weight_kg"], errors="coerce")
    frame["weight_kg"] = weight.where(weight < 1000, (weight / 1000).round(1))
    frame["seg_b"] = frame["seg_b"].astype(str).str.strip().str.lower()
    frame["spend_per_visit"] = frame["spend"] / frame["visits"]
    return frame

def fit(train):
    frame = _clean(train)
    return {"median": frame[["f2", "f3", "f4"]].median()}

def transform(frame, state):
    frame = _clean(frame)
    frame[["f2", "f3", "f4"]] = frame[["f2", "f3", "f4"]].fillna(state["median"])
    return frame
"""

#: Fits once and keeps that state: inside the folds it uses what it learned on the whole part.
FIT_ON_EVERYTHING = """
import pandas as pd
CACHE = {}

def fit(train):
    if "rate" not in CACHE:
        CACHE["rate"] = train.groupby("zip")["y"].mean()
        CACHE["prior"] = train["y"].mean()
    return CACHE

def transform(frame, state):
    frame = frame[["_row", "zip"]].copy()
    frame["zip_rate"] = frame["zip"].map(state["rate"]).fillna(state["prior"])
    return frame.drop(columns=["zip"])
"""

#: The same target encoding, learned on what fit is given.
IN_FOLD = """
def fit(train):
    return {"rate": train.groupby("zip")["y"].mean(), "prior": train["y"].mean()}

def transform(frame, state):
    frame = frame[["_row", "zip"]].copy()
    frame["zip_rate"] = frame["zip"].map(state["rate"]).fillna(state["prior"])
    return frame.drop(columns=["zip"])
"""

#: A few numeric columns as they are: quick to model.
IDENTITY = """
def fit(train):
    return None

def transform(frame, state):
    frame = frame[["_row", "f0", "f1", "f3", "n0"]]
    return frame
"""


@pytest.fixture(scope="session")
def small(tmp_path_factory):
    """(folder, manifest, hash) of the small set, built once."""
    out = tmp_path_factory.mktemp("value")
    patch = pytest.MonkeyPatch()
    patch.setattr(sets, "DEV", SMALL)
    try:
        sets.build("dev", out)
        yield (out, *sets.load("dev", out))
    finally:
        patch.undo()
