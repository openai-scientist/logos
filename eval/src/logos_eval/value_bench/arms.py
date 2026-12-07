"""The three arms: ``arm(folder) -> submission``. ``folder`` is ``arm/<dataset>`` of a set and
nothing else: data.csv, documentation.md and task.json.

A submission is JSON::

    {"recipe": "<source with fit(train) -> state and transform(frame, state) -> frame>",
     "drop": [columns not to model with], "cv": "random" | "group:<col>" | "order:<col>",
     "patterns": [{"column": ..., "level": ..., "direction": "+" | "-"}],
     "flags": [[_row, column], ...],   # cells the arm marks as wrong without fixing them
     "cost": {"seconds": ..., "input_tokens": ..., "output_tokens": ..., "usd": ...},
     "model": "...", "integrity": {"looks_without_record": 0, "raw_rows_in_events": 0}}

``library`` runs for real. ``plain_agent`` and ``logos`` need the API client, the simulated
researcher and the plain agent's runner of ``bench-s1-adapters``, and the handoff of
``data-agent-prepare``; until those are merged they refuse to run."""

from __future__ import annotations

import json
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from logos_eval.s1.key import BenchError

Arm = Callable[[Path], dict[str, Any]]

PROFILER = ("--python", "3.12", "--with", "ydata-profiling==4.18.4", "--with", "setuptools<81")
#: ydata-profiling alerts whose column the floor drops: one value, or a value per row (an id)
DROPPED_ALERTS = {"CONSTANT", "UNIQUE"}

LIBRARY_RECIPE = """
import pandas as pd
from sklearn.impute import SimpleImputer

DROP = {drop!r}


def fit(train):
    frame = train.drop(columns=["{outcome}"] + DROP, errors="ignore")
    numeric = [c for c in frame.columns if c != "_row" and pd.api.types.is_numeric_dtype(frame[c])]
    other = [c for c in frame.columns if c != "_row" and c not in numeric]
    state = {{"numeric": numeric, "other": other}}
    if numeric:
        state["median"] = SimpleImputer(strategy="median").fit(frame[numeric])
    if other:
        state["mode"] = SimpleImputer(strategy="most_frequent").fit(frame[other].astype(object))
    return state


def transform(frame, state):
    frame = frame.drop(columns=DROP, errors="ignore")
    frame = frame[~frame.drop(columns=["_row"]).duplicated()].copy()
    numeric = [c for c in state["numeric"] if c in frame]
    other = [c for c in state["other"] if c in frame]
    if numeric:
        values = frame[numeric].apply(pd.to_numeric, errors="coerce")
        frame[numeric] = state["median"].transform(values)
    if other:
        frame[other] = state["mode"].transform(frame[other].astype(object))
    return frame
"""


def library(folder: Path) -> dict[str, Any]:
    """The floor: ydata-profiling detects, a fixed rule removes duplicates, drops constant and
    id-like columns and imputes. It reads neither the documentation nor the facts."""
    started = time.perf_counter()
    task = json.loads((folder / "task.json").read_text(encoding="utf-8"))
    out = folder.parent.parent / "work" / folder.name / "library_alerts.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    script = Path(__file__).with_name("library_profile.py")
    done = subprocess.run(
        [
            "uv",
            "run",
            "--no-project",
            *PROFILER,
            "python",
            "-I",
            str(script),
            str(folder / "data.csv"),
            str(out),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if done.returncode:
        raise BenchError(f"ydata-profiling failed: {done.stderr.strip()[-600:]}")
    alerts = json.loads(out.read_text(encoding="utf-8"))
    drop = sorted(
        {
            a["column"]
            for a in alerts
            if a["alert"] in DROPPED_ALERTS and a["column"] not in (None, "_row", task["outcome"])
        }
    )
    return {
        "recipe": LIBRARY_RECIPE.format(drop=drop, outcome=task["outcome"]),
        "drop": drop,
        "cv": "random",
        "patterns": [],
        "flags": [],
        "alerts": alerts,
        "cost": {
            "seconds": round(time.perf_counter() - started, 3),
            "input_tokens": 0,
            "output_tokens": 0,
            "usd": 0.0,
        },
        "model": "none",
        "integrity": {},
    }


#: The plain agent's prompt, frozen with the set: its sha256 is in every report. It gets the
#: same file, documentation, facts and vocabulary as LOGOS, and must submit the same shape.
PLAIN_PROMPT = """You are a careful data scientist. In the working directory of a Linux sandbox \
with Python, pandas, numpy, scipy and scikit-learn, and no network, you are given data.csv (one \
dataset; the rows a model will later be scored on are held out and not here), documentation.md \
(its official documentation) and task.json (the outcome column, the prediction task, and every \
fact the owner of the data can tell you; you cannot ask anything else).

Prepare this data so that a fixed modelling procedure, which you cannot change, predicts the \
outcome as well as it honestly can on the held-out rows. Investigate by running code. Every claim \
must come from code you ran.

Reply with one JSON object and nothing else:
- "recipe": Python source that defines fit(train) -> state and transform(frame, state) -> frame. \
train holds the outcome; frame never does. Both are pandas.read_csv of a file like data.csv with \
its defaults. transform must keep the column _row and must not drop rows it is not sure are \
duplicates: a held-out row it drops is scored as a wrong guess. Anything learned from data (an \
imputation value, a scale, an encoding) is learned in fit only: the procedure refits your recipe \
inside each cross-validation fold.
- "drop": columns the models must not use.
- "cv": "random", "group:<column>" or "order:<column>", the split the data's structure needs.
- "patterns": patterns you found, each {"column", "level", "direction": "+" or "-"}, the \
direction of the outcome in that level against the rest. Kinds of pattern: a subgroup with an \
effect, a cluster, an association rule. Report only what the data supports.
- "flags": cells you judge wrong but cannot fix, as [_row, column].
"""


def plain_agent(folder: Path) -> dict[str, Any]:
    raise BenchError(
        "the plain agent's runner comes from bench-s1-adapters (s1/plain.py); merge it first"
    )


def logos(folder: Path, critic: bool = True) -> dict[str, Any]:
    """LOGOS through its API; ``critic=False`` runs it with no independent critic (no critic
    model is set), the same development set, to measure what the critic adds and costs."""
    raise BenchError(
        "the LOGOS arm needs the API client and simulated researcher of bench-s1-adapters and the "
        "handoff of data-agent-prepare; merge them first"
        + ("" if critic else " (asked: --critic off)")
    )


def logos_critic_off(folder: Path) -> dict[str, Any]:
    return logos(folder, critic=False)


ARMS: dict[str, Arm] = {"library": library, "plain_agent": plain_agent, "logos": logos}
#: ``--critic off``: the LOGOS arm without its critic, kept under its own name in the results so
#: the two can be compared on the same set.
CRITIC_OFF: dict[str, Arm] = {"logos_critic_off": logos_critic_off}
