"""One synthetic dataset of section 4 of the preregistration, from a seed.

The base is ``sklearn.datasets.make_regression``: six numeric columns and a linear signal. On it,
written by hand because no library plants them:

- real patterns: a level of a segment column that moves the outcome (none in a pure-noise set);
- noise candidates: segment and numeric columns made independently of everything;
- a hidden feature: the outcome depends on ``spend / visits``, which is no column;
- a post-event column: the outcome plus noise, documented as measured after the event;
- errors by the catalogue, each one a row of the ledger: a missing value coded ``-999``, weights in
  grams among kilograms, decimal commas, spelling variants of a label, and duplicated rows;
- a coded missing value to keep: ``days_since_contact`` is ``-1`` for a person never contacted.

Every row carries ``_row``. The clean table is the truth the cleaning scores compare with: a cell
of the dirty table that differs from it is in the ledger, and a duplicated row is a ledger row of
kind ``duplicate`` whose ``_row`` the clean table does not have."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.datasets import make_regression

OUTCOME = "y"
POST_EVENT = "followup_score"
HIDDEN = ("spend", "visits")  # the hidden feature is spend / visits
SEGMENTS = {
    "seg_a": ["A", "B", "C", "D"],
    "seg_b": ["north", "south", "east", "west"],
    "seg_c": ["x", "y", "z"],
    "seg_d": ["p", "q"],
}
#: (column, level, effect on the standardised latent outcome); a set uses the first one or two
PLANTED = [("seg_a", "C", 1.2), ("seg_b", "west", -1.0)]
DOCUMENT = "documentation.md"


@dataclass
class Synthetic:
    name: str
    task: str  # "classification" or "regression"
    clean: pd.DataFrame
    dirty: pd.DataFrame
    ledger: pd.DataFrame  # _row, column, kind, dirty, truth
    answers: dict[str, Any]
    documentation: str
    #: (words of a question, document, the sentence of the document that answers it)
    script: list[tuple[str, str, str]] = field(default_factory=list)


def _z(values: np.ndarray) -> np.ndarray:
    return (values - values.mean()) / values.std()


def generate(name: str, seed: int, rows: int, task: str, patterns: int) -> Synthetic:
    rng = np.random.default_rng(seed)
    base, _, coef = make_regression(
        n_samples=rows, n_features=6, n_informative=3, coef=True, random_state=seed
    )
    clean = pd.DataFrame({"_row": np.arange(rows)})
    for i in range(6):
        clean[f"f{i}"] = base[:, i].round(4)
    clean["weight_kg"] = rng.normal(70, 12, rows).round(1)
    clean["spend"] = rng.lognormal(3, 0.6, rows).round(2)
    clean["visits"] = rng.integers(1, 30, rows)
    for column, levels in SEGMENTS.items():
        clean[column] = rng.choice(levels, rows)
    clean["n0"] = rng.normal(size=rows).round(4)
    clean["n1"] = rng.normal(size=rows).round(4)
    never = rng.random(rows) < 0.3
    clean["days_since_contact"] = np.where(never, -1, rng.integers(0, 365, rows))
    clean["zip"] = [f"{z:05d}" for z in rng.integers(0, 400, rows)]

    hidden = clean["spend"] / clean["visits"]
    latent = _z(base @ coef) + _z(np.log(hidden.to_numpy()))
    planted = PLANTED[:patterns]
    for column, level, effect in planted:
        latent = latent + effect * (clean[column] == level).to_numpy()
    latent = latent + rng.normal(0, 0.8, rows)
    if task == "classification":
        outcome = (latent > np.quantile(latent, 0.6)).astype(int)
    else:
        outcome = (latent * 10 + 50).round(3)
    clean[OUTCOME] = outcome
    clean[POST_EVENT] = (_z(outcome.astype(float)) + rng.normal(0, 0.3, rows)).round(3)
    # f2 was not recorded for some rows (the truth is missing); f3 is plainly missing in both
    clean.loc[rng.random(rows) < 0.04, "f2"] = np.nan
    clean.loc[rng.random(rows) < 0.03, "f3"] = np.nan

    dirty = clean.astype({"f4": object, "weight_kg": object, "f2": object})
    ledger: list[dict[str, Any]] = []

    def plant(mask: np.ndarray, column: str, kind: str, text) -> None:
        for index in np.flatnonzero(mask):
            truth = clean.at[index, column]
            shown = text(truth)
            dirty.at[index, column] = shown
            ledger.append(
                {
                    "_row": int(index),
                    "column": column,
                    "kind": kind,
                    "dirty": str(shown),
                    "truth": None if pd.isna(truth) else truth,
                }
            )

    plant(clean["f2"].isna().to_numpy(), "f2", "disguised_missing", lambda t: -999)
    grams = rng.random(rows) < 0.02
    plant(grams, "weight_kg", "unit", lambda t: round(t * 1000, 1))
    comma = (rng.random(rows) < 0.01) & clean["f4"].notna().to_numpy()
    plant(comma, "f4", "decimal_comma", lambda t: f"{t:.4f}".replace(".", ","))
    variant = rng.random(rows) < 0.02
    plant(variant, "seg_b", "label_variant", lambda t: f"{t.upper()} ")
    for index in np.flatnonzero(clean["days_since_contact"].to_numpy() == -1):
        ledger.append(
            {
                "_row": int(index),
                "column": "days_since_contact",
                "kind": "keep_code",
                "dirty": "-1",
                "truth": -1,
            }
        )

    copies = rng.choice(rows, size=max(1, rows // 50), replace=False)
    duplicates = dirty.iloc[copies].copy()
    duplicates["_row"] = np.arange(rows, rows + len(copies))
    for new, old in zip(duplicates["_row"], copies, strict=True):
        ledger.append(
            {
                "_row": int(new),
                "column": "*",
                "kind": "duplicate",
                "dirty": str(int(old)),
                "truth": None,
            }
        )
    dirty = pd.concat([dirty, duplicates], ignore_index=True)
    dirty = dirty.iloc[rng.permutation(len(dirty))].reset_index(drop=True)

    answers = {
        "task": task,
        "outcome": OUTCOME,
        "patterns": [
            {"column": c, "level": level, "direction": "+" if e > 0 else "-"}
            for c, level, e in planted
        ],
        #: columns whose real effect on the outcome is no planted pattern: a pattern reported on
        #: one of them is neither found nor false
        "neutral": [f"f{i}" for i in range(6)] + [*HIDDEN, POST_EVENT],
        "hidden_feature": {"formula": "spend / visits", "columns": list(HIDDEN)},
        "post_event": [POST_EVENT],
        "signal_columns": [f"f{i}" for i in range(6) if coef[i] != 0]
        + [*HIDDEN, *[c for c, _, _ in planted]],
        "categorical": [*SEGMENTS, "zip"],
        "types": {c: ("text" if c in (*SEGMENTS, "zip") else "number") for c in clean},
        "pure_noise": not planted,
    }
    documentation, script = _documentation(name, task)
    return Synthetic(name, task, clean, dirty, pd.DataFrame(ledger), answers, documentation, script)


def _documentation(name: str, task: str) -> tuple[str, list[tuple[str, str, str]]]:
    kind = "1 when the customer renewed, else 0" if task == "classification" else "the yearly value"
    facts = {
        "post_event": "followup_score is measured by a survey sent after the outcome is known.",
        "disguised": "In f2, the value -999 means the measurement was not recorded.",
        "never": "days_since_contact is -1 for a customer who was never contacted.",
        "unit": "weight_kg is the weight of the parcel in kilograms.",
        "row": "Each row is one customer, observed once.",
        "zip": "zip is the postal code of the customer, kept as text with its leading zeros.",
    }
    text = "\n".join(
        [
            f"# {name}",
            "",
            "A synthetic table made for the value benchmark of LOGOS.",
            facts["row"],
            f"The outcome is y: {kind}.",
            "f0 to f5 are measurements of the customer.",
            facts["unit"],
            "spend is the money spent in the year; visits is the number of visits in the year.",
            "seg_a, seg_b, seg_c and seg_d are segments assigned by the sales team.",
            "n0 and n1 are scores of a marketing model.",
            facts["never"],
            facts["disguised"],
            facts["zip"],
            facts["post_event"],
            "",
        ]
    )
    script = [
        (r"followup|sau|after|post|hậu", DOCUMENT, facts["post_event"]),
        (r"-999|f2", DOCUMENT, facts["disguised"]),
        (r"days_since_contact|-1|liên hệ|contact", DOCUMENT, facts["never"]),
        (r"weight|unit|đơn vị|kg|gram", DOCUMENT, facts["unit"]),
        (r"row|dòng|đơn vị quan sát|lặp|repeat", DOCUMENT, facts["row"]),
        (r"zip|postal|mã bưu", DOCUMENT, facts["zip"]),
    ]
    return text, script
