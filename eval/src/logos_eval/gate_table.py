"""A synthetic clinic follow-up table with planted truths, for the gates of the default plan.

One row per discharged patient, 20 columns. It differs from ``planted_table`` in these ways:

- 20 columns, not 25, and 18 exposure-outcome pairs.
- A binary outcome (``readmitted``, about one patient in five) next to a numeric one.
- Skewed background columns: a log-normal severity index and income, and a count of earlier
  admissions that grows with severity.
- A mediator: ``discharge_pain`` is caused by ``physio_hours`` and lowers ``recovery_score``, so
  the planted effect of physio is the total effect and adjusting for the mediator hides part of it.
- A null world that keeps the measured confounding (severity, age and income still drive exposures
  and outcomes) and removes every direct effect and the unmeasured confounder. ``planted_table``
  shuffles the outcomes instead, which also removes the confounding.
- No planted data errors: no duplicate block, no rescaled batch, no impossible code.

Everything comes from a numpy ``Generator`` seeded by the caller. ``generate`` returns the table and
its truth; the truth is read by the scorer only.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

KEY_COLUMN = "patient_id"
NUMERIC_OUTCOME, BINARY_OUTCOME = "recovery_score", "readmitted"
OUTCOMES = (NUMERIC_OUTCOME, BINARY_OUTCOME)
EXPOSURES = (
    "rehab_sessions",
    "home_support",
    "adherence_pct",
    "physio_hours",
    "caffeine_cups",
    "screen_hours",
    "uses_cane",
    "night_visits",
    "diet_quality",
)
MEDIATOR = "discharge_pain"
#: The standardised effect of a real exposure on the numeric outcome, per standard deviation of a
#: numeric exposure.
D_REHAB, D_PHYSIO = 0.18, 0.20
#: The log odds ratio of a real exposure on readmission: for home support against none, and per
#: standard deviation of adherence.
LOG_OR_SUPPORT, LOG_OR_ADHERENCE = -0.6, -0.5
_SITES = ["Central", "North", "Coast", "Valley"]


def _z(values: np.ndarray) -> np.ndarray:
    return (values - values.mean()) / values.std()


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-values))


def _labels(flags: np.ndarray, yes: str = "Yes", no: str = "No") -> np.ndarray:
    return np.where(flags, yes, no).astype(object)


def _blank(rng: np.random.Generator, values: np.ndarray, p: float) -> np.ndarray:
    """``values`` (floats) with each entry replaced by a missing value with probability ``p``."""
    return np.where(rng.random(len(values)) < p, np.nan, values)


def _plant(
    plant_id: str, kind: str, exposure: str, outcome: str, sign: int, note: str = ""
) -> dict[str, Any]:
    return {
        "id": plant_id,
        "kind": kind,
        "exposure": exposure,
        "outcome": outcome,
        "sign": sign,
        "note": note,
    }


def _plants(null: bool) -> list[dict[str, Any]]:
    """The planted pairs. In the null world every pair is ``absent`` and has no sign."""
    pairs = [
        ("real_rehab", "real", "rehab_sessions", NUMERIC_OUTCOME, 1, ""),
        ("real_support", "real", "home_support", BINARY_OUTCOME, -1, ""),
        ("real_adherence", "real", "adherence_pct", BINARY_OUTCOME, -1, ""),
        (
            "real_physio",
            "real",
            "physio_hours",
            NUMERIC_OUTCOME,
            1,
            "total effect; discharge_pain carries it",
        ),
        ("absent_caffeine", "absent", "caffeine_cups", NUMERIC_OUTCOME, 0, "independent of all"),
        ("absent_screen", "absent", "screen_hours", BINARY_OUTCOME, 0, "independent of all"),
        (
            "confounded_cane",
            "confounded",
            "uses_cane",
            NUMERIC_OUTCOME,
            0,
            "no direct effect; severity and age drive both",
        ),
        (
            "confounded_night",
            "confounded",
            "night_visits",
            BINARY_OUTCOME,
            0,
            "no direct effect; severity drives both",
        ),
        (
            "confounded_diet",
            "confounded_unmeasured",
            "diet_quality",
            NUMERIC_OUTCOME,
            0,
            "no direct effect; a frailty trait that is not in the table drives both",
        ),
    ]
    return [
        _plant(pid, "absent" if null else kind, x, y, 0 if null else s, note)
        for pid, kind, x, y, s, note in pairs
    ]


def generate(seed: int, rows: int = 8000, *, null: bool = False) -> tuple[pd.DataFrame, dict]:
    """The table and its truth. ``null`` removes every direct effect and the unmeasured
    confounder, and keeps the measured confounding."""
    rng = np.random.default_rng(seed)
    n = rows
    effect = 0.0 if null else 1.0
    site = rng.choice(_SITES, n, p=[0.4, 0.25, 0.2, 0.15])
    age = np.clip(np.round(rng.normal(64, 12, n), 0), 30, 95)
    female = rng.random(n) < 0.52
    severity = rng.lognormal(0.0, 0.6, n)
    sev = _z(severity)
    admissions = rng.poisson(0.7 * np.exp(0.4 * sev)).astype(float)
    income = rng.lognormal(3.4, 0.5, n)
    inc = _z(income)
    age_z = _z(age)
    frailty = rng.normal(0, 1, n)
    hidden = 0.0 if null else 1.0

    rehab = np.round(np.clip(8 - 1.5 * sev + rng.normal(0, 3, n), 0, None), 0)
    support = rng.random(n) < _sigmoid(-0.3 + 0.5 * inc - 0.4 * sev)
    adherence = np.clip(np.round(72 - 3 * age_z + 2 * inc + rng.normal(0, 10, n), 0), 0, 100)
    physio = np.clip(np.round(4 - 0.8 * age_z + rng.normal(0, 1.5, n), 1), 0, None)
    caffeine = rng.poisson(2.0, n).astype(float)
    screen = np.round(rng.gamma(2.5, 1.0, n), 1)
    cane = rng.random(n) < _sigmoid(-1.4 + 0.7 * age_z + 0.8 * sev)
    night = rng.poisson(np.exp(0.3 + 0.5 * sev)).astype(float)
    diet = 5 - 0.9 * hidden * frailty + rng.normal(0, 1, n)

    pain_latent = 0.7 * sev - 0.8 * effect * _z(physio) + 0.6 * rng.normal(0, 1, n)
    pain = np.clip(np.round(5 + 1.5 * pain_latent, 1), 0, 10)

    base = -0.5 * sev - 0.25 * age_z + 0.1 * inc - 0.3 * hidden * frailty
    noise = rng.normal(0, 0.8, n)
    recovery0 = base + noise
    sd0 = recovery0.std()
    recovery = 50 + 10 * (
        recovery0 + effect * D_REHAB * sd0 * _z(rehab) - 0.25 * effect * pain_latent
    )
    logit = (
        -1.7
        + 0.5 * sev
        + 0.3 * age_z
        - 0.2 * inc
        + 0.35 * _z(admissions)
        + 0.3 * hidden * frailty
        + effect * (LOG_OR_SUPPORT * support + LOG_OR_ADHERENCE * _z(adherence))
    )
    readmitted = rng.random(n) < _sigmoid(logit)

    recovery = np.round(recovery, 1)
    table = {
        KEY_COLUMN: 200000 + np.arange(n),
        "site": site.astype(object),
        "age_years": age,
        "sex": _labels(female, "Female", "Male"),
        "baseline_severity": np.round(severity, 3),
        "prior_admissions": admissions,
        "income_k": _blank(rng, np.round(income, 1), 0.06),
        "rehab_sessions": rehab,
        "home_support": _labels(support),
        "adherence_pct": _blank(rng, adherence, 0.05),
        "physio_hours": physio,
        "caffeine_cups": caffeine,
        "screen_hours": screen,
        "uses_cane": _labels(cane),
        "night_visits": night,
        "diet_quality": np.round(diet, 2),
        MEDIATOR: pain,
        NUMERIC_OUTCOME: _blank(rng, recovery, 0.03),
        BINARY_OUTCOME: _labels(readmitted),
        "followup_score": np.round(recovery + rng.normal(0, 0.4, n), 1),
    }
    truth = {
        "seed": seed,
        "rows": rows,
        "null": null,
        "plants": _plants(null),
        "warning": "Read by the scorer only. Never upload this file with the table.",
    }
    return pd.DataFrame(table), truth
