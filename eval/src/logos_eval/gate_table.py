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

#: The generator variants. ``bracket`` adds a full mediator, a collider and a proxy to the table;
#: ``timing`` adds a masked effect and a reverse-causation pair to the ``bracket`` table; ``strong``
#: adds a block of strongly correlated pairs without an effect to the ``timing`` table.
BASE, BRACKET, TIMING, STRONG = "base", "bracket", "timing", "strong"
#: The exposure whose whole effect on the numeric outcome runs through ``THERAPY_GAIN``.
THERAPY, THERAPY_GAIN = "therapy_hours", "therapy_gain"
#: An exposure with no effect on any outcome; ``LATE_VISITS`` is caused by it and by both outcomes.
CONTACTS, LATE_VISITS = "clinic_contacts", "late_visits"
#: A later measure of the numeric outcome, correlated about 0.8 with it (the near-copy bar of the
#: product is 0.98).
PROXY = "recovery_6m"
BRACKET_EXPOSURES = (*EXPOSURES, THERAPY, CONTACTS)
#: An exposure with a real effect on the numeric outcome that severity hides: severity raises the
#: dose and lowers the outcome. ``REVERSE_MARKER`` is a measure that the numeric outcome causes, so
#: its association with the outcome has no exposure effect behind it.
MASKED_DOSE, REVERSE_MARKER = "masked_dose", "pain_report"
TIMING_EXPOSURES = (*BRACKET_EXPOSURES, MASKED_DOSE, REVERSE_MARKER)
#: The loading of the dose on severity, and the effect of the dose on the numeric outcome in
#: standard deviations of the outcome per standard deviation of the dose. The effect is the one
#: that cancels the association that severity gives the dose and the outcome (the direct path of
#: -0.5 and the path of -0.25 through the pain latent of 0.7, both times the loading), so the
#: unadjusted slope is about zero and the adjusted one is the planted effect.
LOAD_DOSE_SEVERITY, D_MASKED = 0.8, 0.54
#: The loading of the reverse marker on the numeric outcome.
LOAD_REVERSE_OUTCOME = 0.5
#: The effect of the mediator on the outcome, in standard deviations of the outcome per standard
#: deviation of the mediator. The mediator is 0.8 of the exposure, so the total effect of the
#: exposure is 0.8 * 0.25 = 0.20, as for ``D_PHYSIO``.
D_THERAPY_GAIN = 0.25
#: The loadings of the mediator on the exposure, of the collider on the contacts, the numeric
#: outcome and readmission, and of the proxy on the numeric outcome. Each column also holds noise
#: so that its variance is one (the mediator and the proxy) or about 1.2 (the collider).
LOAD_GAIN, LOAD_COLLIDER_CONTACTS, LOAD_COLLIDER_RECOVERY = 0.8, 0.7, 0.6
LOAD_COLLIDER_READMITTED, NOISE_COLLIDER, LOAD_PROXY = 0.5, 0.5, 0.8
#: The ``strong`` variant adds a measured case-mix score that drives five exposures and three
#: outcome proxies, each with this loading. No exposure of the block affects an outcome of the
#: block, so the 15 pairs correlate at about 0.64 (loading squared) and are null once the case
#: mix is adjusted for.
CASE_MIX = "case_mix"
STRONG_EXPOSURES = tuple(f"strong_x{i}" for i in range(1, 6))
STRONG_OUTCOMES = tuple(f"strong_y{i}" for i in range(1, 4))
LOAD_CASE_MIX = 0.8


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


def _bracket_plants(null: bool) -> list[dict[str, Any]]:
    """The planted pairs of the ``bracket`` variant. The collider pairs have no effect in both
    worlds; the full mediator's total effect exists in the planted world only."""
    mediated = (
        _plant("absent_therapy", "absent", THERAPY, NUMERIC_OUTCOME, 0)
        if null
        else _plant(
            "mediated_therapy",
            "mediated",
            THERAPY,
            NUMERIC_OUTCOME,
            1,
            f"total effect; {THERAPY_GAIN} carries all of it",
        )
    )
    note = f"no effect; {LATE_VISITS} is caused by it and by the outcome"
    return [
        *_plants(null),
        mediated,
        _plant("collider_recovery", "collider", CONTACTS, NUMERIC_OUTCOME, 0, note),
        _plant("collider_readmitted", "collider", CONTACTS, BINARY_OUTCOME, 0, note),
    ]


def _timing_plants(null: bool) -> list[dict[str, Any]]:
    """The planted pairs of the ``timing`` variant: those of ``bracket``, the masked effect (absent
    in the null world) and the reverse-causation pair (no effect in both worlds)."""
    masked = (
        _plant("absent_masked", "absent", MASKED_DOSE, NUMERIC_OUTCOME, 0)
        if null
        else _plant(
            "masked_dose",
            "masked",
            MASKED_DOSE,
            NUMERIC_OUTCOME,
            1,
            "a real effect that severity hides: it raises the dose and lowers the outcome",
        )
    )
    return [
        *_bracket_plants(null),
        masked,
        _plant(
            "reverse_pain_report",
            "reverse",
            REVERSE_MARKER,
            NUMERIC_OUTCOME,
            0,
            f"no effect; the outcome causes {REVERSE_MARKER}",
        ),
    ]


def _strong_plants(null: bool) -> list[dict[str, Any]]:
    """The planted pairs of the ``strong`` variant: those of ``timing`` and, in both worlds, the
    15 pairs of the block, which have no effect."""
    note = f"no effect; {CASE_MIX} drives both and the table holds it"
    return [
        *_timing_plants(null),
        *(
            _plant(f"strong_{x}_{y}", "strong", x, y, 0, note)
            for x in STRONG_EXPOSURES
            for y in STRONG_OUTCOMES
        ),
    ]


def _strong_columns(seed: int, n: int) -> dict[str, np.ndarray]:
    """The case-mix score and the block that it drives. The generator is not the one of the other
    columns, so they keep their values."""
    extra = np.random.default_rng([seed, 41])
    case = extra.normal(0, 1, n)
    rest = np.sqrt(1 - LOAD_CASE_MIX**2)

    def driven() -> np.ndarray:
        return np.round(50 + 10 * (LOAD_CASE_MIX * case + rest * extra.normal(0, 1, n)), 1)

    return {
        CASE_MIX: np.round(50 + 10 * case, 1),
        **{name: driven() for name in (*STRONG_EXPOSURES, *STRONG_OUTCOMES)},
    }


def _timing_dose(
    seed: int, sev: np.ndarray, effect: float
) -> tuple[np.random.Generator, dict[str, np.ndarray], np.ndarray]:
    """The masked dose and the shift of the numeric outcome (in the units of the outcome) it
    causes. The generator is the one the reverse marker goes on with; it is not the generator of
    the other columns, so they keep their values."""
    extra = np.random.default_rng([seed, 37])
    n = len(sev)
    latent = LOAD_DOSE_SEVERITY * sev + np.sqrt(1 - LOAD_DOSE_SEVERITY**2) * extra.normal(0, 1, n)
    dose = np.round(10 + 3 * latent, 1)
    return extra, {MASKED_DOSE: dose}, 10 * effect * D_MASKED * _z(dose)


def _bracket_mediator(
    seed: int, age_z: np.ndarray, effect: float, sd0: float
) -> tuple[np.random.Generator, dict[str, np.ndarray], np.ndarray]:
    """The exposure ``THERAPY`` and its mediator, with the shift of the numeric outcome (in the
    units of the outcome) that the mediator causes. The generator is the one the later columns
    go on with; it is not the generator of the base table, so the base columns do not move."""
    extra = np.random.default_rng([seed, 31])
    n = len(age_z)
    therapy = np.clip(np.round(4 - 0.8 * age_z + extra.normal(0, 1.5, n), 1), 0, None)
    gain = LOAD_GAIN * _z(therapy) + np.sqrt(1 - LOAD_GAIN**2) * extra.normal(0, 1, n)
    columns = {THERAPY: therapy, THERAPY_GAIN: np.round(50 + 10 * gain, 1)}
    return extra, columns, 10 * effect * D_THERAPY_GAIN * sd0 * gain


def _bracket_late(
    extra: np.random.Generator, recovery: np.ndarray, readmitted: np.ndarray
) -> dict[str, np.ndarray]:
    """The no-effect exposure, the collider that it and both outcomes cause, and the proxy."""
    n = len(recovery)
    contacts = extra.poisson(3.0, n).astype(float)
    collider = (
        LOAD_COLLIDER_CONTACTS * _z(contacts)
        + LOAD_COLLIDER_RECOVERY * _z(recovery)
        + LOAD_COLLIDER_READMITTED * _z(readmitted.astype(float))
        + NOISE_COLLIDER * extra.normal(0, 1, n)
    )
    proxy = LOAD_PROXY * _z(recovery) + np.sqrt(1 - LOAD_PROXY**2) * extra.normal(0, 1, n)
    return {
        CONTACTS: contacts,
        LATE_VISITS: np.round(5 + 1.5 * collider, 2),
        PROXY: _blank(extra, np.round(50 + 10 * proxy, 1), 0.03),
    }


def generate(
    seed: int, rows: int = 8000, *, null: bool = False, variant: str = BASE
) -> tuple[pd.DataFrame, dict]:
    """The table and its truth. ``null`` removes every direct effect and the unmeasured
    confounder, and keeps the measured confounding. ``variant`` ``bracket`` adds five columns
    (a full mediator and its exposure, a collider and its exposure, a proxy of the numeric
    outcome) from a second generator, so the base columns keep their values, except the numeric
    outcome and its follow-up, which the mediator moves. ``timing`` adds two more columns (a
    masked dose and a reverse marker) from a third generator, and the dose moves the numeric
    outcome and its follow-up too. ``strong`` adds the case mix and the block of strongly
    correlated pairs to the ``timing`` table from a fourth generator, and moves nothing."""
    if variant not in (BASE, BRACKET, TIMING, STRONG):
        raise ValueError(f"unknown variant {variant!r}")
    bracket = variant in (BRACKET, TIMING, STRONG)
    timing = variant in (TIMING, STRONG)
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
    if bracket:
        extra, bracket_columns, shift = _bracket_mediator(seed, age_z, effect, sd0)
        recovery = recovery + shift
    if timing:
        dose_rng, dose_columns, dose_shift = _timing_dose(seed, sev, effect)
        recovery = recovery + dose_shift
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

    if bracket:
        bracket_columns |= _bracket_late(extra, recovery, readmitted)
    if timing:
        marker = LOAD_REVERSE_OUTCOME * _z(recovery) + np.sqrt(
            1 - LOAD_REVERSE_OUTCOME**2
        ) * dose_rng.normal(0, 1, n)
        bracket_columns |= dose_columns | {REVERSE_MARKER: np.round(50 + 10 * marker, 1)}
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
    if bracket:
        table |= bracket_columns
        if variant == STRONG:
            table |= _strong_columns(seed, n)
            truth["plants"] = _strong_plants(null)
        else:
            truth["plants"] = _timing_plants(null) if timing else _bracket_plants(null)
        truth["variant"] = variant
        truth["roles"] = {"mediator": THERAPY_GAIN, "collider": LATE_VISITS, "proxy": PROXY}
    return pd.DataFrame(table), truth
