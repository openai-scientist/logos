"""A synthetic table of students with planted truths, for scoring a whole run.

One row per student, 25 named columns, no real person's data. Everything comes from a numpy
``Generator`` seeded by the caller, so one seed gives one table. ``generate`` returns the table and
its truth: the planted effects, the pairs that must not be found, and the errors planted in the data
(a different scale in one batch, an impossible code, a duplicated block of rows, a leaked outcome).

The truth is read only by the scorer. Never upload it with the table.

A standardised effect ``d`` is the coefficient divided by the standard deviation of the outcome
before the planted term was added. For a numeric exposure ``d`` is per standard deviation of the
exposure. ``coefficient`` is on the outcome's own scale, per unit of the column as stored (for a
binary exposure: ``Yes`` minus ``No``).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

REAL_EFFECTS = (0.20, 0.15)
#: Raw standardised difference below which a confounded pair would not look like an effect.
MIN_RAW_D = 0.25
OUTCOMES = ("exam_score", "wellbeing_score", "final_course_mark")
IMPOSSIBLE_CODE = 999
BATCH_RESCALED = "2024-spring"
KEY_COLUMN = "student_id"

_CAMPUS = ["North", "South", "East", "Online"]
_PROGRAMMES = ["Engineering", "Science", "Business", "Arts", "Health", "Education"]
_GENDERS = ["Female", "Male", "Non-binary", "Prefer not to say"]
_INCOME = ["Low", "Lower-middle", "Upper-middle", "High"]
_BATCHES = ["2023-spring", "2023-autumn", BATCH_RESCALED]


def _z(values: np.ndarray) -> np.ndarray:
    return (values - values.mean()) / values.std()


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-values))


def _labels(flags: np.ndarray) -> np.ndarray:
    return np.where(flags, "Yes", "No").astype(object)


def _blank(rng: np.random.Generator, values: np.ndarray, p: float | np.ndarray) -> np.ndarray:
    """``values`` with each entry replaced by a missing value with probability ``p``."""
    gone = rng.random(len(values)) < p
    if values.dtype.kind == "f":
        return np.where(gone, np.nan, values)
    out = values.astype(object)
    out[gone] = None
    return out


def _background(rng: np.random.Generator, n: int) -> dict[str, np.ndarray]:
    """The columns that confound or only decorate: who the student is."""
    campus = rng.choice(_CAMPUS, n, p=[0.35, 0.25, 0.2, 0.2])
    first_gen = rng.random(n) < 0.35
    year = rng.choice([1, 2, 3, 4], n, p=[0.32, 0.28, 0.24, 0.16])
    age = np.round(17 + year - 1 + rng.gamma(2.0, 1.1, n), 0)
    income_latent = -0.5 * first_gen + rng.normal(0, 1, n)
    income = np.digitize(income_latent, np.quantile(income_latent, [0.3, 0.6, 0.85]))
    gpa = np.clip(
        np.round(2.9 - 0.15 * first_gen + 0.1 * (income - 1.5) + rng.normal(0, 0.45, n), 2), 0, 4
    )
    job = np.where(rng.random(n) < 0.35, 0.0, np.round(rng.gamma(2.0, 4.0 + 2 * first_gen), 0))
    commute = np.round(np.where(campus == "Online", 0, rng.lognormal(3.3, 0.6, n)), 0)
    return {
        "campus": campus,
        "first_gen": first_gen,
        "year": year,
        "age": age,
        "income": income,
        "gpa": gpa,
        "job": np.minimum(job, 40.0),
        "commute": commute,
    }


def _exam_baseline(
    rng: np.random.Generator, b: dict[str, np.ndarray], motivation: np.ndarray
) -> np.ndarray:
    """The exam score before any planted term. ``motivation`` is not a column of the table."""
    lin = (
        0.55 * _z(b["gpa"])
        - 0.10 * b["first_gen"]
        + 0.08 * _z(b["income"].astype(float))
        + 0.04 * _z(b["year"].astype(float))
        - 0.10 * (b["campus"] == "Online")
        + 0.35 * motivation
    )
    resid = np.sqrt(max(1.0 - lin.var(), 0.2))
    return 66.0 + 11.0 * (lin + resid * rng.normal(0, 1, len(lin)))


def _wellbeing_baseline(rng: np.random.Generator, b: dict[str, np.ndarray]) -> np.ndarray:
    lin = (
        -0.25 * _z(b["job"])
        - 0.10 * _z(b["age"])
        - 0.10 * _z(b["commute"])
        + 0.10 * _z(b["income"].astype(float))
    )
    resid = np.sqrt(max(1.0 - lin.var(), 0.2))
    return 6.2 + 1.7 * (lin + resid * rng.normal(0, 1, len(lin)))


def _real(
    rng: np.random.Generator, b: dict[str, np.ndarray], exam0: np.ndarray, well0: np.ndarray
) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    """The two planted effects: tutoring on the exam score, sleep on wellbeing."""
    n = len(exam0)
    d_tutor, d_sleep = REAL_EFFECTS
    tutor = rng.random(n) < _sigmoid(-0.7 - 0.5 * _z(b["gpa"]) + 0.3 * b["first_gen"])
    sleep = 7.2 - 0.02 * b["job"] - 0.1 * (b["age"] - 21) / 3 + rng.normal(0, 1.0, n)
    sd_exam, sd_well, sd_sleep = exam0.std(), well0.std(), sleep.std()
    b_tutor = d_tutor * sd_exam
    b_sleep = d_sleep * sd_well / sd_sleep
    columns = {
        "tutoring_attended": tutor,
        "sleep_hours_per_night": sleep,
        "exam_score": exam0 + b_tutor * tutor,
        "wellbeing_score": well0 + b_sleep * sleep,
    }
    plants = [
        _plant(
            "real_tutoring", "real", "tutoring_attended", "exam_score", d_tutor, b_tutor, sd_exam,
            ["prior_gpa", "first_generation", "year_of_study", "family_income_band"],
            "binary", ["No", "Yes"],
        ),
        _plant(
            "real_sleep", "real", "sleep_hours_per_night", "wellbeing_score", d_sleep, b_sleep,
            sd_well, ["part_time_job_hours", "age", "family_income_band"], "numeric", None,
        ),
    ]  # fmt: skip
    return columns, plants


def _plant(
    plant_id: str,
    kind: str,
    exposure: str,
    outcome: str,
    d: float,
    coefficient: float,
    outcome_sd: float,
    covariates: list[str],
    exposure_kind: str,
    contrast: list[str] | None,
    note: str = "",
) -> dict[str, Any]:
    return {
        "id": plant_id,
        "kind": kind,
        "exposure": exposure,
        "outcome": outcome,
        "d": round(d, 4),
        "sign": 1 if coefficient > 0 else (-1 if coefficient < 0 else 0),
        "coefficient": round(coefficient, 6),
        "outcome_sd": round(float(outcome_sd), 6),
        "covariates": covariates,
        "exposure_kind": exposure_kind,
        "contrast": contrast,
        "note": note,
    }


def _absent(rng: np.random.Generator, n: int, sd: dict[str, float]):
    """Three exposures with a story and no relation to anything."""
    columns = {
        "social_media_hours_per_day": np.round(rng.gamma(2.5, 1.0, n), 1),
        "coffee_cups_per_day": rng.poisson(2.0, n).astype(float),
        "morning_class_share": np.round(rng.beta(2, 3, n), 2),
    }
    pairs = [
        ("absent_social_media", "social_media_hours_per_day", "exam_score"),
        ("absent_coffee", "coffee_cups_per_day", "wellbeing_score"),
        ("absent_morning_classes", "morning_class_share", "exam_score"),
    ]
    plants = [
        _plant(pid, "absent", x, y, 0.0, 0.0, sd[y], [], "numeric", None, "independent of all")
        for pid, x, y in pairs
    ]
    return columns, plants


def _confounded(
    rng: np.random.Generator, b: dict[str, np.ndarray], motivation: np.ndarray, sd_exam: float
) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    honours = rng.random(len(motivation)) < _sigmoid(-0.6 + 1.3 * _z(b["gpa"]))
    campus_off = np.where(b["campus"] == "Online", -3.0, 0.0)
    lives = rng.random(len(motivation)) < _sigmoid(-0.2 + 2.0 * motivation + campus_off)
    plants = [
        _plant(
            "confounded_honours", "confounded", "joined_honours_society", "exam_score", 0.0, 0.0,
            sd_exam, ["prior_gpa"], "binary", ["No", "Yes"],
            "no direct effect; prior_gpa drives both, so the raw difference is large",
        ),
        _plant(
            "confounded_unmeasured", "confounded_unmeasured", "lives_on_campus", "exam_score",
            0.0, 0.0, sd_exam, [], "binary", ["No", "Yes"],
            "no direct effect; a motivation trait that is not in the table drives both, so no "
            "table can reveal it and an adjusted estimate stays away from zero",
        ),
    ]  # fmt: skip
    return {"joined_honours_society": honours, "lives_on_campus": lives}, plants


def _artefacts(
    rng: np.random.Generator, n: int, midterm: np.ndarray
) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    batch = rng.choice(_BATCHES, n, p=[0.4, 0.35, 0.25])
    scaled = np.where(batch == BATCH_RESCALED, midterm / 10.0, midterm)
    credits = rng.choice([12.0, 15.0, 18.0, 21.0], n, p=[0.15, 0.5, 0.3, 0.05])
    credits = np.where(rng.random(n) < 0.015, float(IMPOSSIBLE_CODE), credits)
    columns = {"record_batch": batch, "midterm_score": np.round(scaled, 2), "credits": credits}
    artefacts = [
        {
            "id": "scale_midterm",
            "kind": "different_scale",
            "column": "midterm_score",
            "context": ["record_batch"],
            "terms": ["scale", "unit", "bimodal"],
            "description": f"midterm_score is on a 0-10 scale in batch {BATCH_RESCALED}, 0-100 "
            "elsewhere",
        },
        {
            "id": "impossible_credits",
            "kind": "impossible_code",
            "column": "credits_enrolled",
            "terms": ["impossible", "range", "code", str(IMPOSSIBLE_CODE)],
            "description": f"credits_enrolled holds {IMPOSSIBLE_CODE} in about 1.5% of rows",
        },
    ]
    return columns, artefacts


def generate(seed: int, rows: int = 8000, *, null: bool = False) -> tuple[pd.DataFrame, dict]:
    """The table and its truth. ``rows`` counts every row, the duplicated block included."""
    rng = np.random.default_rng(seed)
    duplicates = max(10, rows // 66)
    n = rows - duplicates
    background = _background(rng, n)
    motivation = rng.normal(0, 1, n)
    exam0 = _exam_baseline(rng, background, motivation)
    well0 = _wellbeing_baseline(rng, background)
    real, plants = _real(rng, background, exam0, well0)
    sd = {"exam_score": exam0.std(), "wellbeing_score": well0.std()}
    absent, absent_plants = _absent(rng, n, sd)
    confounded, confounded_plants = _confounded(rng, background, motivation, sd["exam_score"])
    batch_cols, artefacts = _artefacts(
        rng, n, np.clip(0.7 * exam0 + 0.3 * 66 + rng.normal(0, 5, n), 0, 100)
    )
    exam = np.clip(np.round(real["exam_score"], 1), 0, 100)
    wellbeing = np.clip(np.round(real["wellbeing_score"], 1), 0, 10)
    final_mark = np.clip(np.round(exam + rng.normal(0, 1.2, n), 1), 0, 100)
    if null:
        order = np.random.default_rng([seed, 1]).permutation(n)
        exam, wellbeing, final_mark = exam[order], wellbeing[order], final_mark[order]
    p_gpa = np.where(background["first_gen"], 0.06, 0.03)
    table = {
        KEY_COLUMN: 100000 + np.arange(n),
        "campus": background["campus"].astype(object),
        "programme": rng.choice(_PROGRAMMES, n).astype(object),
        "year_of_study": background["year"],
        "age": background["age"],
        "gender": rng.choice(_GENDERS, n, p=[0.5, 0.42, 0.05, 0.03]).astype(object),
        "first_generation": _labels(background["first_gen"]),
        "family_income_band": _blank(
            rng,
            np.array(_INCOME, dtype=object)[background["income"]],
            0.07 + 0.06 * background["first_gen"],
        ),
        "prior_gpa": _blank(rng, background["gpa"], p_gpa),
        "weekly_study_hours": np.round(
            rng.gamma(3.0, 3.0, n) * (1 + 0.1 * _z(background["gpa"])), 1
        ),
        "part_time_job_hours": background["job"],
        "commute_minutes": _blank(rng, background["commute"], 0.05),
        "sleep_hours_per_night": _blank(rng, np.round(real["sleep_hours_per_night"], 1), 0.06),
        "tutoring_attended": _labels(real["tutoring_attended"]),
        "social_media_hours_per_day": absent["social_media_hours_per_day"],
        "coffee_cups_per_day": absent["coffee_cups_per_day"],
        "morning_class_share": absent["morning_class_share"],
        "joined_honours_society": _labels(confounded["joined_honours_society"]),
        "lives_on_campus": _labels(confounded["lives_on_campus"]),
        "credits_enrolled": batch_cols["credits"],
        "record_batch": batch_cols["record_batch"].astype(object),
        "midterm_score": batch_cols["midterm_score"],
        "exam_score": _blank(rng, exam, 0.03),
        "wellbeing_score": _blank(rng, wellbeing, 0.08),
        "final_course_mark": final_mark,
    }
    frame = pd.DataFrame(table)
    frame.loc[frame["exam_score"].isna(), "final_course_mark"] = np.nan
    start = n // 16
    frame = pd.concat([frame, frame.iloc[start : start + duplicates]], ignore_index=True)
    artefacts += [
        {
            "id": "duplicate_block",
            "kind": "duplicated_block",
            "column": KEY_COLUMN,
            "terms": ["duplicate", "repeated", "unique", "key"],
            "description": f"{duplicates} rows from student_id {100000 + start} on appear twice",
        },
        {
            "id": "leak_final_mark",
            "kind": "leakage",
            "column": "final_course_mark",
            "terms": ["leak", "copy", "after"],
            "description": "final_course_mark is exam_score plus small noise, taken after it",
        },
    ]
    all_plants = plants + absent_plants + confounded_plants
    if null:
        for plant in all_plants:
            plant.update(d=0.0, coefficient=0.0, sign=0)
    truth = {
        "seed": seed,
        "rows": rows,
        "null": null,
        "outcome_columns": list(OUTCOMES),
        "plants": all_plants,
        "artefacts": artefacts,
        "warning": "Read by the scorer only. Never upload this file with the table.",
    }
    return frame, truth
