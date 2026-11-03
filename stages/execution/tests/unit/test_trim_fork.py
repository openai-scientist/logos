"""The fork that trims the top percent of the exposure can change an answer: a slope that a few
extreme exposure values drive does not survive it, and a slope the whole table shows does."""

import numpy as np
import pandas as pd

from logos_execution.data.results import program_result
from logos_execution.report.judge import flags
from tests.data.builders import program, survey_card

ALPHA = 0.05


def _table(outliers: bool, n: int = 2000, seed: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age = rng.normal(0, 1, n)
    y = rng.normal(0, 1, n) + (0.0 if outliers else 0.35 * age)
    if outliers:
        top = np.argsort(age)[-n // 100 :]  # the top 1% of the exposure carries the whole slope
        age[top] += 8.0
        y[top] += 8.0
    return pd.DataFrame(
        {
            "group": "a",
            "age": age.round(4),
            "y": y.round(4),
            "site": "n",
        }
    )


def _verdict(p: float) -> str:
    return "supported" if p < ALPHA else "inconclusive"


def _flags(frame: pd.DataFrame) -> tuple[list[str], float, float]:
    keep = np.ones(len(frame), dtype=bool)
    card = survey_card()
    exposure = {"exposure": ["age"], "reference_level": None, "covariates": []}
    main = program_result(program(**exposure), card, frame, keep, seed=3, permutation_k=0)
    cut = float(np.percentile(frame["age"], 99))
    trimmed = program(
        "H1-fork-trim_exposure",
        population=[{"variable": "age", "levels": [], "min": None, "max": cut}],
        **exposure,
    )
    fork = program_result(trimmed, card, frame, keep, seed=3, permutation_k=0)
    p_main, p_fork = main["estimate"]["p_value"], fork["estimate"]["p_value"]
    verdict = {"hypothesis_id": "H1", "verdict": _verdict(p_fork)}
    return flags("H1", _verdict(p_main), main, [verdict], None, ALPHA), p_main, p_fork


def test_a_slope_that_the_top_percent_of_the_exposure_drives_raises_not_robust():
    raised, p_main, p_fork = _flags(_table(outliers=True))
    assert p_main < ALPHA < p_fork
    assert "not_robust" in raised


def test_a_slope_the_whole_table_shows_survives_the_trim():
    raised, p_main, p_fork = _flags(_table(outliers=False))
    assert p_main < ALPHA and p_fork < ALPHA
    assert "not_robust" not in raised
