"""The Stack Overflow 2025 facts, checked on the real file when it is on disk."""

import os
from pathlib import Path

import pandas as pd
import pytest

from logos_dataset.data.checks import DataCheck, run_check
from logos_dataset.data.quality import missingness_patterns

pytestmark = pytest.mark.live

_PATH = os.environ.get("LOGOS_SO2025_CSV")


@pytest.fixture(scope="module")
def survey() -> pd.DataFrame:
    if not _PATH or not Path(_PATH).is_file():
        pytest.skip("LOGOS_SO2025_CSV does not point to the Stack Overflow 2025 file")
    return pd.read_csv(_PATH, low_memory=False)


def test_work_experience_above_years_coding(survey):
    check = DataCheck(id="g", kind="not_greater", columns=["WorkExp", "YearsCode"])
    assert run_check(survey, check).failing == 3564


def test_compensation_outside_range(survey):
    check = DataCheck(
        id="r",
        kind="range",
        columns=["ConvertedCompYearly"],
        params={"min": 1000, "max": 1_000_000},
    )
    run = run_check(survey, check)
    assert (run.below, run.above, run.failing) == (724, 46, 770)


def test_remote_work_missing_by_employment(survey):
    found = missingness_patterns(survey, high=0.8, low=0.2, min_cell=5, max_levels=20)
    pair = next(p for p in found if p["column"] == "RemoteWork" and p["by"] == "Employment")
    assert pair["levels"]["Not employed"] == 0.91 and pair["levels"]["Employed"] == 0.11
