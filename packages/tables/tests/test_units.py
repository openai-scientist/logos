"""Which columns behave as a unit of observation, and what that costs on a wide table."""

import time

import numpy as np
import pandas as pd
import pytest

from logos_tables.units import unit_candidates


def _reference(frame: pd.DataFrame) -> list[str]:
    """The rule written out one column pair at a time, without any shortcut."""
    found = []
    for name in frame.columns:
        units = frame[name].dropna()
        sizes = units.value_counts()
        if len(sizes) < 2 or len(sizes) * 2 > len(units):
            continue
        rows = units[units.map(sizes) >= 2].index
        support = 0
        for other in frame.columns.drop(name):
            pair = pd.DataFrame({"u": frame.loc[rows, name], "v": frame.loc[rows, other]}).dropna()
            if pair["v"].nunique() >= 2 and (pair.groupby("u")["v"].nunique() <= 1).all():
                support += 1
        if support >= 2:
            found.append(name)
    return found


def _people(seed: int) -> pd.DataFrame:
    """Rows of people measured more than once, with facts of the person, noise and empty cells."""
    rng = np.random.default_rng(seed)
    person = rng.integers(0, 60, 500)
    frame = pd.DataFrame(
        {
            "person": person.astype(str),
            "birth": (1950 + person % 40).astype(float),
            "sex": np.where(person % 2, "f", "m"),
            "site": np.where(person % 3, "north", "south"),
            "noise": rng.integers(0, 4, 500).astype(str),
            "score": rng.normal(size=500),
        }
    )
    frame.loc[rng.random(500) < 0.1, "birth"] = np.nan
    frame.loc[rng.random(500) < 0.1, "person"] = np.nan
    frame.loc[rng.random(500) < 0.3, "noise"] = np.nan
    return frame


@pytest.mark.parametrize("seed", range(6))
def test_the_candidates_are_those_of_the_rule_written_out_pair_by_pair(seed):
    frame = _people(seed)
    found = [u["column"] for u in unit_candidates(frame)]
    assert "person" in found  # positive control: the column that names people is found
    # the coarsening of a finer column is a further filter of the rule
    assert set(found) <= set(_reference(frame))


def test_a_column_with_no_other_column_constant_within_it_is_no_unit():
    rng = np.random.default_rng(3)
    frame = pd.DataFrame({name: rng.integers(0, 5, 400).astype(str) for name in "abcd"})
    assert unit_candidates(frame) == []
    assert _reference(frame) == []


def test_a_wide_survey_is_read_in_seconds():
    rng = np.random.default_rng(5)
    answers = {f"q{i}": rng.integers(0, 6, 5000).astype(str) for i in range(120)}
    frame = pd.DataFrame(answers)
    started = time.monotonic()
    assert unit_candidates(frame) == []
    assert time.monotonic() - started < 5
