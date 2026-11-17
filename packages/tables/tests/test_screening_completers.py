"""The check of who is left: the rows that have an outcome against the rows that lack it."""

import numpy as np
import pandas as pd

from logos_tables.screening import screening
from tests.screening_args import build

ROWS = 4000


def _survey(seed: int = 2) -> pd.DataFrame:
    """An outcome that younger people leave empty more often, beside columns unrelated to it."""
    rng = np.random.default_rng(seed)
    age = rng.choice(["18-24", "25-34", "35+"], ROWS, p=[0.3, 0.4, 0.3]).astype(object)
    gone = rng.random(ROWS) < np.where(age == "18-24", 0.6, 0.2)
    return pd.DataFrame(
        {
            "age": age,
            "area": rng.choice(["north", "south", "east"], ROWS).astype(object),
            "y": pd.Series(rng.normal(size=ROWS)).mask(gone),
            "tenure": rng.normal(10, 3, ROWS),
        }
    )


def _hits(frame: pd.DataFrame, args: dict) -> list[dict]:
    answer = screening(frame, args)["screening"]
    return [f for f in answer["findings"] if f["check_id"] == "completers"]


def _args(**more) -> dict:
    return build(numeric=["tenure"], outcomes=["y"], **more)


def test_the_column_that_tells_who_answered_is_a_finding():
    frame = _survey()
    [hit] = _hits(frame, _args())
    assert hit["columns"] == ["y", "age"]
    assert hit["counts"]["n_filled"] == int(frame["y"].notna().sum())
    assert hit["counts"]["n_missing"] == int(frame["y"].isna().sum())
    assert hit["statistic"]["name"] == "completers_effect"
    assert hit["statistic"]["value"] > 0.2


def test_the_values_of_the_outcome_are_never_read():
    frame = _survey()
    first = _hits(frame, _args())
    assert _hits(frame.assign(y=frame["y"] * -9.0), _args()) == first
    # positive control: another mask is another answer
    other = frame.assign(y=frame["y"].where(frame["age"] != "35+", 1.0))
    assert _hits(other, _args()) != first
