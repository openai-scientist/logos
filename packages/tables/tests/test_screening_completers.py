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


def test_cells_missing_at_random_name_no_column():
    frame = _survey()
    rng = np.random.default_rng(8)
    frame["y"] = pd.Series(rng.normal(size=ROWS)).mask(rng.random(ROWS) < 0.4)
    assert _hits(frame, _args()) == []


def test_a_number_that_tells_who_answered_is_a_finding_too():
    frame = _survey()
    rng = np.random.default_rng(3)
    frame["y"] = pd.Series(rng.normal(size=ROWS)).mask(frame["tenure"] > 11)
    columns = [h["columns"][1] for h in _hits(frame, _args())]
    assert columns == ["tenure"]


def test_the_values_of_the_outcome_are_never_read():
    frame = _survey()
    first = _hits(frame, _args())
    assert _hits(frame.assign(y=frame["y"] * -9.0), _args()) == first
    # positive control: another mask is another answer
    other = frame.assign(y=frame["y"].where(frame["age"] != "35+", 1.0))
    assert _hits(other, _args()) != first


def test_rows_a_gate_closes_are_not_compared():
    # the outcome is never asked of the 35+ rows: they are no non-answer, and age must not name
    # itself the strongest difference only because of them
    frame = _survey()
    rng = np.random.default_rng(4)
    frame["y"] = pd.Series(rng.normal(size=ROWS)).mask(
        (frame["area"] == "north") & (rng.random(ROWS) < 0.7)
    )
    frame.loc[frame["age"] == "35+", "y"] = np.nan
    # positive control: among the rows asked, area tells who answered
    assert [h["columns"][1] for h in _hits(frame, _args())] == ["area"]
    # the same table with no area effect names nothing, though 35+ is empty on every row
    plain = frame.assign(y=pd.Series(rng.normal(size=ROWS)).mask(rng.random(ROWS) < 0.3))
    plain.loc[plain["age"] == "35+", "y"] = np.nan
    assert _hits(plain, _args()) == []


def test_the_most_different_column_comes_first():
    frame = _survey()
    rng = np.random.default_rng(6)
    weak = rng.random(ROWS) < np.where(frame["y"].isna(), 0.55, 0.45)
    frame["area"] = np.where(weak, "north", "south").astype(object)
    columns = [h["columns"][1] for h in _hits(frame, _args())]
    assert columns[0] == "age"


def test_a_column_of_more_levels_than_a_category_is_not_compared():
    # free text and identifiers have a level per few rows: a chi-squared over them says nothing
    frame = _survey()
    # tied to the mask but not a gate: a sixth of the rows break the tie
    noted = frame["y"].isna().to_numpy() ^ (np.random.default_rng(9).random(ROWS) < 0.15)
    frame["note"] = [f"n{i % 40}{'a' if gone else 'b'}" for i, gone in enumerate(noted)]
    assert "note" not in [h["columns"][1] for h in _hits(frame, _args(max_levels=30))]
    # positive control: with room for its levels the same column is compared
    assert "note" in [h["columns"][1] for h in _hits(frame, _args(max_levels=100))]


def test_only_the_strongest_columns_of_an_outcome_are_kept():
    frame = _survey()
    rng = np.random.default_rng(2)
    for i, weight in enumerate((0.9, 0.7, 0.5)):
        copy = frame["y"].isna().to_numpy() ^ (rng.random(ROWS) > weight)
        frame[f"w{i}"] = np.where(copy, "x", "z").astype(object)
    named = [h["columns"][1] for h in _hits(frame, _args(completers_max_columns=2))]
    assert len(named) == 2 and named[0] != "area"
    assert len(_hits(frame, _args(completers_max_columns=10))) > 2  # positive control


def test_an_outcome_with_too_few_empty_cells_is_not_compared():
    frame = _survey()
    frame["y"] = pd.Series(np.random.default_rng(1).normal(size=ROWS))
    frame.loc[:2, "y"] = np.nan
    assert _hits(frame, _args()) == []
