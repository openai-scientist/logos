"""The check of the levels of a column at which another column never has a value."""

import numpy as np
import pandas as pd

from logos_tables.firewall import screened_call
from logos_tables.screening import screening
from tests.screening_args import build

ROWS = 4000


def _survey(seed: int = 3) -> pd.DataFrame:
    """A form that asks ``sat`` only of the developers, where 70% of them answer."""
    rng = np.random.default_rng(seed)
    role = rng.choice(["dev", "hobby", "student"], ROWS, p=[0.7, 0.2, 0.1]).astype(object)
    sat = pd.Series(rng.normal(size=ROWS)).where(rng.random(ROWS) < 0.7)
    sat = sat.where(role == "dev")
    area = pd.Series(rng.choice(["north", "south", "east"], ROWS), dtype=object)
    return pd.DataFrame({"role": role, "sat": sat, "area": area, "age": rng.normal(40, 9, ROWS)})


def _args(**more) -> dict:
    return build(numeric=["sat", "age"], **more)


def hits(frame, args, check_id="gated_missing"):
    answer = screening(frame, args)["screening"]
    return [f for f in answer["findings"] if f["check_id"] == check_id]


def test_levels_where_a_column_never_has_a_value_are_a_gate():
    frame = _survey()
    [hit] = hits(frame, _args())
    closed = int(frame["role"].isin(["hobby", "student"]).sum())
    assert hit["columns"] == ["sat", "role"]
    assert hit["levels"] == ["hobby", "student"]
    assert hit["counts"]["n_closed"] == closed
    assert hit["counts"]["n_missing"] == int(frame["sat"].isna().sum())
    assert hit["counts"]["n_rows"] == ROWS
    assert hit["statistic"]["value"] == round(closed / int(frame["sat"].isna().sum()), 6)


def test_an_outcome_is_read_by_its_mask_alone():
    frame = _survey()
    args = build(numeric=["age"], outcomes=["sat"])
    [hit] = hits(frame, args)
    assert hit["columns"] == ["sat", "role"]
    changed = frame.assign(sat=frame["sat"] * -3.5)
    assert hits(changed, args) == [hit]
    # positive control: a different mask changes the answer, so the mask is what is read
    other = frame.assign(sat=frame["sat"].where(frame["role"] != "dev", 1.0))
    assert hits(other, args) != [hit]


def test_the_levels_pass_the_output_firewall():
    frame = _survey()
    answer = screened_call(frame, "screening", _args())
    [hit] = [f for f in answer["screening"]["findings"] if f["check_id"] == "gated_missing"]
    assert hit["levels"] == ["hobby", "student"]
