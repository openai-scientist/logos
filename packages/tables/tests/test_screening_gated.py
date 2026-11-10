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


def test_cells_missing_at_random_are_no_gate():
    frame = _survey()
    rng = np.random.default_rng(5)
    frame["sat"] = pd.Series(rng.normal(size=ROWS)).where(rng.random(ROWS) < 0.5)
    assert hits(frame, _args()) == []


def test_one_filled_cell_at_a_level_opens_it():
    frame = _survey()
    student = frame.index[frame["role"] == "student"][0]
    frame.loc[student, "sat"] = 1.0
    [hit] = hits(frame, _args())
    assert hit["levels"] == ["hobby"]  # the sentence "no row at these levels" stays true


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


def test_an_outcome_never_gates_another_column():
    frame = _survey().assign(sat=lambda f: f["role"], area=lambda f: f["area"])
    frame["other"] = pd.Series(np.arange(ROWS), dtype=float).where(frame["role"] == "dev")
    args = build(numeric=["age", "other"], outcomes=["role"])
    assert [h["columns"][1] for h in hits(frame, args)] in ([], ["sat"])
    assert not any(h["columns"][1] == "role" for h in hits(frame, args))
    # positive control: the same column gates when it is no outcome
    plain = build(numeric=["age", "other"])
    assert any(h["columns"][1] == "role" for h in hits(frame, plain))


def test_a_small_group_is_no_gate():
    frame = _survey()
    small = frame.index[frame["role"] == "student"][:150]
    frame.loc[frame["role"] == "student", "sat"] = 1.0
    frame.loc[frame["role"] == "hobby", "sat"] = 1.0
    frame.loc[small, "sat"] = np.nan
    frame.loc[small, "role"] = "rare"
    assert hits(frame, _args()) == []  # 150 of 4000 rows is under the share of the rows
    assert hits(frame, _args(gated_share_min=0.03))[0]["levels"] == ["rare"]  # positive control


def test_a_rarely_filled_column_is_no_gate():
    frame = _survey()
    frame["sat"] = frame["sat"].where(np.random.default_rng(1).random(ROWS) < 0.4)
    assert hits(frame, _args(gated_open_min=0.5)) == []  # its open levels are 30% filled
    assert hits(frame, _args(gated_open_min=0.2))[0]["columns"] == ["sat", "role"]


def test_a_few_rows_empty_by_chance_do_not_join_the_gate():
    frame = _survey()
    few = frame.index[frame["role"] == "dev"][:8]
    frame.loc[few, "role"] = "tiny"
    frame.loc[few, "sat"] = np.nan
    [hit] = hits(frame, _args())
    assert "tiny" not in hit["levels"]


def test_a_column_of_the_private_list_never_gates():
    frame = _survey()
    assert hits(frame, _args(no_value_names=["role"])) == []
    assert hits(frame, _args()) != []  # positive control


def test_the_levels_pass_the_output_firewall():
    frame = _survey()
    answer = screened_call(frame, "screening", _args())
    [hit] = [f for f in answer["screening"]["findings"] if f["check_id"] == "gated_missing"]
    assert hit["levels"] == ["hobby", "student"]
