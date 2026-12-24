"""Only a small group is held back: a group of fewer than the smallest cell shows its size, never
its value, under the one label "fewer than 5". Every other group shows in full, even when the
total less the shown groups gives a small one back: working a count out on purpose is accepted,
naming a small group is not (spec 4, small groups)."""

import numpy as np
import pandas as pd

from logos_dataset import analyses as A

LEAST = 5


def _table() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    n = 400
    kind = np.array(["a"] * 250 + ["b"] * 147 + ["c"] * 3)
    rng.shuffle(kind)
    size = np.r_[rng.normal(50, 5, n - 2), [500.0, 900.0]]
    return pd.DataFrame({"kind": kind, "size": size})


def test_a_level_of_few_rows_is_held_back_and_only_it():
    frame = _table()
    t = A.table_of(frame, frame, LEAST)
    levels = next(a for a in A.describe(t) if a["key"] == "levels")
    counts = {r["level"] if "level" in r else r.get("value"): r["count"]
              for r in levels["rows"] if r["column"] == "kind"}  # fmt: skip
    assert counts.get("a") == 250 and counts.get("b") == 147
    assert levels["hidden"]["by_column"]["kind"] == {"rows": 3, "groups": 1}


def test_the_outcome_of_a_group_of_few_cases_is_held_back_and_only_it():
    frame = _table()
    rng = np.random.default_rng(4)
    y = pd.Series(np.where(rng.random(len(frame)) < 0.3, "yes", "no"), name="y")
    frame["level"] = np.where(np.arange(len(frame)) < 60, "few",
                              np.where(np.arange(len(frame)) < 200, "some", "many"))  # fmt: skip
    y[(frame["level"] == "few").to_numpy()] = "no"
    y[np.flatnonzero(frame["level"] == "few")[:3]] = "yes"  # three cases: fewer than LEAST
    t = A.table_of(frame, frame, LEAST)
    made = A.beside(t, y, "yes", np.ones(len(frame), bool), "all", {}, False)
    groups = next(a for a in made if a["key"] == "outcome_by_group")
    rows = {r["group"]: r for r in groups["rows"] if r["column"] == "level"}
    assert rows["few"]["value"] is None and rows["few"]["few_cases"] == f"fewer than {LEAST}"
    assert rows["few"]["n"] == 60
    many = rows["many"]
    assert many["value"] is not None and many["rest"] is not None and many["n"] == 200
