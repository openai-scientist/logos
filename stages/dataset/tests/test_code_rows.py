"""A step that empties the cells of a code shows how the rows that held it fall across the column
most tied to which rows hold it: a code said not to apply shows the rows where it applies."""

import numpy as np
import pandas as pd

from logos_data.params import Params
from logos_dataset.impact import code_rows


def test_a_code_said_not_to_apply_shows_the_rows_where_the_other_column_says_it_does():
    rng = np.random.default_rng(5)
    n = 2000
    previous = rng.choice([0, 1, 2], n, p=[0.85, 0.1, 0.05])
    # 999 wherever there was no earlier contact, and also in a third of the rows with one
    pdays = np.where((previous == 0) | (rng.random(n) < 0.33), 999, rng.integers(0, 27, n))
    before = pd.DataFrame(
        {
            "pdays": pdays,
            "previous": previous,
            "city": rng.choice(["a", "b", "c"], n),
            "y": rng.choice(["yes", "no"], n),
        }
    )
    after = before.assign(pdays=before["pdays"].where(before["pdays"] != 999))
    shown = code_rows(before, after, ["y"], Params())["pdays"]
    assert shown["column"] == "previous"  # not city, never the outcome
    held = (before["pdays"] == 999) & (before["previous"] > 0)
    assert sum(v["code"] for k, v in shown["levels"].items() if k != "0") == held.sum() > 0
    assert shown["levels"]["0"] == {"code": int((before["previous"] == 0).sum()), "other": 0}
    assert "y" not in code_rows(before, after, ["y"], Params())
