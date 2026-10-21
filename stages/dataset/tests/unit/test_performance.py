import time

import numpy as np
import pandas as pd
import pytest

from logos_dataset.profiling import profile
from logos_dataset.reading import Loaded
from tests.unit.test_profiling import _source


def wide_frame(rows: int = 50_000, columns: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    data: dict[str, pd.Series] = {}
    levels = np.array(["red", "green", "blue", "grey", "pink"])
    for i in range(columns):
        kind = i % 5
        if kind == 0:  # continuous, as text
            column = rng.normal(50, 10, rows).round(3).astype(str)
        elif kind == 1:  # ordinal 1..7 with some NA
            column = rng.integers(1, 8, rows).astype(str)
            column[rng.random(rows) < 0.05] = "NA"
        elif kind == 2:  # categorical
            column = levels[rng.integers(0, 5, rows)]
        elif kind == 3:  # free text
            column = np.array([f"row {j} text {i}" for j in range(rows)])
        else:  # multi response
            column = np.array(["a;b", "b;c", "a", "c;d;e"])[rng.integers(0, 4, rows)]
        data[f"col_{i}"] = pd.Series(column)
    return pd.DataFrame(data)


@pytest.mark.slow
def test_profile_of_50000_rows_by_200_columns_takes_under_60_seconds(settings):
    frame = wide_frame()
    loaded = Loaded(frame=frame, source=_source())
    started = time.monotonic()
    variables = profile(frame, loaded, settings)
    seconds = time.monotonic() - started
    print(f"profile of 50000 x 200: {seconds:.1f} s")
    assert len(variables) == 200 and seconds < 60
