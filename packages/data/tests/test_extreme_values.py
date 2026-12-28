import numpy as np
import pandas as pd

from logos_data.numeric_anomalies import scaled_rows
from logos_data.params import Params


def test_a_tail_of_real_values_that_goes_on_to_the_rest_is_no_other_unit():
    p = Params()
    rng = np.random.default_rng(8)
    values = pd.Series(rng.normal(10_000, 900, 600).round(2))
    # a low tail a tenth of the rest, its median brought back among the rest, but it goes on to
    # the rest with no gap: the widest step of the column lies inside the tail, not before it
    tail = [300, 680, 740, 800, 850, 900, 950, 1000, 1050, 1100, 1150, 1200, 1500, 2200, 3300]
    values.iloc[: len(tail) + 2] = [*tail, 5000, 7000]
    frame = pd.DataFrame({"x": values})
    assert scaled_rows(frame, ["x"], {}, p.outlier_distance, p.min_cell, 10, p=p) == []
    # the same rows ten times apart from a rest with no tail: another unit
    moved = pd.Series(rng.normal(10_000, 900, 600).round(2))
    moved.iloc[:15] = moved.iloc[:15] / 10
    (found,) = scaled_rows(pd.DataFrame({"x": moved}), ["x"], {}, p.outlier_distance, 5, 10, p=p)
    assert (found["n_rows"], found["power"], found["side"]) == (15, 10, "below")
