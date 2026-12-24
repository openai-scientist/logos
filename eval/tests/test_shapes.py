"""A case sent in another shape holds the same cells, and the scorer reads them back."""

from __future__ import annotations

import pandas as pd
import pytest

from logos_eval import plant


@pytest.mark.parametrize("shape", plant.SHAPES)
def test_every_shape_holds_the_same_cells(invented, shape):
    made = plant.make("concrete_signal", 1)
    code = plant.write(made, shape=shape)
    key = plant.read_key(code)
    assert key.body["shape"] == shape and key.table.equals(made.table)
    path = plant.DESK / code / key.body["file"]
    if shape == "xlsx":
        back = pd.read_excel(path, dtype=str)
        assert list(back.columns) == list(made.table.columns) and len(back) == len(made.table)
    else:
        sep = ";" if shape == "semicolon_decimal_comma" else ","
        back = pd.read_csv(path, dtype=str, keep_default_na=False, sep=sep, encoding="utf-8-sig")
        if shape == "semicolon_decimal_comma":
            back = back.replace(r"^(-?\d+),(\d+)$", r"\1.\2", regex=True)
        assert back.equals(made.table)


def test_a_spreadsheet_keeps_a_text_that_excel_would_show_otherwise(invented):
    made = plant.make("concrete_signal", 1)
    made.table.iloc[:, 0] = ["007"] + ["1.10"] * (len(made.table) - 1)
    code = plant.write(made, shape="xlsx")
    back = pd.read_excel(plant.DESK / code / plant.read_key(code).body["file"], dtype=str)
    assert back.iloc[0, 0] == "007" and back.iloc[1, 0] == "1.10"
