import pandas as pd
import pyreadstat
import pytest


@pytest.fixture
def sav_file(tmp_path):
    n = 60
    frame = pd.DataFrame(
        {
            "age": [20.0 + i % 40 for i in range(n)],
            "sat": [float(i % 5 + 1) if i % 12 else -99.0 for i in range(n)],
            "group": [float(i % 2 + 1) for i in range(n)],
        }
    )
    path = tmp_path / "survey.sav"
    pyreadstat.write_sav(
        frame,
        str(path),
        column_labels=["Age in years", "Satisfaction", "Group"],
        variable_value_labels={
            "sat": {1: "very low", 2: "low", 3: "mid", 4: "high", 5: "very high", -99: "no answer"},
            "group": {1: "control", 2: "treated"},
        },
        missing_ranges={"sat": [-99]},
        variable_measure={"age": "scale", "sat": "ordinal", "group": "nominal"},
    )
    return path


@pytest.fixture
def xlsx_file(tmp_path):
    path = tmp_path / "book.xlsx"
    with pd.ExcelWriter(path) as writer:
        pd.DataFrame({"note": ["a", "b"]}).to_excel(writer, sheet_name="Notes", index=False)
        pd.DataFrame({"x": range(1, 31), "y": ["u", "v"] * 15}).to_excel(
            writer, sheet_name="Data", index=False
        )
    return path


@pytest.fixture
def tagged_dta(tmp_path):
    path = tmp_path / "tagged.dta"
    frame = pd.DataFrame({"x": [1.0, 2.0, "a", "b", 5.0], "y": [1, 2, 3, 4, 5]})
    pyreadstat.write_dta(frame, str(path), missing_user_values={"x": ["a", "b"]})
    return path
