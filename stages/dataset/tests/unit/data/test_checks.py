import pandas as pd

from logos_dataset.data.checks import DataCheck, compile_dictionary, run_check


def test_range_reports_below_and_above():
    frame = pd.DataFrame({"pay": [500, 1000, 5000, 2_000_000, None, "n/a"]})
    check = DataCheck(id="r", kind="range", columns=["pay"], params={"min": 1000, "max": 1_000_000})
    run = run_check(frame, check)
    assert (run.rows_checked, run.failing, run.below, run.above) == (4, 2, 1, 1)
    assert run.status == "fail"


def test_not_greater_coerces_text_codes():
    frame = pd.DataFrame({"a": [5, 2, "Less than 1 year", 9], "b": [3, 2, 4, None]})
    run = run_check(frame, DataCheck(id="g", kind="not_greater", columns=["a", "b"]))
    assert (run.rows_checked, run.failing) == (2, 1)


def test_levels_unique_not_missing():
    frame = pd.DataFrame({"s": ["a", "b", "z", None], "k": [1, 1, 2, None]})
    levels = DataCheck(id="l", kind="levels", columns=["s"], params={"allowed": ["a", "b"]})
    assert run_check(frame, levels).failing == 1
    assert run_check(frame, DataCheck(id="u", kind="unique", columns=["k"])).failing == 1
    missing = DataCheck(id="m", kind="not_missing", columns=["s"])
    run = run_check(frame, missing)
    assert (run.rows_checked, run.failing) == (4, 1)
    assert run_check(frame.dropna(), missing).status == "pass"


def test_compile_dictionary_one_check_per_rule():
    checks = compile_dictionary(
        [
            {"column": "age", "min": 0, "max": 120, "source_mark": "codebook p2"},
            {"column": "sex", "levels": ["f", "m"]},
            {"column": "id", "unique": True},
            {"column": "note"},
        ]
    )
    assert [(c.kind, c.columns) for c in checks] == [
        ("range", ["age"]),
        ("levels", ["sex"]),
        ("unique", ["id"]),
    ]
    assert checks[0].params == {"min": 0, "max": 120}
    assert checks[0].source_mark == "codebook p2"
