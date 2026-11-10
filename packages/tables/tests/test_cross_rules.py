"""The rules between columns that code proposes from a table: found when planted, silent on a clean
table, and blind to the values of an outcome."""

import numpy as np
import pandas as pd

from logos_tables.cross_rules import cross_rule_candidates


def _ask(frame: pd.DataFrame, **overrides):
    base = {
        "anchors": list(frame.columns),
        "mask_only": [],
        "dates": [],
        "numeric": [],
        "categorical": [],
        "years": [],
        "unit_groups": {},
        "min_cell": 5,
        "min_rows": 30,
        "violation_max": 0.15,
        "gate_violation_max": 0.02,
        "conditional_violation_max": 0.02,
        "conditional_outside_max": 0.5,
        "sum_tolerance": 0.01,
        "start_age": 14,
        "max_per_family": 10,
    }
    return cross_rule_candidates(frame, **{**base, **overrides})


def _family(found, name):
    return [c for c in found if c["family"] == name]


def _clean(seed: int = 1, n: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "g": rng.choice(["a", "b", "c"], n),
            "h": rng.choice(["x", "y", "z", "w"], n),
            "age": rng.choice(["18-24 years old", "25-34 years old", "35-44 years old"], n),
            "num1": rng.normal(50, 10, n),
            "num2": rng.normal(20, 5, n),
            "num3": rng.normal(30, 5, n),
            "day1": pd.Timestamp("2020-01-01") + pd.to_timedelta(rng.integers(0, 300, n), unit="D"),
            "day2": pd.Timestamp("2020-01-01") + pd.to_timedelta(rng.integers(0, 300, n), unit="D"),
            "years": rng.integers(0, 4, n),
        }
    )


def test_a_clean_table_of_independent_columns_gets_no_rule():
    for seed in range(3):
        frame = _clean(seed)
        found = _ask(
            frame,
            dates=["day1", "day2"],
            numeric=["num1", "num2", "num3"],
            categorical=["g", "h", "age"],
            years=["years"],
            unit_groups={"u": ["num1", "num2", "num3"]},
        )
        assert found == [], found


def test_dates_almost_always_in_one_order_are_a_candidate():
    n = 400
    start = pd.Timestamp("2021-01-01") + pd.to_timedelta(np.arange(n), unit="D")
    end = start + pd.to_timedelta(5, unit="D")
    end = end.where(np.arange(n) >= 20, start - pd.to_timedelta(1, unit="D"))
    frame = pd.DataFrame({"opened": start.astype(str), "closed": pd.Series(end).astype(str)})
    (found,) = _family(_ask(frame, dates=["opened", "closed"]), "date_order")
    assert found["columns"] == ["opened", "closed"]
    assert (found["rows"], found["violations"]) == (400, 20)


def test_a_total_column_that_the_parts_almost_always_make_is_a_candidate():
    rng = np.random.default_rng(3)
    a, b = rng.integers(1, 50, 300).astype(float), rng.integers(1, 50, 300).astype(float)
    total = a + b
    total[:12] += 7
    frame = pd.DataFrame({"hours_total": total, "hours_paid": a, "hours_unpaid": b})
    (found,) = _family(_ask(frame, numeric=list(frame.columns)), "sum_equals")
    assert found["columns"][0] == "hours_total"
    assert sorted(found["columns"][1:]) == ["hours_paid", "hours_unpaid"]
    assert (found["rows"], found["violations"]) == (300, 12)


def test_an_untouched_total_is_no_contradiction():
    a = np.arange(1.0, 301.0)
    frame = pd.DataFrame({"total": a + a, "p": a, "q": a})
    assert _family(_ask(frame, numeric=list(frame.columns)), "sum_equals") == []


def test_years_above_what_the_age_band_allows_are_a_candidate():
    rng = np.random.default_rng(4)
    n = 600
    age = rng.choice(["18-24 years old", "25-34 years old", "65 years or older"], n)
    years = rng.integers(0, 4, n).astype(float)
    years[:9] = 40  # impossible in the two bands with an upper end
    age[:9] = "18-24 years old"
    frame = pd.DataFrame({"Age": age, "WorkExp": years})
    (found,) = _family(_ask(frame, categorical=["Age"], years=["WorkExp"]), "conditional_max")
    assert found["columns"] == ["WorkExp", "Age"]
    assert found["params"]["limits"] == [["18-24 years old", 10.0], ["25-34 years old", 20.0]]
    assert found["violations"] == 9


def test_a_filled_answer_at_a_level_that_is_almost_never_asked_is_a_candidate():
    n = 1000
    job = np.array(["Student"] * 200 + ["Employed"] * 800)
    pay = np.full(n, np.nan)
    pay[200:] = 5.0
    pay[:3] = 9.0  # three students answered
    frame = pd.DataFrame({"job": job, "pay": pay})
    (found,) = _family(_ask(frame, categorical=["job"], anchors=["pay"]), "not_asked")
    assert found["columns"] == ["job", "pay"]
    assert found["params"]["levels"] == ["Student"]
    assert (found["rows"], found["violations"]) == (200, 3)


def test_a_level_nobody_answered_is_a_skip_and_breaks_no_rule():
    job = np.array(["Student"] * 200 + ["Employed"] * 800)
    pay = np.where(job == "Student", np.nan, 5.0)
    frame = pd.DataFrame({"job": job, "pay": pay})
    assert _family(_ask(frame, categorical=["job"], anchors=["pay"]), "not_asked") == []


def test_a_value_that_a_level_almost_always_implies_is_a_candidate():
    n = 2000
    rng = np.random.default_rng(6)
    job = rng.choice(["Student", "Employed", "Retired"], n)
    degree = rng.choice(["BSc", "MSc"], n).astype(object)
    student = np.flatnonzero(job == "Student")
    degree[student] = "None"
    degree[student[:4]] = "MSc"
    frame = pd.DataFrame({"job": job, "degree": degree})
    found = _family(
        _ask(frame, categorical=["job", "degree"], anchors=["degree"]), "conditional_levels"
    )
    (rule,) = [c for c in found if c["columns"] == ["job", "degree"]]
    assert rule["params"] == {"when": ["Student"], "allowed": ["None"]}
    assert rule["violations"] == 4


def test_an_outcome_is_read_only_through_its_empty_cells():
    n = 1000
    job = np.array(["Student"] * 200 + ["Employed"] * 800)
    pay = np.full(n, np.nan)
    pay[200:] = 5.0
    pay[:3] = 9.0
    frame = pd.DataFrame(
        {"job": job, "pay": pay, "paid_total": pay, "part": pay / 2, "rest": pay / 2}
    )
    found = _ask(
        frame,
        anchors=["pay"],
        mask_only=["pay"],
        categorical=["job", "pay"],
        numeric=["pay", "paid_total", "part", "rest"],
    )
    assert _family(found, "not_asked")  # the mask of the outcome may be read
    assert not _family(found, "conditional_levels")
    assert not [c for c in _family(found, "sum_equals") if "pay" in c["columns"]]
    # the same table with the outcome's values changed gives the same answer
    other = frame.assign(pay=frame["pay"].where(frame["pay"].isna(), 1.0))
    again = _ask(
        other,
        anchors=["pay"],
        mask_only=["pay"],
        categorical=["job", "pay"],
        numeric=["pay", "paid_total", "part", "rest"],
    )
    assert found == again


def test_only_the_columns_of_the_question_are_tied_to_a_rule():
    n = 1000
    job = np.array(["Student"] * 200 + ["Employed"] * 800)
    pay = np.full(n, np.nan)
    pay[200:] = 5.0
    pay[:3] = 9.0
    frame = pd.DataFrame({"job": job, "pay": pay})
    assert _ask(frame, categorical=["job"], anchors=["job"]) == []


def test_two_columns_that_rise_together_and_swap_order_in_a_few_rows_are_a_candidate():
    rng = np.random.default_rng(8)
    coding = rng.integers(2, 30, 400).astype(float)
    working = np.minimum(coding - 1, rng.integers(0, 28, 400)).astype(float)
    working[:12] = coding[:12] + 3  # more years at work than years of coding
    frame = pd.DataFrame({"WorkExp": working, "YearsCode": coding})
    (found,) = _family(
        _ask(frame, anchors=["WorkExp"], unit_groups={"years": ["WorkExp", "YearsCode"]}),
        "not_greater",
    )
    assert found["columns"] == ["WorkExp", "YearsCode"]
    assert found["violations"] >= 12


def test_columns_that_only_differ_in_size_are_no_order_candidate():
    rng = np.random.default_rng(9)
    frame = pd.DataFrame({"small": rng.normal(5, 1, 400), "large": rng.normal(500, 50, 400)})
    assert _family(_ask(frame, unit_groups={"u": ["small", "large"]}), "not_greater") == []


def test_the_answer_does_not_depend_on_the_order_of_rows_or_columns():
    rng = np.random.default_rng(10)
    n = 600
    a, b = rng.integers(1, 50, n).astype(float), rng.integers(1, 50, n).astype(float)
    total = a + b
    total[:9] += 5
    job = np.array(["Student"] * 150 + ["Employed"] * 450, dtype=object)
    pay = np.where(job == "Student", np.nan, 5.0)
    pay[:2] = 9.0
    frame = pd.DataFrame({"t": total, "a": a, "b": b, "job": job, "pay": pay})
    kwargs = {"numeric": ["t", "a", "b"], "categorical": ["job"], "anchors": ["pay", "t"]}
    want = _ask(frame, **kwargs)
    assert {r["family"] for r in want} == {"sum_equals", "not_asked"}
    assert want == _ask(frame, **kwargs)
    shuffled = frame.sample(frac=1, random_state=1).reset_index(drop=True)
    assert _ask(shuffled, **kwargs) == want
    flipped = frame[list(frame.columns[::-1])]
    assert _ask(flipped, **{**kwargs, "numeric": ["b", "a", "t"]}) == want
