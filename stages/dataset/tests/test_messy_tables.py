"""Tables as people hand them over: missing words among amounts, padded codes, day-first dates,
thousands with a mark. Each once lost or misread cells without a word."""

import numpy as np
import pandas as pd
import pytest

from logos_data.objects import ColumnMeaning, DatasetVersion, Seal
from logos_data.record import MemoryRecord
from logos_dataset.cleaning import Cleaning
from logos_dataset.intake import build_intake, reconstructs
from logos_dataset.layers import ingest
from logos_dataset.seal import ORDER_UNSURE, seal_mask
from logos_dataset.steps import StepRefused, apply_step
from logos_dataset.study import check

ROWS = 300


def _raw(**columns) -> bytes:
    return pd.DataFrame(columns).to_csv(index=False).encode()


def test_amounts_among_missing_words_are_numbers_and_codes_stay_codes():
    missing = ["NaN"] * 6
    raw = _raw(
        lab=["1.5", "20", "3.25", "4", *missing],
        share=["5.00E-01", "1.00E-03", "2.50E-01", "7.00E-01", *missing],
        score=["0", "3", "7", "2", *missing],
        zip=["00779", "20500", "10001", "94110", "60601", "73301", "77002", *["02139"] * 3],
        icd=["1E10", "2E5", "3E2", "4E1", "1E3", "2E2", "5E1", "6E1", "7E0", "8E9"],
        grade=["1.", "2.", "3.", "7.", "1.", "2.", "3.", "7.", "1.", "2."],
    )
    now = build_intake(raw, "t.csv")
    assert {c for c, form in now.forms.items() if form != "text"} == {"lab", "share", "score"}
    assert now.frame["lab"].tolist()[:4] == [1.5, 20.0, 3.25, 4.0]
    assert now.frame["zip"].tolist()[0] == "00779"
    assert reconstructs(now, raw, "t.csv")
    # an Intake recorded before is built again as it was
    before = build_intake(raw, "t.csv", by_writing=False)
    assert (before.forms["lab"], before.forms["zip"]) == ("text", "int")


def _checked(tmp_path, dates, meaning=None, seal=None, day_first=None):
    rng = np.random.default_rng(0)
    path = tmp_path / "t.csv"
    path.write_bytes(_raw(day=dates, x=rng.normal(size=len(dates)), y=rng.choice([0, 1], ROWS)))
    record = MemoryRecord()
    version = ingest(path, record).version
    if meaning:
        record.append(ColumnMeaning(column="day", meaning=meaning, role="other", proposed_by="a",
                                    day_first=day_first, based_on=[version.id]))  # fmt: skip
    return check(path, record, outcome="y", seal_text=seal), record


def test_a_seal_by_time_keeps_the_latest_days_aside_when_the_day_comes_first(tmp_path):
    true = pd.Series(pd.date_range("2023-01-01", periods=ROWS, freq="2D"))
    dates = true.dt.strftime("%d/%m/%Y")
    checked, record = _checked(tmp_path, dates, seal="by_time:0.2:day")
    rec = checked.profile.recommendation  # a column of dates is told, only a declared time is taken
    assert rec.method == "random" and "day hold dates" in rec.reason
    seal = checked.seal
    assert seal.date_format == "%d/%m/%Y"
    frame = pd.DataFrame({"day": dates.astype("string")})
    aside = seal_mask(frame, seal)
    assert true[aside].min() > true[~aside].max()
    # a seal made before the format was kept gives the rows it gave
    old = Seal(**{**seal.model_dump(exclude={"id"}), "date_format": None})
    cells = pd.to_datetime(dates, format="mixed")
    k = round(ROWS * 0.2)
    assert np.array_equal(seal_mask(frame, old), cells >= cells.sort_values().iloc[ROWS - k])


def test_dates_that_read_both_ways_are_a_question_until_their_meaning_says(tmp_path):
    rng = np.random.default_rng(1)
    dates = [f"{d:02d}/{m:02d}/2024" for d, m in rng.integers(1, 13, (ROWS, 2))]
    checked, record = _checked(tmp_path, dates, seal="by_time:0.2:day")
    assert checked.profile.recommendation.method != "by_time"
    assert "day or the month comes first" in checked.profile.recommendation.reason
    assert [f.columns for f in checked.findings if f.kind == "ambiguous_dates"] == [["day"]]
    version = next(iter(record.items(DatasetVersion)))
    assert [x.columns for x in Cleaning(record, version).limitations()
            if x.kind == ORDER_UNSURE] == [["day"]]  # fmt: skip

    checked, record = _checked(tmp_path, dates, "ngày khám", "by_time:0.2:day", day_first=True)
    assert checked.seal.date_format == "%d/%m/%Y"
    assert not [f for f in checked.findings if f.kind == "ambiguous_dates"]
    assert not [x for x in Cleaning(record, version).limitations() if x.kind == ORDER_UNSURE]


def test_dates_whose_meaning_says_day_first_are_read_so_by_every_check(tmp_path):
    """Days up to 12 alone: the drift along the date and the rule between two dates were lost."""
    rng, n = np.random.default_rng(0), 400
    month = rng.integers(1, 12, n)
    seen, again = (pd.to_datetime({"year": 2024, "month": m, "day": rng.integers(1, 13, n)})
                   for m in (month, month + 1))  # fmt: skip
    late = np.arange(n) % 80 == 0  # five visits are written in the wrong order
    told = {}
    for form, day_first in (("%Y-%m-%d", None), ("%d/%m/%Y", True)):
        path, record = tmp_path / "t.csv", MemoryRecord()
        path.write_bytes(_raw(
            seen=seen.where(~late, again).dt.strftime(form),
            again=again.where(~late, seen).dt.strftime(form), load=month + rng.random(n),
        ))  # fmt: skip
        version = ingest(path, record).version
        for column in ("seen", "again"):
            record.append(ColumnMeaning(column=column, meaning="the visit", role="other",
                                        day_first=day_first,
                                        proposed_by="a", based_on=[version.id]))  # fmt: skip
        found = check(path, record).findings
        told[form] = sorted((f.kind, f.columns, f.counts.get("n_violations"))
                            for f in found if f.kind in ("drift", "cross_rule"))  # fmt: skip
    assert told["%Y-%m-%d"] == [
        ("cross_rule", ["seen", "again"], 5), ("drift", ["load", "again"], None),
        ("drift", ["load", "seen"], None),
    ]  # fmt: skip
    assert told["%d/%m/%Y"] == told["%Y-%m-%d"]


@pytest.mark.parametrize(
    ("cells", "marks", "decimal", "first"),
    [
        (["1,879", "12,000", "950"], [".", ","], ".", 1879.0),
        (["3.662,94", "2.797,23", "950,10"], [","], ",", 3662.94),
    ],
)
def test_grouped_thousands_are_named_and_cast_and_never_emptied(
    tmp_path, cells, marks, decimal, first
):
    path = tmp_path / "t.csv"
    path.write_bytes(_raw(cost=cells * 20, y=[0, 1] * 30))
    record = MemoryRecord()
    checked = check(path, record, outcome="y")
    (found,) = [f for f in checked.findings if f.kind == "grouped_numbers"]
    assert found.columns == ["cost"] and found.statistics["decimal_marks"] == marks
    cleaning = Cleaning(record, next(iter(record.items(DatasetVersion))))
    with pytest.raises(StepRefused):  # it once emptied them
        cleaning.propose("convert_units", ["cost"], {"factor": 0.001}, reason="r", by="a")
    step = {"kind": "cast", "columns": ["cost"], "params": {"to": "float", "decimal": decimal}}
    out = apply_step(cleaning.frame, step, "y")["cost"]
    assert out.iloc[0] == first and out.notna().all()
