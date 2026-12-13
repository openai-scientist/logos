"""Steps of layer 2: the row-locality test tells a step that learns from other rows from one that
does not, without knowing its name, and no step may be chosen by the outcome."""

import numpy as np
import pandas as pd
import pytest

from logos_data.objects import Constraint, DatasetVersion
from logos_data.record import MemoryRecord
from logos_dataset.cleaning import Cleaning
from logos_dataset.steps import OutcomeUsed, apply_step, locality
from logos_dataset.study import check
from tests.bank_like import checked_bank


def _finding(cleaning, kind, column):
    return next(f.id for f in cleaning.findings() if f.kind == kind and f.columns[0] == column)


def test_mean_fill_is_labelled_as_learning_and_missing_codes_pass_unlabelled(tmp_path):
    record, version = checked_bank(tmp_path)
    cleaning = Cleaning(record, version)
    unknown = cleaning.propose(
        "to_missing",
        ["job", "education"],
        {"values": ["unknown"], "reason": "not_applicable"},
        reason="unknown stands for a missing answer",
        by="ana",
        findings=[_finding(cleaning, "missing_word", "job")],
    )
    nines = cleaning.propose(
        "to_missing",
        ["pdays"],
        {"values": [999], "reason": "not_applicable"},
        reason="999 is no number of days",
        by="ana",
        findings=[_finding(cleaning, "end_code", "pdays")],
    )
    first = cleaning.approve(unknown.id, "binh")
    assert first.step.state == "approved" and "label" not in first.step.locality
    review = cleaning.approve(nines.id, "binh")
    assert review.step.state == "approved" and review.step.locality["local"] is True
    assert "label" not in review.step.locality and review.constraint is None

    fill = cleaning.propose("fill_mean", ["pdays"], reason="fill the gaps", by="ana")
    assert cleaning.preview(fill.id)["locality"]["local"] is False  # shown to the reviewer
    # layer 2 learns nothing: the step is handed on to be fitted in each fold, never approved
    assert fill.state == "in_fold"
    assert fill.locality["reason"] == "learns_from_other_rows"
    assert fill.locality["label"] == "learns from the data"
    (constraint,) = [c for c in record.items(Constraint) if c.kind == "learn_in_fold"]
    assert constraint.columns == ["pdays"] and constraint.value["binding"] is True
    assert fill.id in constraint.based_on
    assert [e["kind"] for e in cleaning.head().recipe] == ["to_missing", "to_missing"]
    assert cleaning.rejected() == []


@pytest.mark.parametrize(
    ("kind", "params", "local"),
    [
        ("to_missing", {"values": [0], "reason": "not_applicable"}, True),
        ("normalize_text", {"case": "lower"}, True),
        ("convert_units", {"factor": 25_000}, True),
        ("clip", {"upper": 500}, True),
        ("fill_mean", {}, False),
        ("standardize", {}, False),
        ("frequency_encode", {}, False),
    ],
)
def test_locality_follows_what_the_step_does_not_its_name(kind, params, local):
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(
        {
            "glucose": rng.choice([0.0, 90.0, 110.0, 150.0, np.nan], 300),
            "city": pd.array(rng.choice(["Ha Noi", "ha noi ", "HCM"], 300), dtype="string"),
            "income": rng.lognormal(3, 1, 300),
            "y": rng.integers(0, 2, 300),
        }
    )
    column = {"normalize_text": "city", "frequency_encode": "city", "to_missing": "glucose"}
    column = column.get(kind, "glucose" if kind == "fill_mean" else "income")
    step = {"kind": kind, "step_class": "value", "columns": [column], "params": params}
    assert locality(step, frame, "y", seed=1)["local"] is local


def test_a_step_never_sees_the_outcome_and_the_outcome_follows_its_rows():
    frame = pd.DataFrame({"a": [1, 1, 2], "y": ["no", "yes", "no"]})
    step = {"kind": "drop_duplicates", "step_class": "rows", "columns": ["a"], "params": {}}
    out = apply_step(frame, step, "y")
    assert out["y"].tolist() == ["no", "no"] and out.index.tolist() == [0, 2]


def test_a_step_chosen_by_the_outcome_is_refused_with_its_reason(tmp_path):
    record, version = checked_bank(tmp_path)
    cleaning = Cleaning(record, version)
    with pytest.raises(OutcomeUsed, match="computed from the outcome y") as raised:
        cleaning.propose(
            "clip",
            ["duration"],
            {"upper": 900},
            derived_from=["y"],
            reason="the cap that gives the best relation with y",
            by="agent",
        )
    assert raised.value.reason == "params_from_outcome"
    with pytest.raises(OutcomeUsed, match="reads the outcome y") as raised:
        cleaning.propose("map_values", ["job"], {"mapping": {}, "by": "y"}, reason="r", by="a")
    assert raised.value.reason == "reads_outcome"
    with pytest.raises(OutcomeUsed, match="may not change the outcome") as raised:
        cleaning.propose(
            "to_missing", ["y"], {"values": ["no"], "reason": "not_applicable"}, reason="r", by="a"
        )
    assert raised.value.reason == "changes_outcome"


def test_recoding_the_outcome_itself_is_allowed_but_merging_its_classes_is_not(tmp_path):
    record, version = checked_bank(tmp_path)
    cleaning = Cleaning(record, version)
    step = cleaning.propose(
        "map_values", ["y"], {"mapping": {"yes": 1, "no": 0}}, reason="codes", by="ana"
    )
    assert step.step_class == "outcome"
    review = cleaning.approve(step.id, "binh")
    assert review.step.state == "approved"
    assert cleaning.tier2(cleaning.head())["y"].dropna().isin([0, 1]).all()
    with pytest.raises(OutcomeUsed, match="merges classes"):
        cleaning.propose("map_values", ["y"], {"mapping": {"1": 1, "0": 1}}, reason="r", by="a")


def test_a_mean_fill_learns_from_the_data_even_when_the_test_sample_misses_its_gaps(tmp_path):
    n = 45_000
    rng = np.random.default_rng(2)  # the 4000 rows the test samples miss all five gaps
    x = rng.normal(50, 10, n).round(2)
    x[rng.choice(n, 5, replace=False)] = np.nan
    path = tmp_path / "t.csv"
    pd.DataFrame({"x": x, "y": rng.choice(["no", "yes"], n)}).to_csv(path, index=False)
    record = MemoryRecord()
    check(path, record, outcome="y")
    cleaning = Cleaning(record, next(iter(record.items(DatasetVersion))))
    fill = cleaning.propose("fill_mean", ["x"], reason="five gaps", by="ana")
    assert cleaning.preview(fill.id)["locality"]["local"] is False
    assert fill.state == "in_fold" and fill.locality["label"] == "learns from the data"
    (constraint,) = [c for c in record.items(Constraint) if c.kind == "learn_in_fold"]
    assert constraint.columns == ["x"] and fill.id in constraint.based_on


def test_dates_written_several_ways_become_one_day_and_an_ambiguous_cell_refuses_the_step():
    from logos_dataset.steps import StepRefused, spec

    frame = pd.DataFrame({"joined": ["2024-06-21", "21/06/2024", None], "y": [1, 0, 1]})
    step = {"kind": "parse_date", "columns": ["joined"],
            "params": {"formats": ["%Y-%m-%d", "%d/%m/%Y"]}}  # fmt: skip
    out = apply_step(frame, step, "y")
    assert out["joined"].tolist()[:2] == ["2024-06-21", "2024-06-21"]
    assert out["joined"].isna().tolist()[2] and out["y"].tolist() == [1, 0, 1]
    both = {**step, "params": {"formats": ["%d/%m/%Y", "%m/%d/%Y"]}}
    with pytest.raises(StepRefused, match="1 read as more than one day") as refused:
        apply_step(pd.DataFrame({"joined": ["03/04/2024"], "y": [1]}), both, "y")
    assert "03/04" not in str(refused.value)  # counts, never a cell
    with pytest.raises(StepRefused, match="directive"):
        spec("parse_date", ["joined"], {"formats": ["dd/mm/yyyy"]}, ["joined", "y"], "y")


def test_units_converted_only_beyond_a_fixed_bound_leave_the_other_rows_as_they_were():
    frame = pd.DataFrame({"weight_kg": [60.0, 72000.0, None, 55.5], "y": [1, 0, 1, 0]})
    step = {"kind": "convert_units", "columns": ["weight_kg"],
            "params": {"factor": 0.001, "above": 1000}}  # fmt: skip
    out = apply_step(frame, step, "y")
    assert out["weight_kg"].tolist()[:2] == [60.0, 72.0] and out["weight_kg"].tolist()[3] == 55.5
    assert out["weight_kg"].isna().tolist()[2]


def test_a_bounded_conversion_keeps_every_other_cell_and_a_date_format_must_be_a_whole_day():
    from logos_dataset.steps import StepRefused, spec

    frame = pd.DataFrame({"w": ["60000", "unparsed", "55"], "y": [1, 0, 1]})
    step = {"kind": "convert_units", "columns": ["w"], "params": {"factor": 0.001, "above": 1000}}
    assert apply_step(frame, step, "y")["w"].tolist() == ["60.0", "unparsed", "55"]  # text stays
    for bad in (["%d/%m"], ["%d %b %Y"], ["%d/%d/%Y"]):
        with pytest.raises(StepRefused):
            spec("parse_date", ["j"], {"formats": bad}, ["j", "y"], "y")
