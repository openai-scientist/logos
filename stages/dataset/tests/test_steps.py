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


def test_a_bounded_conversion_after_a_code_was_emptied_keeps_numbers_and_empty_cells():
    # whole numbers with a missing cell: the column once became text, its empty cells "<NA>"
    frame = pd.DataFrame({"price": pd.array([100, None, 900_000], dtype="Int64")})
    step = {"kind": "convert_units", "step_class": "outcome", "columns": ["price"],
            "params": {"factor": 0.01, "above": 30_000}}  # fmt: skip
    out = apply_step(frame, step, "price")["price"]
    assert pd.api.types.is_numeric_dtype(out)
    assert out.isna().tolist() == [False, True, False] and out.dropna().tolist() == [100, 9000]


def test_a_step_never_sees_the_outcome_and_the_outcome_follows_its_rows():
    frame = pd.DataFrame({"a": [1, 1, 2], "y": ["no", "yes", "no"]})
    step = {"kind": "drop_duplicates", "step_class": "rows", "columns": ["a"], "params": {}}
    out = apply_step(frame, step, "y")
    assert out["y"].tolist() == ["no", "no"] and out.index.tolist() == [0, 2]


def test_a_step_chosen_by_the_outcome_is_refused_with_its_reason(tmp_path):
    from logos_dataset.steps import spec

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
        cleaning.propose("clip", ["y"], {"upper": 1}, reason="r", by="a")
    assert raised.value.reason == "changes_outcome"
    with pytest.raises(OutcomeUsed) as raised:  # a parameter the step's schema does not have
        spec("map_values", ["job"], {"mapping": {}, "against": "y"}, ["job", "y"], "y")
    assert raised.value.reason == "reads_outcome"
    # a parameter of the step's own schema holds a value: "y" there is no column
    flag = {"value": "y", "flag": "job_is_y"}
    assert spec("flag_value", ["job"], flag, ["job", "y"], "y")[0] == "value"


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


def test_units_converted_only_below_a_fixed_bound_leave_the_other_rows_as_they_were():
    frame = pd.DataFrame({"height_cm": [170.0, 1.65, None, 182.5], "y": [1, 0, 1, 0]})
    step = {"kind": "convert_units", "columns": ["height_cm"],
            "params": {"factor": 100, "below": 3}}  # fmt: skip
    out = apply_step(frame, step, "y")["height_cm"]
    assert out.dropna().tolist() == [170.0, 165.0, 182.5] and out.isna().tolist()[2]


def test_a_bounded_conversion_keeps_every_other_cell_and_a_date_format_must_be_a_whole_day():
    from logos_dataset.steps import StepRefused, spec

    frame = pd.DataFrame({"w": ["60000", "unparsed", "55"], "y": [1, 0, 1]})
    step = {"kind": "convert_units", "columns": ["w"], "params": {"factor": 0.001, "above": 1000}}
    assert apply_step(frame, step, "y")["w"].tolist() == ["60.0", "unparsed", "55"]  # text stays
    for bad in (["%d/%m"], ["%d %b %Y"], ["%d/%d/%Y"]):
        with pytest.raises(StepRefused):
            spec("parse_date", ["j"], {"formats": bad}, ["j", "y"], "y")


def test_the_impossible_values_of_the_outcome_are_emptied_and_nothing_else(tmp_path):
    from logos_dataset.steps import StepRefused

    rng = np.random.default_rng(4)
    price = rng.uniform(300, 18000, 400).round(0)
    price[:12], price[12:16], price[16:20] = -999, -99900, 900_000
    path = tmp_path / "t.csv"
    pd.DataFrame({"x": rng.normal(size=400).round(3), "price": price}).to_csv(path, index=False)
    record = MemoryRecord()
    check(path, record, outcome="price")
    cleaning = Cleaning(record, next(iter(record.items(DatasetVersion))))
    step = cleaning.propose(
        "to_missing", ["price"], {"below": 0, "above": 20000, "reason": "invalid"},
        reason="a price is above zero; the document gives 18823 as the largest", by="agent",
    )  # fmt: skip
    assert step.step_class == "outcome"  # what the platform leaves to the researcher
    cleaning.approve(step.id, "binh")
    clean = cleaning.tier2(cleaning.head())
    assert list(clean.columns) == ["x", "price"]  # no column made from the outcome
    assert clean["price"].isna().sum() == 20 and clean["price"].dropna().between(300, 18000).all()
    with pytest.raises(StepRefused, match="another column takes values"):
        cleaning.propose("to_missing", ["x"], {"below": 0, "reason": "invalid"}, reason="r", by="a")


def test_values_of_the_outcome_wrong_by_another_column_are_emptied_there_alone(tmp_path):
    """As in the newcomer's trial of 2026-12-27: the owner names the wrong prices by the weight of
    the stone, and a large stone may cost as much."""
    from logos_dataset.cleaning import CleaningError
    from logos_dataset.handoff import recipe_limitations
    from logos_dataset.steps import StepRefused
    from logos_dataset.verify import verify

    rng = np.random.default_rng(5)
    carat = np.tile([0.3, 0.5, 2.0, 4.0], 100)
    size = [f"{c * 1000:,.0f}" if c > 1 else str(int(c * 1000)) for c in carat]  # "2,000"
    price = np.where(carat <= 0.5, 900.0, 25_000.0) + rng.integers(0, 50, 400)
    price[:40:4], price[1:41:4] = 40_000, 30_000  # ten of each small weight typed in cents
    path = tmp_path / "t.csv"
    pd.DataFrame({"carat": carat, "mg": size, "price": price}).to_csv(path, index=False)
    record = MemoryRecord()
    check(path, record, outcome="price")
    cleaning = Cleaning(record, next(iter(record.items(DatasetVersion))))

    def propose(column, most=0.5):
        rule = [{"column": column, "at_most": most}]
        return cleaning.propose(
            "to_missing", ["price"], {"above": 20000, "reason": "invalid", "where": rule},
            reason="the owner: no small stone costs that", by="agent",
        )  # fmt: skip

    with pytest.raises(StepRefused, match="picks rows by the outcome"):
        propose("price")
    # a condition that would reach only the cells written without a mark is refused, not half done
    assert cleaning.approve(propose("mg", 3000).id, "binh").step.state == "rejected"
    capped = cleaning.propose("clip", ["carat"], {"upper": 3}, reason="the scale's", by="a")
    cleaning.approve(capped.id, "binh")
    step = propose("carat")
    assert step.step_class == "outcome"  # what the platform leaves to the researcher
    cleaning.approve(step.id, "binh")
    clean = cleaning.tier2(cleaning.head())
    assert clean["price"].isna().sum() == 20 and clean["price"][clean["carat"] > 0.5].notna().all()
    assert list(clean.columns) == ["carat", "mg", "price"]
    assert (clean["carat"] == carat.clip(max=3)).all()
    with pytest.raises(CleaningError, match=step.id):  # it picks its rows by carat
        cleaning.reject(capped.id, "binh", "no longer")
    limit = recipe_limitations(cleaning, cleaning.head())[-1]  # after the assumption it rests on
    assert limit["columns"] == ["price", "carat"] and "carat is at most 0.5" in limit["text"]
    cleaning.declare_outcome("carat")  # an outcome after all: the step would choose rows by it
    assert step.id in cleaning.failing() and not verify(cleaning, cleaning.head()).clean
