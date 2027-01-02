"""Steps of layer 2: the row-locality test tells a step that learns from other rows from one that
does not, without knowing its name, and no step may be chosen by the outcome."""

import numpy as np
import pandas as pd
import pytest

from logos_data.objects import Constraint, DatasetVersion
from logos_data.record import MemoryRecord
from logos_dataset import told
from logos_dataset.cleaning import Cleaning
from logos_dataset.steps import OutcomeUsed, apply_step, locality
from logos_dataset.study import check
from tests.bank_like import checked_bank


@pytest.mark.parametrize(
    ("kind", "params", "local"),
    [
        ("to_missing", {"values": [0], "reason": "not_applicable"}, True),
        ("normalize_text", {"case": "lower"}, True),
        ("fill_mean", {}, False),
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


def test_a_bounded_conversion_keeps_every_other_cell_and_a_date_format_must_be_a_whole_day():
    from logos_dataset.steps import StepRefused, spec

    frame = pd.DataFrame({"w": ["60000", "unparsed", "55"], "y": [1, 0, 1]})
    step = {"kind": "convert_units", "columns": ["w"], "params": {"factor": 0.001, "above": 1000}}
    assert apply_step(frame, step, "y")["w"].tolist() == ["60.0", "unparsed", "55"]  # text stays
    for bad in (["%d/%m"], ["%d %b %Y"], ["%d/%d/%Y"]):
        with pytest.raises(StepRefused):
            spec("parse_date", ["j"], {"formats": bad}, ["j", "y"], "y")


def test_the_values_as_recorded_are_the_table_without_that_one_conversion():
    """1227-202941-3645: the prices before the conversion were promised beside the answer, and
    nothing could give them back."""
    from logos_dataset.steps import apply_recipe, as_recorded

    frame = pd.DataFrame({"w": [60000.0, -1.0, 55.0], "h": [1.0, 2.0, 3000.0], "y": [1, 0, 1]})
    recipe = [
        {"kind": "to_missing", "step_class": "outcome", "columns": ["w"],
         "params": {"below": 0, "reason": "invalid"}},
        {"kind": "convert_units", "step_class": "outcome", "columns": ["w"],
         "params": {"factor": 0.001, "above": 1000}},
        {"kind": "convert_units", "step_class": "deterministic", "columns": ["h"],
         "params": {"factor": 0.001, "above": 1000}},
    ]  # fmt: skip
    raw = as_recorded(frame, recipe, ["w"], "w")
    assert raw["w"].tolist()[::2] == [60000.0, 55.0] and pd.isna(raw["w"][1])
    assert raw["h"].tolist() == apply_recipe(frame, recipe, ["w"])["h"].tolist() == [1, 2, 3]
    # emptied or cut by the converted value: neither as recorded nor converted
    late = {"step_class": "outcome", "columns": ["w"]}
    for rests in ({"kind": "to_missing", "params": {"above": 100, "reason": "invalid"}, **late},
                  {"kind": "clip", "params": {"upper": 100}, **late}):
        assert as_recorded(frame, [*recipe, rests], ["w"], "w") is None
    # rows kept by the converted value: the table as recorded is no longer the same rows
    dropped = {"kind": "drop_duplicates", "step_class": "deterministic", "columns": ["w"],
               "params": {}}  # fmt: skip
    twice = pd.DataFrame({"w": [60000.0, 60.0, 5.0], "y": [1, 1, 0]})
    assert as_recorded(twice, [{**recipe[1], "step_class": "deterministic"}, dropped], ["y"],
                       "w") is None  # fmt: skip


def test_a_code_emptied_does_not_come_back_through_a_conversion():
    """1228-091137-492a: 99 was approved as no result; a 990 among the rows kept aside became 99
    once divided by ten, and that one cell decided the confirmed range."""
    from logos_dataset.steps import apply_recipe, as_recorded

    frame = pd.DataFrame({"w": [99.0, 990.0, 35.0, 4.1, 999000.0], "y": [1, 0, 1, 0, 1]})
    own = {"step_class": "outcome", "columns": ["w"]}
    emptied = {"kind": "to_missing", "params": {"values": [99], "reason": "invalid"}, **own}
    tens = {"kind": "convert_units", "params": {"factor": 0.1, "above": 10}, **own}
    clean = apply_recipe(frame, [emptied, tens], ["w"])["w"]
    assert clean.isna().tolist() == [True, True, False, False, False]
    assert clean.tolist()[2:4] == [3.5, 4.1]
    assert as_recorded(frame, [emptied, tens], ["w"], "w")["w"].tolist()[1:4] == [990, 35, 4.1]
    # a whole column in another unit: its numbers are no longer those the code was said of
    whole = {**tens, "params": {"factor": 0.1}}
    assert apply_recipe(frame, [emptied, whole], ["w"])["w"][1] == 99
    # a value that is in its place once converted is a measurement, whatever code it looks like
    marks = pd.DataFrame({"w": [9.0, 90.0, 990.0, 7.0], "y": [1, 0, 1, 0]})
    nine = {**emptied, "params": {"values": [9, 99], "reason": "invalid"}}
    assert apply_recipe(marks, [nine, tens], ["w"])["w"].fillna(-1).tolist() == [-1, 9, -1, 7]
    assert as_recorded(marks, [nine, tens], ["w"], "w")["w"].tolist()[1:] == [90, 990, 7]
    # the product of a conversion is not always written like the code
    for code, factor in ((-999, 0.001), (99, 0.01), (-99, 0.0254), (999, 2.2)):
        many = pd.DataFrame({"w": [code / factor, 1.0], "y": [0, 1]})
        side = {"below": -20} if code < 0 else {"above": 20}
        steps = [{**emptied, "params": {"values": [code], "reason": "invalid"}},
                 {**tens, "params": {"factor": factor, **side}}]  # fmt: skip
        assert apply_recipe(many, steps, ["w"])["w"].isna().tolist() == [True, False], code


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


@pytest.mark.parametrize(
    ("cells", "decimal"),
    [(["1234567890123456789", "1234567890123456790"], None), (["1.234.567.890.123.456.789"], ","),
     (pd.Series([1234567890123456789], dtype="Int64"), None)],
)  # fmt: skip
def test_a_cast_to_whole_numbers_keeps_every_digit(cells, decimal):
    """Two long ids became one."""
    step = {"kind": "cast", "step_class": "format", "columns": ["id"],
            "params": {"to": "int", "decimal": decimal}}  # fmt: skip
    got = apply_step(pd.DataFrame({"id": cells, "y": 0}), step, "y")["id"].tolist()
    assert got == [1234567890123456789, 1234567890123456790][: len(cells)]


def test_the_years_and_the_times_lost_of_a_date_are_told_before_it_is_approved(tmp_path):
    """Births of 1945 were read as 2045, and visits lost their hour, with no word of either."""
    path, record = tmp_path / "t.csv", MemoryRecord()
    pd.DataFrame({
        "born": ["01/02/45", "03/04/71"] * 30,
        "seen": ["2024-05-01 14:30", "2024-05-02 00:00"] * 30,
        "y": [0, 1] * 30,
    }).to_csv(path, index=False)  # fmt: skip
    check(path, record, outcome="y")
    cleaning = Cleaning(record, next(iter(record.items(DatasetVersion))))
    said = {}
    for column, form in (("born", "%d/%m/%y"), ("seen", "%Y-%m-%d %H:%M")):
        step = cleaning.propose("parse_date", [column], {"formats": [form]}, reason="r", by="a")
        dates = cleaning.effect(step.id)["dates"]
        assert dates == cleaning.preview(step.id)["dates"]
        said[column] = told.step_question(step.model_dump(), 60, dates=dates)
    assert said["born"] == "The dates of born are read as from 1971 to 2045. Is that right?"
    assert "all in 2024, and 30 of them lose their time of day" in said["seen"]
