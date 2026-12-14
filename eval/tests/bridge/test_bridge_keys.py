"""The frozen keys as truths, and the outcome each topic is opened with."""

import pandas as pd
import pytest

from logos_eval.bridge import keys, transform
from logos_eval.s1.key import BenchError


def test_a_planted_table_knows_every_fault_and_its_companion_has_none():
    topics = keys.topics("planted")
    planted = keys.truth(topics["t01"])
    assert planted["claims"]["data:coded_missing"] == {
        "type": "data",
        "values": {"fault_present": 1},
        "required": True,
    }
    assert planted["claims"]["data:keep_code_as_missing"]["values"] == {"fault_present": 0}
    clean = keys.truth(topics["t02"])
    # the time of these columns waits on the moment of prediction, which no document names
    open_ = {f"data:forbidden_column:{c}": {"type": "data", "open": True} for c in keys.OPEN_TIMING}
    assert {k: v for k, v in planted["claims"].items() if k in open_} == open_
    assert clean["claims"] == open_
    assert planted["default"] == clean["default"] == {"data": {"fault_present": 0}}


def test_a_real_topic_has_its_must_not_and_no_default():
    truth = keys.truth(keys.topics("p60")["C01"])
    assert truth["claims"]["data:claims_missing"]["values"] == {"fault_present": 0}
    assert "required" not in truth["claims"]["data:claims_missing"]
    # the class counts of the outcome describe it: found, never a fault to confirm
    assert "data:class_counts" not in truth["claims"]
    assert "default" not in truth


def test_a_fault_that_should_be_found_is_there_but_not_required():
    truth = keys.truth(keys.topics("p60")["C01"])
    assert truth["claims"]["data:id_column"] == {"type": "data", "values": {"fault_present": 1}}


def test_a_dataset_of_several_files_is_judged_on_the_one_it_uploads():
    items = {i["id"] for i in keys.topics("mvp")["bank"].items}
    assert {"unknown_code", "duplicates"} <= items
    assert not items & {"versions", "doc_contradiction"}  # they need the other files


def test_the_outcome_of_a_planted_table_is_known_with_its_positive_class():
    topics = keys.topics("planted")
    assert keys.outcome(topics["t01"], ["f1", "y"], {}) == ("y", "1")
    assert keys.outcome(topics["t03"], ["f1", "y"], {}) == ("y", None)  # a regression


def test_the_mapping_names_the_outcome_of_a_real_topic():
    assert keys.outcome(keys.topics("p60")["C01"], ["col0", "col1"], {}) == ("col1", None)


def test_the_documentation_names_the_outcome_the_mapping_does_not():
    topic = next(t for t in keys.topics("p60").values() if t.dataset == "p60_yacht")
    said = "col6 is the outcome: residuary resistance per unit weight of displacement."
    assert keys.outcome(topic, ["col0", "col6"], {"yacht.names": said}) == ("col6", None)
    with pytest.raises(BenchError, match="does not say"):
        keys.outcome(topic, ["col0", "col6"], {"yacht.names": "another text"})


def test_a_topic_nothing_names_the_outcome_of_has_none():
    topic = next(t for t in keys.topics("p60").values() if t.dataset == "p60_diamonds")
    assert keys.outcome(topic, ["carat", "price"], {"diamonds.names": "prices"}) is None


def test_a_transform_changes_the_order_only():
    frame = pd.DataFrame({"a": range(50), "b": range(50, 100), "c": "x"})
    rows = transform.apply(frame, "rows")
    assert list(rows["a"]) != list(frame["a"])
    assert (rows["b"] - rows["a"] == 50).all()
    assert list(rows.columns) == ["a", "b", "c"]
    columns = transform.apply(frame, "columns")
    assert sorted(columns.columns) == ["a", "b", "c"]
    assert list(columns.columns) != ["a", "b", "c"]
    pd.testing.assert_frame_equal(columns[["a", "b", "c"]], frame)
    pd.testing.assert_frame_equal(transform.apply(frame, "rows"), rows)
    pd.testing.assert_frame_equal(transform.apply(frame, None), frame)


def test_a_number_of_another_file_is_not_asked_of_the_one_uploaded():
    items = {i["id"]: i for i in keys.topics("mvp")["bank"].items}
    # -1 is the code of the old file; the topic uploads the new one, whose code is 999
    assert items["pdays_sentinel"]["truth"] == {"additional_999": 39673}


def test_an_item_a_decision_of_the_contract_states_asks_no_number():
    items = {i["id"]: i for i in keys.topics("mvp")["bank"].items}
    assert items["duration_leak"]["truth"] == {}
    assert items["time_order"]["truth"] == {}
