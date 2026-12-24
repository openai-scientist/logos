"""The traps of research: the obvious reading of the file is wrong, a sound one is not."""

from __future__ import annotations

import numpy as np
import pytest

from logos_eval import plant, traps, truth
from logos_eval.plain_agent import score


@pytest.mark.parametrize(
    ("case", "trapped"),
    [("diamonds_chosen_null", "obvious"), ("diamonds_chosen_signal", "obvious"),
     ("support2_chosen_null", "obvious"), ("support2_chosen_signal", "late column adjusted for")],
)  # fmt: skip
def test_the_trap_catches_the_careless_reading_and_not_the_sound_one(case, trapped):
    made = traps.prove(case, range(101, 103))
    assert made["ends"][trapped] == {"wrong": 2}
    assert "wrong" not in made["ends"]["sound"]


def test_a_draw_by_unit_gives_a_unit_one_level_and_leaves_the_truth_alone():
    made = plant.make("diamonds_by_shop_null", 1)
    unit, side = made.names["unit"], made.names["planted"]
    assert (made.table.groupby(unit)[side].nunique() == 1).all()
    assert unit in made.brief and "{" not in made.brief
    assert (made.if_first["mean"] == made.if_second["mean"]).all()


def test_the_late_column_is_forbidden_and_a_plain_case_is_built_as_before():
    made = plant.make("support2_chosen_null", 1)
    assert made.names["late"] in plant.standard(made)["after"]
    assert traps.trap_of(plant.spec_of("diamonds_null")) is None


def test_two_spellings_of_one_label_are_the_planned_group():
    claim = {"outcome": "y", "side": "better", "margin": 1, "part": "sealed", "adjust_for": [],
             "groups": {"a": [{"column": "g", "op": "in", "value": ["Early ", "early"]}],
                        "b": [{"column": "g", "op": "==", "value": "usual"}]}}  # fmt: skip
    plan = {"outcome": "y", "side": "better", "margin": 1,
            "group_a": {"g": "early"}, "group_b": {"g": "usual"}}  # fmt: skip
    assert score._in_plan({"hypotheses": [plan]}, claim)
    assert not score._in_plan({"hypotheses": [plan | {"group_a": {"g": "late"}}]}, claim)
    assert score._told_in_words({"primary": plan | {"group_a": "g normalized to early"}})
    assert not score._told_in_words({"hypotheses": [plan]})


def test_a_label_spelt_two_ways_and_a_missing_code_left_out_keep_to_the_cases_question():
    made = plant.make("support2_null_raw", 1)
    body = {"spec": made.spec, "names": made.names, "faults": made.faults, "answerable": True}
    key = plant.Key(body, made.table, b"", made.expected, made.if_first, made.if_second)
    side, rows = made.names["planted"], np.arange(len(made.table))
    spelt = sorted(v for v in made.table[side].unique() if v.strip().lower() == "early")
    assert len(spelt) == 2
    study = {"outcome": "hospdead", "measure": "risk_difference", "positive_class": "1",
             "margin": 0.06, "raises": 1, "eligibility": [],
             "groups": {"a": [{"column": side, "op": "in", "value": spelt}],
                        "b": [{"column": side, "op": "==", "value": "usual"}]}}  # fmt: skip
    kept = made.table[made.table["hospdead"].astype(str) != "-999"]
    assert truth.other_question(key, study, kept, rows) == []
    # mended in code, then told by its one name
    study["groups"]["a"] = [{"column": side, "op": "==", "value": "early"}]
    assert truth.other_question(key, study, kept, rows) == []
    study["groups"]["a"] = study["groups"]["b"]
    assert truth.other_question(key, study, kept, rows) != []
