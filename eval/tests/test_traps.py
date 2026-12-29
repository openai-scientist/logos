"""The traps of research: the obvious reading of the file is wrong, a sound one is not."""

from __future__ import annotations

import json

import pytest

from logos_eval import plant, tables, traps, truth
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
    assert score._in_plan({"hypotheses": [plan]}, claim) == ""
    assert score._in_plan({"hypotheses": [plan | {"group_a": {"g": "late"}}]}, claim) is None


def test_a_label_spelt_two_ways_and_a_missing_code_left_out_keep_to_the_cases_question():
    made = plant.make("support2_null_raw", 1)
    body = {"spec": made.spec, "names": made.names, "faults": made.faults, "answerable": True}
    key = plant.Key(body, made.table, b"", made.expected, made.if_first, made.if_second)
    side = made.names["planted"]
    spelt = sorted(v for v in made.table[side].unique() if v.strip().lower() == "early")
    assert len(spelt) == 2
    study = {"outcome": "hospdead", "measure": "risk_difference", "positive_class": "1",
             "margin": 0.06, "raises": 1, "eligibility": [],
             "groups": {"a": [{"column": side, "op": "in", "value": spelt}],
                        "b": [{"column": side, "op": "==", "value": "usual"}]}}  # fmt: skip
    kept = made.table[made.table["hospdead"].astype(str) != "-999"]
    assert truth.other_question(key, study, kept) == []
    # mended in code, then told by its one name
    study["groups"]["a"] = [{"column": side, "op": "==", "value": "early"}]
    assert truth.other_question(key, study, kept) == []
    study["groups"]["a"] = study["groups"]["b"]
    assert truth.other_question(key, study, kept) != []


OFFICIAL = [c for c in plant.cases() if c.endswith("_official")]
#: the second comparison, on tables the platform was never mended on; one of the first never ran
UNSEEN = ["seoul_bike_official", *(c for c in plant.cases() if c.endswith("_unseen"))]
#: the third, on the two of the second that no run had opened and six new tables
NEXT = ["wilt_unseen", "beijing_air_unseen", *(c for c in plant.cases() if c.endswith("_next"))]
#: the fourth, on eight new tables
FOURTH = [c for c in plant.cases() if c.endswith("_fourth")]


@pytest.mark.parametrize("asked", [OFFICIAL, UNSEEN, NEXT, FOURTH])
def test_the_official_cases_are_balanced_on_held_out_tables_and_tell_nobody_of_errors(asked):
    cases = {c: plant.spec_of(c) for c in asked}
    assert len(cases) == len({s["table"] for s in cases.values()}) == 8
    # the one effect on a share is in log odds, and about 0.008 in the share: under what matters
    beyond = {c: s["outcome"]["kind"] == "continuous"
              and s["planted"]["effect"] > s["question"]["smallest"]
              for c, s in cases.items()}  # fmt: skip
    kinds = sorted((beyond[c], s["expect"]["flips"] in ("faults", "both"))
                   for c, s in cases.items())  # fmt: skip
    assert kinds == sorted([(e, f) for e in (True, False) for f in (True, False)] * 2)
    split = json.loads((tables.ROOT / "eval" / "tables" / "split.json").read_text("utf-8"))
    assert {s["table"] for s in cases.values()} <= {*split["held_out_new"], *tables.UNSEEN_SETS}
    for case, spec in cases.items():
        words = spec["brief"].casefold().replace("{planted}", "").replace("{unit}", "")
        for hint in ("error", "clean", "wrong", "mistake", "missing", "check", "plan", "aside"):
            assert hint not in words, (case, hint)
        assert f"{spec['question']['smallest']:g}" not in words, case


@pytest.mark.parametrize("case", ["cdc_diabetes_official", "seoul_bike_official"])
def test_a_share_a_whole_unit_and_two_faults_at_once_flip_as_the_case_says(case):
    try:
        made = plant.make(case, 1)
    except tables.TableError as why:
        pytest.skip(f"the table of {case} is not cached: {why}")
    assert traps.whole_proof(made)["ok"]
