"""The five answers a study gives, the causes of an open one and the draft of its second round."""

from __future__ import annotations

import math

import pytest
from logos_design.model import Config, Sealed
from scipy import stats

from logos_execution.answer import _numbers, answers, kind_of
from logos_execution.decide import Claimed, answer_of, decide
from logos_execution.evidence import Evidence
from logos_execution.family import Reading
from logos_execution.words import left_open
from tests.test_family_run import _protocols


def _protocol(direction: str = "increase", *, spent: bool = False, sets: bool = False):
    p = _protocols()["D-H1"]
    question = p.question.model_copy(update={"hypothesis": {"id": "H1", "direction": direction}})
    data = p.data.model_copy(
        update={"sealed": Sealed(id="s", method="tail_by_order", rows=50, spent=spent)}
    )
    matrix = p.matrix
    if sets:
        matrix = [
            Config(id="C1", model="constant", role="baseline"),
            Config(id="C2", model="m", columns=["a"], role="compared"),
            Config(id="C3", model="m", columns=["a", "b"], role="compared"),
        ]
    return p.model_copy(update={"question": question, "data": data, "matrix": matrix})


def _read(
    p, estimate: float, se: float, *, part="development", key="C2-C1", alpha=0.05
) -> Reading:
    claimed = Claimed(
        key=f"D/{part}/{key}",
        design="D",
        member="H1",
        rule=p.analysis.rule,  # the size that matters is 0.01
        evidence=Evidence(method="registered_interval", estimate=estimate, se=se, n=100),
    )
    (d,) = decide([claimed], within={}, family=None, level="exploration", alpha=alpha)
    return Reading(
        design="D", member="H1", part=part, key=claimed.key, item=key, level="exploration",
        reasons=[], conditions=["rows may repeat one client"], decision=d,
    )  # fmt: skip


def _answer(p, *readings, values=None):
    (found,) = answers({"D": p}, {"D": "H1"}, list(readings), values or {})
    return found


def test_each_of_the_five_answers():
    p = _protocol()
    said = {
        "yes": _read(p, 0.05, 0.01),
        "more_unclear_size": _read(p, 0.02, 0.008),
        "no": _read(p, 0.0, 0.002),
        "inconclusive": _read(p, 0.014, 0.03),
    }
    for kind, reading in said.items():
        assert _answer(p, reading)["answer"] == kind, kind
    assert _answer(p, _read(p, -0.05, 0.01))["answer"] == "no"
    none = _answer(p)
    assert none["answer"] == "not_answerable" and none["round_two"] is None


def test_the_answer_follows_what_the_hypothesis_predicted():
    less = _protocol("decrease")
    less = less.model_copy(
        update={"question": less.question.model_copy(update={"question_type": "compare_groups"})}
    )
    assert kind_of(_read(less, -0.05, 0.01), less) == "yes"
    assert kind_of(_read(less, -0.02, 0.008), less) == "more_unclear_size"
    assert kind_of(_read(less, 0.05, 0.01), less) == "no"
    # a model predicted to score lower: a gain refutes it, whatever kind of design tests it
    model = _protocol("decrease")
    assert model.question.question_type != "compare_groups"
    assert kind_of(_read(model, 0.05, 0.01), model) == "no"
    assert kind_of(_read(model, -0.05, 0.01), model) == "yes"
    same = _protocol("no_difference")
    assert kind_of(_read(same, 0.0, 0.002), same) == "yes"
    assert kind_of(_read(same, 0.05, 0.01), same) == "no"
    assert kind_of(_read(same, 0.02, 0.008), same) == "inconclusive"


def test_less_than_the_size_that_matters_is_answered_on_that_size_not_on_zero():
    """A live run predicted a gain under 250, found +4 [-46; 54], and was answered no."""
    short = _protocol("below_size")
    size = short.analysis.rule.sesoi
    assert kind_of(_read(short, 0.0, size / 10), short) == "yes"
    assert kind_of(_read(short, -size, size / 2), short) == "yes"  # the rule: inconclusive
    assert kind_of(_read(short, 3 * size, size / 4), short) == "no"
    assert kind_of(_read(short, size, size / 4), short) == "inconclusive"
    other = _protocol("above_minus_size")
    assert kind_of(_read(other, -3 * size, size / 4), other) == "no"
    assert kind_of(_read(other, 3 * size, size / 4), other) == "yes"


def test_a_claim_of_less_than_the_size_read_with_others_is_answered_on_that_size_too():
    p = _protocol("below_size")
    rule = p.analysis.rule.model_copy(update={"higher_is_better": False})
    lower = p.model_copy(update={"analysis": p.analysis.model_copy(update={"rule": rule})})
    size = rule.sesoi

    def pair(plan, estimate, se):
        asked = [Claimed(key=k, design="D", member="H1", rule=plan.analysis.rule,
                         evidence=Evidence(method="registered_interval", estimate=estimate, se=se,
                                           n=100)) for k in ("a", "b")]  # fmt: skip
        return decide(asked, within={"D": "holm"}, family=None, level="exploration")

    for plan in (p, lower):
        assert {answer_of(d, plan) for d in pair(plan, -size, size / 2)} == {"yes"}
        assert {answer_of(d, plan) for d in pair(plan, 2 * size, size / 4)} == {"no"}
        # clear of the size alone, not once two are read together
        near = pair(plan, 0.0, size / 2.1)
        assert near[0].interval[1] < size and answer_of(near[0], plan) == "inconclusive"


@pytest.mark.parametrize(("direction", "estimate", "opposite"), [
    ("increase", -0.01, True), ("increase", 0.01, False), ("increase", -0.001, False),
    ("decrease", 0.01, True), ("no_difference", -0.01, False),
])  # fmt: skip
def test_a_result_wholly_on_the_side_not_predicted_says_so(direction, estimate, opposite):
    p = _protocol(direction)
    assert _numbers(_read(p, estimate, 0.001), p).get("opposite", False) is opposite


def test_a_result_whose_estimate_settles_nothing_either_leans_nowhere():
    from logos_design.rules import comparison

    p = _protocol("no_difference")
    rule = comparison(sesoi=None, higher_is_better=True, compared="a", reference="b")
    p = p.model_copy(update={"analysis": p.analysis.model_copy(update={"rule": rule})})
    found = _answer(p, _read(p, 5.0, 3.0))
    assert found["answer"] == "inconclusive" and "leans" not in found["results"][0]


def test_an_open_answer_says_why_and_drafts_a_second_round_on_the_sealed_rows():
    p = _protocol()
    found = _answer(p, _read(p, 0.014, 0.03), values={"D/development/C2-C1": [0.01, 0.02, 0.012]})
    (why,) = found["causes"]
    assert why["code"] == "too_imprecise" and why["times_more_data"] > 50
    # three folds: a t interval with two degrees of freedom, sized under the same t
    assert why["df"] == 2
    assert why["se"] == pytest.approx(why["half_width"] / stats.t.ppf(0.975, 2))
    needed = why["size_that_matters"] / (stats.t.ppf(0.975, 2) + stats.t.ppf(0.8, 2))
    assert why["times_more_data"] == math.ceil((why["se"] / needed) ** 2)
    # what to go by until more is known: the numbers, and the side the estimate alone is on
    (numbers,) = found["results"]
    assert numbers["low"] < numbers["estimate"] == 0.014 < numbers["high"]
    assert numbers["leans"] == "yes"  # 0.014 is beyond the 0.01 that matters
    assert left_open(found) == (
        " The range is too wide for the size that matters. The estimate alone leans to yes: a lead "
        "to go by, not a conclusion."
    )
    draft = found["round_two"]
    assert draft["changes"][0] == "confirm_on_sealed" and draft["may_confirm"]
    assert draft["rows"] == "sealed_rows_still_closed" and draft["needs_approval"]
    assert found["conditions"] == ["rows may repeat one client"]


def test_a_result_that_flips_between_periods_is_not_cured_by_more_of_the_same_rows():
    p = _protocol()
    values = {"D/development/C2-C1": [0.06, 0.05, -0.04, 0.03]}
    found = _answer(p, _read(p, 0.014, 0.03), values=values)
    assert [c["code"] for c in found["causes"]] == ["changes_across_folds", "too_imprecise"]
    assert found["causes"][0]["opposite"] == 1
    assert found["round_two"]["changes"][0] == "ask_when_it_holds"
    # one period carries it, the one on the other side is a hair below zero
    values = {"D/development/C2-C1": [0.001, 0.01, 0.002, -0.003, 0.062]}
    (first, *_) = _answer(p, _read(p, 0.014, 0.03), values=values)["causes"]
    assert first["code"] == "one_fold_carries_it" and first["fold"] == 5


def test_rows_already_opened_confirm_nothing_a_second_time():
    p = _protocol(spent=True)
    lead = _read(p, 0.05, 0.01)
    sealed = _read(p, 0.014, 0.03, part="sealed")
    found = _answer(p, lead, sealed)
    assert found["part"] == "sealed" and found["answer"] == "inconclusive"
    assert found["round_two"]["rows"] == "new_data_needed" and not found["round_two"]["may_confirm"]


def test_the_full_model_must_beat_every_rival_it_was_set_against():
    p = _protocol(sets=True)
    rival_alone = _read(p, 0.0, 0.002, key="C2-C1")  # the smaller set: not what is asked
    beats_constant = _read(p, 0.05, 0.01, key="C3-C1")
    beats_rival = _read(p, 0.04, 0.01, key="C3-C2")
    assert _answer(p, rival_alone, beats_constant, beats_rival)["answer"] == "yes"
    loses = _read(p, 0.0, 0.002, key="C3-C2")
    assert _answer(p, rival_alone, beats_constant, loses)["answer"] == "no"
    open_ = _read(p, 0.014, 0.03, key="C3-C2")
    found = _answer(p, rival_alone, beats_constant, open_)
    assert found["answer"] == "inconclusive" and len(found["results"]) == 2


def test_how_many_more_rows_follows_the_level_of_the_plan():
    """At 99%, a half-width equal to the size that matters: ((2.576 + 0.842) / 2.576)^2 = 1.76,
    twice the rows; read as a 95% interval it said three times."""
    p = _protocol()
    se = p.analysis.rule.sesoi / stats.norm.ppf(0.995)
    [why] = _answer(p, _read(p, 0.0, se, alpha=0.01))["causes"]
    assert why["code"] == "too_imprecise" and why["times_more_data"] == 2
