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


def _protocol(direction: str = "increase", *, sets: bool = False):
    p = _protocols()["D-H1"]
    question = p.question.model_copy(update={"hypothesis": {"id": "H1", "direction": direction}})
    data = p.data.model_copy(
        update={"sealed": Sealed(id="s", method="tail_by_order", rows=50)}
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


def _answer(p, *readings, evidence=None, rows_opened=False):
    held = {r.key: _evidence(r) for r in readings} | (evidence or {})
    (found,) = answers({"D": p}, {"D": "H1"}, list(readings), held, rows_opened=rows_opened)
    return found


def _evidence(r: Reading, df=None, values=()) -> Evidence:
    """What ``_read`` read a result from."""
    half = (r.decision.interval[1] - r.decision.interval[0]) / 2
    return Evidence(method="registered_interval", estimate=r.decision.estimate, n=100, df=df,
                    values=list(values), se=half / stats.norm.ppf(1 - r.decision.alpha / 2))


def test_an_answer_says_when_the_size_it_rests_on_is_the_assistants():
    p = _protocol()

    def said(who):
        own = [c.model_copy(update={"set_by": who}) for c in p.choices if c.field == "sesoi"]
        assert own
        return _answer(p.model_copy(update={"choices": own}), _read(p, 0.05, 0.01))

    assert "assistant's own choice" in said("agent")["size_unconfirmed"]
    assert said("agent_accepted")["size_unconfirmed"] is None
    assert said("agent")["answer"] == said("researcher")["answer"]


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


def test_an_open_answer_says_why_and_drafts_a_second_round_on_the_sealed_rows():
    p = _protocol()
    found = _answer(p, _read(p, 0.014, 0.03))
    (why,) = found["causes"]
    assert why["code"] == "too_imprecise"
    # by hand: 80% power needs 1.96 + 0.8416 = 2.8016 standard errors; (0.03 x 2.8016 / 0.01)^2
    assert why["df"] is None and why["times_more_data"] == math.ceil(70.64)
    assert left_open(found) == " The range is too wide for the size that matters."
    draft = found["round_two"]  # what to change is the assistant's to propose
    assert "changes" not in draft and draft["may_confirm"]
    assert draft["rows"] == "sealed_rows_still_closed" and draft["needs_approval"]
    assert found["conditions"] == ["rows may repeat one client"]


def test_how_many_more_rows_is_read_under_the_t_the_result_was_read_with():
    """Five folds of five repeats are read on 4 degrees of freedom; the folds were counted, 24."""
    p = _protocol()
    read = _read(p, 0.0, 0.01)
    held = {read.key: _evidence(read, df=4, values=[0.001] * 25)}
    [why] = _answer(p, read, evidence=held)["causes"]
    # n times the rows put the size n^0.5 standard errors away: n is the first to see it 80%
    chance = stats.nct.sf(stats.t.ppf(0.975, 4), 4, math.sqrt(why["times_more_data"]))
    before = stats.nct.sf(stats.t.ppf(0.975, 4), 4, math.sqrt(why["times_more_data"] - 1))
    assert why["df"] == 4 and before < 0.8 <= chance


def test_rows_already_opened_confirm_nothing_a_second_time():
    p = _protocol()  # they were closed when the plan was locked
    lead = _read(p, 0.05, 0.01)
    sealed = _read(p, 0.014, 0.03, part="sealed")
    found = _answer(p, lead, sealed, rows_opened=True)
    assert found["part"] == "sealed" and found["answer"] == "inconclusive"
    # another Workspace opened them after the lock, and this one read its development rows alone
    beside = _answer(p, _read(p, 0.014, 0.03), rows_opened=True)
    for draft in (found["round_two"], beside["round_two"]):
        assert draft["rows"] == "new_data_needed" and not draft["may_confirm"]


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
