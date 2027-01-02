"""The check that tells a rival explanation apart is run by code, with the plan's one change."""

from __future__ import annotations

from types import SimpleNamespace as N

import pytest
from logos_design.rules import comparison

from logos_execution import forks
from logos_execution.answer import otherwise
from logos_execution.decide import Claimed, decide
from logos_execution.evidence import registered
from logos_execution.forks import name_of, plan_of, variants
from logos_execution.words import both

GROUPS = {"a": [{"column": "arm", "op": "==", "value": "a"}],
          "b": [{"column": "arm", "op": "==", "value": "b"}], "a_label": "A"}  # fmt: skip


def _protocol(**checks):
    forks = [N(id=k, name=k, change=k, kept=True, check=c) for k, c in checks.items()]
    return N(forks=forks, data=N(limitations=[], outcome="y", outcome_kind="continuous"),
             features=[], question_type="compare_groups", adjust_for=["age"])  # fmt: skip


def test_a_rival_check_is_the_plan_with_its_one_change():
    only = {"column": "town", "op": "==", "value": "big"}
    p = _protocol(r1={"adjust_for": "income"}, r2={"restrict": only}, r3=None)
    adjusted, restricted, control = variants(p)
    plan = {"groups": GROUPS, "adjust_for": ["age"]}
    assert (adjusted.kind, adjusted.reads) == ("run", ["income"])
    assert plan_of(p, adjusted, plan)["adjust_for"] == ["age", "income"]
    assert restricted.reads == ["town"]
    held = plan_of(p, restricted, plan)["groups"]
    assert held["a"] == [*GROUPS["a"], only] and held["b"] == [*GROUPS["b"], only]
    assert held["a_label"] == "A" and plan["groups"] is GROUPS
    assert control.kind == "agent"


def test_the_values_as_recorded_run_the_same_plan_on_another_table():
    p = _protocol(**{"as_recorded:y": {"as_recorded": "y"}})
    (raw,) = variants(p)
    plan = {"groups": GROUPS, "adjust_for": ["age"]}
    assert (raw.kind, raw.as_recorded, raw.reads) == ("run", "y", [])
    assert plan_of(p, raw, plan) == {**plan, "fork": "as_recorded:y"}


def _planned(check, *, sesoi=1.0):
    p = _protocol(r1=check)
    p.analysis = N(rule=comparison(sesoi=sesoi, higher_is_better=True, compared="A", reference="B",
                                   groups=True))  # fmt: skip
    p.question, p.estimand = N(hypothesis=None, question_type="compare_groups"), None
    return p


def _result(at, half=1.0):
    evidence = registered(at, at - half, at + half, 1000)
    return N(items=[N(key="k", label="k", evidence=evidence)], not_computed=[])


def _read(p, main, check, was=None):
    """The main result, and the check beside it, as the platform reads them."""
    claimed = Claimed(key="d/sealed/k", design="d", member="H1", rule=p.analysis.rule,
                      evidence=main.items[0].evidence)  # fmt: skip
    (d,) = decide([claimed], within={}, family=None, level="confirmation")
    (one,) = forks.read_forks(
        p, design="d", member="H1", part="sealed", main=main, alpha=0.05,
        main_decisions={"k": d.model_copy(update={"conclusion": was or d.conclusion})},
        runs={"r1": check},
    )  # fmt: skip
    return N(key="d/sealed/k", item="k", decision=d), one


def test_a_check_is_read_alone_so_only_the_data_make_it_answer_otherwise():
    def holds(at, was, first=1.5):
        return _read(_planned({"adjust_for": "income"}), _result(first), _result(at), was)[1].holds

    assert holds(1.4, "better_size_unclear") and holds(0.5, "better_size_unclear") is False
    # adjusted with the family's other results the main one settles nothing; alone, it says more
    assert holds(1.4, "inconclusive")
    # lower, and lower by the size that matters, answer "it is lower" otherwise
    assert holds(-1.6, "worse", first=-1.5) and holds(-2.5, "worse", first=-1.5) is False


def test_two_checks_that_are_one_computation_count_once():
    p = _planned({"adjust_for": "income"})
    p.forks = [*p.forks, N(**{**vars(p.forks[0]), "id": "r2"})]
    evidence = _result(1.5).items[0].evidence
    main = decide([Claimed(key="d/sealed/k", design="d", member="H1", rule=p.analysis.rule,
                           evidence=evidence)], within={}, family=None, level="confirmation")
    first, again = forks.read_forks(
        p, design="d", member="H1", part="sealed", main=_result(1.5), alpha=0.05,
        main_decisions={"k": main[0]}, runs={"r1": _result(1.4), "r2": _result(1.4)},
    )  # fmt: skip
    assert first.holds is True and first.why is None
    assert again.holds is None and again.why == forks.SAME_MODELS


ONLY = {"restrict": {"column": "town", "op": "==", "value": "big"}}
MORE = {"adjust_for": "income"}


@pytest.mark.parametrize(("check", "main", "beside", "sesoi", "said"), [
    # rows left out widen the interval: that settles less, and says nothing else
    (ONLY, (2.0, 0.5), (1.5, 2.5), 1.0, None),
    (ONLY, (2.1, 1.0), (2.0, 1.1), 1.0, None),
    (ONLY, (2.0, 0.5), (-2.0, 0.5), 1.0, "2 higher in the main comparison, but 2 lower on the "
     "rows where town == big."),
    # a column more held equal, and the claim is gone: it rests on what was left out
    (MORE, (2.0, 0.5), (0.5, 2.5), 1.0, "but not clear any more with income held equal too."),
    (MORE, (2.0, 0.5), (0.1, 0.5), None, "but not clear any more with income held equal too."),
    (MORE, (2.1, 1.0), (2.0, 1.1), 1.0, "but not surely by the size that matters with income"),
    (MORE, (1.5, 1.0), (2.5, 1.0), 1.0, None),
    (MORE, (1.0, 2.0), (0.5, 2.0), 1.0, None),
    (MORE | ONLY, (2.0, 0.5), (0.0, 0.5), 1.0, "but no difference of the size that matters with "
     "income held equal too on the rows where town == big."),
])  # fmt: skip
def test_only_a_check_that_answers_otherwise_is_said_with_the_answer(
    check, main, beside, sesoi, said
):  # fmt: skip
    p = _planned(check, sesoi=sesoi)
    reading, one = _read(p, _result(*main), _result(*beside))
    text = both({"results": [{"key": reading.key, "estimate": main[0]}],
                 "otherwise": otherwise(reading, p, [one])})  # fmt: skip
    assert said in text if said else not text


def test_a_check_is_named_by_what_it_changed_and_many_columns_are_counted():
    def named(name, change="", check=None):
        return name_of(N(id="rival:4", name=name, change=change, check=check))

    change = "Repeat the main analysis with sps added to the adjustment."
    assert named("Other explanation 4", change) == "With sps also held equal"
    assert named("Also holding sps equal", change) == "Also holding sps equal"
    assert named("Without a, b, c, d, e", check={"without": list("abcde")}) == "Without 5 columns"
