"""The other reasonable ways of cleaning, as Execution takes them once a plan is locked: which
steps leave a choice, the order the ways come in, and every row staying in the part its seal put
it in, whatever a recipe drops."""

import itertools

import numpy as np
import pandas as pd
import pytest

from logos_data.objects import Finding, Step
from logos_dataset.multiverse import choices_of, possible, rebuilt, recipe_of, ways
from logos_dataset.steps import StepRefused, code_runner


def _step(id, kind, columns, state="approved", evidence=(), findings=(), **params):
    return Step(id=id, kind=kind, columns=columns, step_class="value", params=params, reason="r",
                proposed_by="agent", state=state, evidence=list(evidence),
                findings=list(findings))  # fmt: skip


def _found(kind, columns, **more):
    return Finding(check="c", check_version="1", kind=kind, columns=columns, **more)


def _recipe(steps):
    return [{"step": s.id, "kind": s.kind, "step_class": s.step_class, "columns": s.columns,
             "params": s.params} for s in steps if s.state == "approved"]  # fmt: skip


def test_only_what_the_record_leaves_open_is_a_choice():
    code = _found("end_code", ["age"], statistics={"value": 99})
    looked = code.model_copy(update={"id": "again", "based_on": [code.id], "version": 2})
    waits = _found("missing_word", ["town"], statistics={"words": ["none"]})
    # rows alike on a few answers, none with a value of their own: people, not copies
    alike = _found("exact_duplicates", ["age", "town"], counts={"n_only_in_copies": 0})
    copies = alike.model_copy(update={"id": "copies", "counts": {"n_only_in_copies": 3}})
    steps = [
        _step("open", "to_missing", ["age"], findings=[code.id], values=[99], reason="unknown"),
        _step("other", "clip", ["age"], state="rejected", upper=90),
        _step("mean", "fill_mean", ["age"], state="rejected"),  # it learns: never in a recipe
        _step("quoted", "to_missing", ["pay"], evidence=["columnmeaning-1"], values=[0]),
        _step("measured", "to_missing", ["tax"], evidence=["finding-1", "run-1"], values=[0]),
        _step("outcome", "map_values", ["y"], mapping={"yes": 1}),
        # what the person declined to do to the outcome never comes back as a cleaning
        _step("declined", "to_missing", ["y"], state="rejected", findings=[code.id], values=[99]),
    ]
    found = choices_of(steps, [code, looked, waits, alike, _found("end_code", ["y"])], ["y"])
    assert [c["finding"] for c in choices_of([], [alike, copies], ["y"])] == ["copies"]
    # the approved step answers the finding in its later version too: it is one choice, not two
    assert [(c["step"], list(c["options"])) for c in found] == [
        ("open", ["as approved", "without it", "clip instead (other)"]),
        ("measured", ["as approved", "without it"]),
        (None, ["kept", "to_missing"]),
    ]
    assert possible(found) == 12
    assert found[0]["said"]["without it"] == "age: values read as missing, not done"


def test_values_past_what_is_possible_are_a_choice_while_nobody_settled_them():
    """On the outcome too: 2 of 6 hours no day has, which nobody said were wrong or real."""
    def said(high, kind="contract", **more):
        stated = {"low": 0, "high": high, "range_source": {"kind": kind}}
        return _found("out_of_range", ["y"], statistics=stated,
                      reads_outcome=True, **more).model_copy(
                          update={"check": "agent:valid_range"})  # fmt: skip

    first, last = said(12), said(24)
    (choice,) = choices_of([], [first, last], ["y"])
    assert choice["finding"] == last.id  # the range given last
    answered = said(20, "reasoning")  # what somebody answered goes before a later contract
    assert [c["finding"] for c in choices_of([], [answered, last], ["y"])] == [answered.id]
    # the one it took the place of is rejected after it: that hides nothing
    gone = first.model_copy(update={"source": "rejected"})
    assert [c["finding"] for c in choices_of([], [first, last, gone], ["y"])] == [last.id]
    parent = pd.DataFrame({"g": list("aabbab"), "y": [8, 30, 7, 9, 99, 6]})
    recipe = recipe_of([], [choice], ["to_missing"])
    whole, _ = rebuilt(parent, recipe, ["y"], None)
    assert whole["y"].isna().tolist() == [False, True, False, False, True, False]
    # settled by a person, or answered by a step, it is no choice any more
    assert not choices_of([], [said(24, status="signal")], ["y"])
    step = _step("s", "to_missing", ["y"], findings=[last.id], above=24, reason="unknown")
    assert not choices_of([step], [last], ["y"])


def test_a_value_of_the_outcome_nobody_can_say_is_real_is_kept_or_left_out():
    """Eight real runs averaged a 999, a price of 0 or a pay of 15000 nobody knew: the suspicion
    stayed in the data stage."""
    odd = _found("end_code", ["pay"], statistics={"value": 15000.0}, reads_outcome=True)
    (choice,) = choices_of([], [odd], ["pay"])
    assert list(choice["options"]) == ["kept", "to_missing"]
    assert choice["doubted"] == "15,000 in pay"
    table = pd.DataFrame({"pay": [15000.0, 20.0, 15000.0, 40.0]})
    (kept, out) = (
        rebuilt(table, recipe_of([], [choice], picked), ["pay"], None)[0]["pay"].tolist()
        for picked in ways([choice])
    )
    assert kept == [15000, 20, 15000, 40] and [x for x in out if x == x] == [20, 40]
    # the person declined the step for it: theirs to say, and no other way of cleaning
    no = _step("no", "to_missing", ["pay"], state="rejected", findings=[odd.id], values=[15000])
    assert choices_of([no], [odd], ["pay"]) == []
    # a step for a range took it out: the report said the main number kept a value it did not hold
    for bounds, left in (({"above": 1500.0}, 0), ({"values": [15000]}, 0), ({"below": 5}, 1)):
        step = _step("s", "to_missing", ["pay"], reason="unknown", **bounds)
        assert len([c for c in choices_of([step], [odd], ["pay"]) if c.get("doubted")]) == left


def test_the_ways_start_with_the_one_taken_and_change_the_fewest_choices_first():
    choices = [{"options": dict.fromkeys(names)} for names in ("ab", "ab", "abc")]
    every = list(ways(choices))
    assert len(every) == len({tuple(w) for w in every}) == possible(choices) == 12
    changed = [sum(o != "a" for o in w) for w in every]
    assert changed == sorted(changed) and changed[:5] == [0, 1, 1, 1, 1]
    # a cap is read before the ways are listed: thirty choices make a billion of them
    many = [{"options": dict.fromkeys("ab")} for _ in range(30)]
    assert possible(many) == 2**30 and len(list(itertools.islice(ways(many), 32))) == 32


def test_the_rows_of_the_seal_stay_put_whatever_a_way_drops():
    rng = np.random.default_rng(1)
    parent = pd.DataFrame({"id": np.arange(200), "a": rng.integers(0, 40, 200),
                           "b": rng.integers(0, 2, 200), "y": rng.integers(0, 2, 200)})  # fmt: skip
    aside = rng.random(200) < 0.3
    steps = [
        _step("copies", "drop_duplicates", ["a", "b"]),
        _step("code", "to_missing", ["a"], values=[39], reason="unknown"),
    ]
    choices = choices_of(steps, [], ["y"])
    sizes = set()
    for picked in ways(choices):
        recipe = recipe_of(_recipe(steps), choices, picked)
        whole, development = rebuilt(parent, recipe, ["y"], aside)
        assert development.index.isin(whole.index).all()
        sealed = whole.drop(index=development.index)
        assert aside[sealed["id"]].all() and not aside[development["id"]].any()
        assert len(sealed) + len(development) == len(whole)
        sizes.add((len(development), len(sealed)))
    assert len(sizes) == 2 and max(sizes) == (int((~aside).sum()), int(aside.sum()))


def test_a_way_whose_rows_cannot_be_followed_is_refused():
    parent = pd.DataFrame({"a": [1, 2, 3], "y": [0, 1, 0]})
    step = {"step": "s", "kind": "code", "step_class": "rows", "columns": ["a"],
            "params": {"code": "def step(df): return df.reset_index(drop=True)"}}  # fmt: skip

    def loses(table, code, parts):
        made = table.copy()
        made.index = made.index + 10
        return [made] + [made] * len(parts)

    with code_runner(loses), pytest.raises(StepRefused):
        rebuilt(parent, [step], ["y"], np.array([False, True, False]))


def test_a_way_never_carries_the_sealed_rows_into_the_open_ones():
    """A step written as code read each row alone, for the step before it had filled every gap.
    Without that step it fills them with the mean of the column, sealed rows and all."""
    parent = pd.DataFrame({"x": ["?", *map(str, range(1, 60))], "y": 0})
    aside = np.arange(60) >= 40
    mapped = {"step": "m", "kind": "map_values", "step_class": "value", "columns": ["x"],
              "params": {"mapping": {"?": "0"}}}  # fmt: skip
    filled = {"step": "c", "kind": "code", "step_class": "value", "columns": ["x"],
              "params": {"code": "def step(df): ..."}}  # fmt: skip

    def runs(table, code, parts):
        def step(df):
            x = pd.to_numeric(df["x"], errors="coerce")
            return df.assign(x=x.fillna(x.mean()) * 2)

        return [step(table), *(step(table.loc[p]) for p in parts)]

    with code_runner(runs):
        approved = [mapped, filled]
        whole, development = rebuilt(parent, approved, ["y"], aside, approved)
        assert (len(whole), len(development), development["x"].iloc[0]) == (60, 40, 0)
        with pytest.raises(StepRefused, match="learns from other rows"):
            rebuilt(parent, [filled], ["y"], aside, approved)
