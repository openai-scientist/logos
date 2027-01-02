"""The locked answer beside the other reasonable ways of cleaning: a table where one choice
flips it and one where nothing moves, run through the platform's harness; then what is counted,
said and never said."""

from __future__ import annotations

import contextlib
import io
import json
from types import SimpleNamespace as N

import numpy as np
import pandas as pd
import pytest
from logos_data.objects import Finding, Step
from logos_dataset.multiverse import choices_of, possible, rebuilt, recipe_of, ways
from logos_design.check import sandbox_files
from logos_design.rules import comparison, stability_rule

from logos_execution.cleanings import (
    CHANGES,
    DOUBTED,
    UNFINISHED,
    Way,
    compare,
    counted,
    limits,
    usable,
)
from logos_execution.evidence import registered
from logos_execution.page import _cleanings, _doubts
from logos_execution.results import Item, Result
from logos_execution.words import Scale

GROUPS = {"a": [{"column": "age", "op": ">=", "value": 50}],
          "b": [{"column": "age", "op": "<", "value": 50}]}  # fmt: skip
PLAN = {"mode": "full", "question_type": "compare_groups", "returns": "platform_method",
        "kind": "continuous", "outcome": "y", "positive_class": None, "features": [],
        "scheme": "none", "configs": [], "metrics": [], "groups": GROUPS,
        "adjust_for": []}  # fmt: skip


def _protocol(sesoi=0.3, multiplicity="none", family=None):
    rule = comparison(sesoi=sesoi, higher_is_better=True, compared="50 or more",
                      reference="under 50", groups=True)  # fmt: skip
    return N(analysis=N(rule=rule, multiplicity=multiplicity), family=family,
             question=N(hypothesis=None, question_type="compare_groups"))  # fmt: skip


def _result(*values, n=1000, df=None, keys=("k",)) -> Result:
    items = [Item(key=k, kind="estimate", metric=None, label=f"the {k}",
                  evidence=registered(*values, n, df=df)) for k in keys]  # fmt: skip
    return Result(design="d", member="H1", part="sealed", question_type="compare_groups",
                  items=items, rows=n)  # fmt: skip


def _harness(table: pd.DataFrame, folder) -> Result:
    """The platform's own harness on one table, as the sandbox runs it."""
    (folder / "plan.json").write_text(json.dumps(PLAN))
    table.to_parquet(folder / "table.parquet")
    source = compile(sandbox_files()["harness.py"], "harness.py", "exec")
    with contextlib.chdir(folder), contextlib.redirect_stdout(io.StringIO()):
        exec(source, {"__name__": "__main__"})  # noqa: S102
    said = json.loads((folder / "facts.json").read_text())["estimate"]
    return _result(*np.load(folder / "estimate.npy"), n=said["n_a"] + said["n_b"], df=said["df"])


def made(coded_high: bool) -> pd.DataFrame:
    """2,000 people, 15% of them with 99 written for an age nobody asked. Age and y are unrelated;
    with ``coded_high`` those of no known age score 2 higher, else they are like the others."""
    rng = np.random.default_rng(7)
    age, unasked = rng.integers(20, 80, 2000), rng.random(2000) < 0.15
    y = rng.normal(10, 1, 2000) + 2 * (unasked & coded_high)
    return pd.DataFrame({"age": np.where(unasked, 99, age), "town": rng.choice(["a", "b "], 2000),
                         "y": y})  # fmt: skip


def on_the_other_cleanings(table: pd.DataFrame, folder) -> dict:
    """The answer on the sealed rows of ``table`` as published, beside every way left open: 99 of
    unknown meaning, and spaces taken off the town on an assumption."""
    code = Finding(check="c", check_version="1", kind="end_code", columns=["age"],
                   statistics={"value": 99})  # fmt: skip
    trim = Step(id="trim", kind="normalize_text", columns=["town"], step_class="format",
                reason="looks the same", proposed_by="agent", state="approved")  # fmt: skip
    base = [{"step": "trim", "kind": trim.kind, "step_class": "format", "columns": ["town"],
             "params": {}}]  # fmt: skip
    choices = choices_of([trim], [code], ["y"])
    aside = np.random.default_rng(2).random(len(table)) < 0.5
    found, main, seen = [], None, {}
    for picked in ways(choices):
        whole, development = rebuilt(table, recipe_of(base, choices, picked), ["y"], aside)
        rows = whole.drop(index=development.index)[["age", "y"]].reset_index(drop=True)
        key = rows.to_json()
        state = "same_table" if key in seen else "run"
        result = seen.setdefault(key, None) or _harness(rows, folder)
        seen[key] = result
        if main is None:
            main = result
            continue
        both = enumerate(zip(choices, picked, strict=True))
        changed = {str(i): c["said"][o] for i, (c, o) in both if o in c["said"]}
        found.append(Way(changed=changed, state=state, result=result))
    about = {str(i): c["about"] for i, c in enumerate(choices)}
    return compare(_protocol(), main, found, possible=possible(choices), about=about, alpha=0.05)


def test_one_choice_of_cleaning_flips_the_answer_and_the_report_says_which(tmp_path):
    found = on_the_other_cleanings(made(coded_high=True), tmp_path)
    (r,) = found["results"]
    # as published the people nobody asked count as 99 years old, and make the older ones score more
    assert (found["possible"], found["run"], found["same_table"], found["not_run"]) == (4, 2, 2, 0)
    assert r["estimate"] == r["highest"] > 0.4 and abs(r["lowest"]) < 0.2
    assert (r["with_a_number"], r["same_answer"], len(r["other_answer"])) == (4, 2, 2)
    assert r["moved_most_by"]["choice"] == "age: values read as missing"
    assert r["moved_most_by"]["by"] == pytest.approx(r["highest"] - r["lowest"])
    (limit,) = limits(found)
    assert limit["kind"] == CHANGES and "2 of the 4 ways" in limit["text"]
    assert "age: values read as missing" in limit["text"]


def test_where_no_choice_matters_the_answer_stands_and_no_limit_is_made(tmp_path):
    found = on_the_other_cleanings(made(coded_high=False), tmp_path)
    (r,) = found["results"]
    assert r["highest"] - r["lowest"] < 0.1 and r["same_answer"] == r["with_a_number"] == 4
    assert r["other_answer"] == [] and limits(found) == []


def test_an_answer_that_turns_on_a_value_in_doubt_says_so_beside_the_number():
    found = compare(_protocol(), _result(1.0, 0.6, 1.4),
                    [Way(changed={"0": "x"}, state="run", result=_result(0.0, -0.2, 0.2))],
                    possible=2, about={"0": "0 in price read as missing"},
                    doubted={"0": "0 in price"}, alpha=0.05)  # fmt: skip
    assert found["doubted"][0]["results"][0]["same_answer"] is False
    (said,) = [x["text"] for x in limits(found) if x["kind"] == DOUBTED]
    assert "without it the number is 0 (range -0.2 to 0.2), beside 1 with it" in said
    assert "then gives another answer" in said
    beside = {"cleanings": {"d": found}, "data": {}, "results": [], "designs": [{"design": "d"}]}
    assert any("rests on 0 in price being a real value" in x
               for x in _doubts(beside, {}, {"design": "d"}, Scale({}, {})))  # fmt: skip


@pytest.mark.parametrize("state", ["run", "failed"])
def test_a_value_in_doubt_keeps_the_main_number_and_has_the_other_beside_it(state):
    main = _result(1.0, 0.6, 1.4)
    gave = {"result": _result(0.9, 0.5, 1.3)} if state == "run" else {"why": "its run stopped"}
    found = compare(_protocol(), main, [Way(changed={"0": "x"}, state=state, **gave)], possible=2,
                    about={"0": "0 in price read as missing"}, doubted={"0": "0 in price"},
                    alpha=0.05)  # fmt: skip
    (said,) = [x["text"] for x in limits(found) if x["kind"] == DOUBTED]
    assert said.startswith("Nobody could say whether 0 in price is a real value")
    assert "main number keeps it" in said
    (d,) = found["doubted"]
    if state == "failed":
        assert d["results"] == [] and "there is no number without it (its run stopped)" in said
        return
    (r,) = d["results"]
    assert (r["estimate"], r["without"]) == (1.0, 0.9) and r["low"] < 0.9 < r["high"]
    told, _ = _cleanings({"cleanings": {"d": found}}, {"design": "d", "results": [
        {"key": "d/sealed/k"}]}, Scale({}, {}))  # fmt: skip
    assert any(x.startswith("Without 0 in price, which may be no real value: 0.9, range 0.5 to "
                            "1.3, beside 1 with it") for x in told)  # fmt: skip


def test_every_way_left_open_is_counted_whatever_became_of_it():
    main = _result(1.0, 0.6, 1.4)
    tried = [
        Way(changed={"0": "x"}, state="run", result=_result(0.9, 0.5, 1.3)),
        Way(changed={"1": "y"}, state="same_table", result=main),
        Way(changed={"0": "x", "1": "y"}, state="failed", why="its run stopped"),
    ]
    found = compare(_protocol(), main, tried, possible=12, about={"0": "X", "1": "Y"}, alpha=0.05)
    tally = found["run"] + found["same_table"] + len(found["failed"]) + found["not_run"]
    assert tally == found["possible"] == 12 and found["not_run"] == 8
    (r,) = found["results"]
    assert r["with_a_number"] == r["same_answer"] == 3  # the failed one agrees with nothing
    (limit,) = limits(found)
    assert limit["kind"] == UNFINISHED
    for said in ("Of 12 ways", "ran on 2", "1 gave the plan the very same", "1 could not be run",
                 "8 were not tried"):  # fmt: skip
        assert said in counted(found) and said in limit["text"]


def test_it_gives_no_best_way_and_no_pooled_number_and_the_page_keeps_the_answer():
    main = _result(1.0, 0.6, 1.4, keys=("k", "other"))
    other = Way(changed={"0": "age: not done"}, state="run",
                result=_result(-1.0, -1.4, -0.6, keys=("k", "other")))  # fmt: skip
    found = compare(_protocol(), main, [other], possible=2, about={"0": "age"}, alpha=0.05)
    text = json.dumps(found)
    assert not [w for w in ("pooled", "best", "p_value", '"p"', "mean") if w in text]
    answer = {"design": "d", "results": [{"key": "d/sealed/k"}]}
    told, each = _cleanings({"cleanings": {"d": found}}, answer, Scale({}, {}))
    assert "from -1 to 1 over the 2 that gave one, and 1 of 2 give the same answer" in told[1]
    assert told[-1].endswith("the answer stays the one above.")
    assert len(told) == 4 and len(each) == 2 and "age: not done: -1, range -1.4 to -0.6" in each[1]
    # of the plan's results, only those the answer rests on are on the page
    assert "the other" not in " ".join(told + each)
    why = {"cleanings": {"d": {"why_not": "it had not run"}}}
    assert "was not checked: it had not run." in _cleanings(why, answer, Scale({}, {}))[0][0]
    assert _cleanings({}, answer, Scale({}, {})) == ([], [])


def _both(a, b) -> Result:
    """Two results of one design: ``a`` and ``b`` their estimates, each with a spread of one."""
    items = [_result(x, x - 1.96, x + 1.96, keys=(k,)).items[0] for k, x in (("a", a), ("b", b))]
    return _result(0, -1, 1).model_copy(update={"items": items})


def test_a_way_is_read_with_the_adjustment_the_plan_makes_and_the_reader_told_what_it_leaves_out():
    """Of two results read together by Holm, 2.1 spreads are not enough and 2.6 are."""
    members = [N(id=h, primary=True, claim="confirmatory") for h in ("H1", "H2")]
    plan = _protocol(None, "holm", N(combine="holm", members=members))
    way = Way(changed={"0": "x"}, state="run", result=_both(2.6, 0))
    found = compare(plan, _both(2.1, 0), [way], possible=2, about={"0": "X"}, alpha=0.05)
    assert [r["same_answer"] for r in found["results"]] == [1, 2]
    assert "without its adjustment for the study's other hypotheses" in limits(found)[0]["text"]
    # a stability is tested by no p-value, and has an answer all the same
    steady = _protocol()
    steady.analysis.rule = stability_rule(0.75)
    way = Way(changed={"0": "x"}, state="run", result=_result(0.4, 0.3, 0.5))
    main = _result(0.9, 0.8, 1.0)
    (r,) = compare(steady, main, [way], possible=2, about={"0": "X"}, alpha=0.05)["results"]
    assert (r["same_answer"], len(r["other_answer"])) == (1, 1)


@pytest.mark.parametrize("multiplicity", ["none", "holm"])
def test_a_result_a_way_gave_no_number_is_counted_where_it_is_missing(multiplicity):
    main = _both(3, 3)
    lost = main.model_copy(update={"items": main.items[:1], "not_computed": ["b: no variation"]})
    found = compare(_protocol(None, multiplicity), main,
                    [Way(changed={"0": "x"}, state="run", result=lost)],
                    possible=2, about={"0": "X"}, alpha=0.05)  # fmt: skip
    # read together, one that is missing leaves the other nothing to be adjusted with
    assert [r["no_number"] for r in found["results"]] == [int(multiplicity == "holm"), 1]
    (limit,) = limits(found)
    assert limit["kind"] == UNFINISHED
    assert "the b: ways that gave no number to read it by: 1." in limit["text"]


def test_only_a_number_that_can_be_used_is_set_beside_others():
    good = {"result": {"items": [{}]}, "check": {"status": "passed"}, "recount": {"state": "same"}}
    assert usable(good)
    for part in ({"result": {"items": []}}, {"check": {"status": "leak"}},
                 {"recount": {"state": "mismatch"}}):  # fmt: skip
        assert not usable(good | part)
    assert not usable({})
