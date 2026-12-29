"""Studies whose answer is known, through the harness, the scorer's numbers, the rule and the
second computation. Each case is one that once gave a wrong answer with every check passing."""

from __future__ import annotations

import ast
import contextlib
import functools
import io
import json
import operator
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from logos_data import cells
from logos_dataset.seal import group_codes
from logos_design.check import sandbox_files
from logos_design.model import RowFilter
from logos_design.rules import comparison

from logos_execution import recount
from logos_execution.decide import Claimed, decide
from logos_execution.evidence import registered

HARNESS = sandbox_files()["harness.py"].decode("utf-8")
compiled = functools.cache(lambda source: compile(source, "harness.py", "exec"))
ARMS = {s: [{"column": "g", "op": "==", "value": v}] for s, v in (("a", "a"), ("b", "b"))}


@pytest.fixture
def study(tmp_path):
    def run(table, *, source=HARNESS, sesoi=0.1, groups=ARMS, positive=None, adjust=(), **more):
        amount = more.get("exposure")
        groups = None if amount else groups
        kind = "continuous" if positive is None else "binary"
        plan = {
            "mode": "full", "question_type": "compare_groups", "returns": "platform_method",
            "kind": kind, "outcome": "y", "positive_class": positive, "features": [],
            "scheme": "none", "configs": [], "metrics": [], "groups": groups,
            "adjust_for": list(adjust), **more,
        }  # fmt: skip
        (tmp_path / "plan.json").write_text(json.dumps(plan))
        table.to_parquet(tmp_path / "table.parquet")
        with contextlib.chdir(tmp_path), contextlib.redirect_stdout(io.StringIO()):
            exec(compiled(source), {"__name__": "__main__"})  # noqa: S102
        facts = json.loads((tmp_path / "facts.json").read_text())["estimate"]
        values = np.load(tmp_path / "estimate.npy")
        if not facts["finite"]:
            return facts["method"], None, None
        n = facts["n"] if amount else facts["n_a"] + facts["n_b"]
        ev = registered(*values, n, df=facts["df"])
        rule = comparison(sesoi=sesoi, higher_is_better=True, compared="A", reference="B",
                          groups=True)  # fmt: skip
        (said,) = decide([Claimed(key="k", design="d", member="H1", rule=rule, evidence=ev)],
                         within={}, family=None, level="confirmation")  # fmt: skip
        protocol = {
            "question_type": "compare_groups",
            "decisions": {"outcome": "y", "groups": groups, "exposure": amount},
            "data": {"outcome": "y", "outcome_kind": kind, "positive_class": positive},
            "adjust_for": list(adjust), "validation": {"group_by": []},
            "missing": {"primary": "multiple_imputation" if more.get("impute")
                        else "complete_case"},
        }  # fmt: skip
        item = {"method": facts["method"], "evidence": ev.model_dump()}
        second = recount.check(table, protocol, {"part": "sealed", "items": [item]})
        return said, second, ev

    return run


def test_a_row_filter_keeps_the_rows_the_harness_keeps():
    """Blank cells, the types a stored table has and a size given as text: the rows counted
    before a run and described after it are the rows it read."""
    held = ("is_class", "keeps", "mask")
    own = [x for x in ast.parse(HARNESS).body if getattr(x, "name", "") in held
           or isinstance(x, ast.Assign) and ast.unparse(x.targets[0]) == "OPS"]  # fmt: skip
    table = pd.DataFrame({
        "whole": pd.array([1, 2, 3, None], dtype="Int64"), "size": [1.0, 2.0, 3.0, None],
        "town": pd.array(["a", "b", "a", None], dtype="string"), "said": ["a", "b", "a", None],
        "yes": pd.array([True, False, True, None], dtype="boolean"),
        "told": ["1", "2", "None", None], "long": pd.array([2**60, 2**60 + 1, 2, None], "Int64"),
        "day": pd.Series(["2020-01-01", "2020-01-02 10:00", "2020-01-03", None],
                         dtype="datetime64[ns]"),
        "flag": [True, False, True, None],
    })  # fmt: skip
    run = {"np": np, "pd": pd, "operator": operator, "SimpleNamespace": SimpleNamespace,
           "TABLE": table}  # fmt: skip
    exec(ast.unparse(ast.Module(own, [])), run)  # noqa: S102
    asked = [(c, op, v) for c in ("whole", "size") for op, v in [
        ("==", 1), ("!=", 1), ("in", [1, 2]), ("not_in", [1]), ("<", "3"), (">=", 2),
        ("is_missing", None)]]  # fmt: skip
    asked += [(c, op, v) for c in ("town", "said") for op, v in [
        ("==", "a"), ("!=", "a"), ("in", ["b"]), ("not_in", ["b"]), ("is_missing", None)]]
    asked += [("yes", "==", True), ("yes", "!=", True), ("told", "<", 2), ("told", ">=", "2")]
    # a column Data corrected from words to numbers, or back, keeps the rows of its classes
    asked += [("whole", "==", "1"), ("size", "!=", "1"), ("told", "==", 1), ("whole", "in", ["1"]),
              ("told", "in", [1, 2]), ("size", "not_in", ["1.0"])]  # fmt: skip
    # yes or no asked for as 1, a day however it is written, an id too long for a decimal
    asked += [(c, op, 1) for c in ("yes", "flag") for op in ("==", "!=")]
    asked += [("day", op, v) for op in ("==", "!=")
              for v in ("2020-01-01", "2020-01-01T00:00:00", "2020-01-02 10:00:00")]
    asked += [("long", "==", 2**60), ("told", "in", ["1", None])]
    for column, op, value in asked:
        one = RowFilter(column=column, op=op, value=value)
        kept = cells.keeps(table, [one])
        assert kept.tolist() == run["mask"]([one.model_dump()]).tolist(), one.said()
        assert kept.tolist() == recount.side_of(table, [one.model_dump()]).tolist(), one.said()
        assert 0 < kept.sum() < 4 and kept[3] == (op == "is_missing"), one.said()
        if op == "==" and column in ("yes", "flag", "day", "long"):
            assert kept.sum() == (2 if column in ("yes", "flag") else 1), one.said()
        assert (column, op) != ("told", "in") or not kept[2], one.said()  # a blank is no "None"


def _blank_cells(n=1000):
    rng = np.random.default_rng(3)
    arm = rng.choice([1.0, 2.0, np.nan], n, p=[0.4, 0.4, 0.2])
    share = np.where(np.isnan(arm), 0.05, np.where(arm == 1, 0.6, 0.6))
    y = (rng.random(n) < share).astype(float)
    y[::40] = np.nan
    return pd.DataFrame({"g": arm, "y": y})


BY_NOT = {"a": [{"column": "g", "op": "==", "value": 1}],
          "b": [{"column": "g", "op": "!=", "value": 1}]}  # fmt: skip


def test_a_blank_cell_changes_neither_the_class_nor_the_group(study):
    """The two arms do alike; the 20% with no arm written fare badly and are in neither."""
    table = _blank_cells()
    said, second, ev = study(table, groups=BY_NOT, positive="1")
    full = table.dropna()
    assert ev.n == len(full) and second["state"] == "match"
    assert ev.estimate == pytest.approx(full.y[full.g == 1].mean() - full.y[full.g == 2].mean())
    assert said.conclusion != "better_meaningful"
    asked = {"a": BY_NOT["a"], "b": [{"column": "g", "op": "is_missing"}]}
    said, second, _ = study(table, groups=asked, positive="1")  # a blank asked for by name
    assert said.conclusion == "better_meaningful" and second["state"] == "match"


def test_the_second_computation_finds_the_faults_the_first_one_had(study):
    by_text = HARNESS.replace(
        'is_class(raw, PLAN["positive_class"]).astype(float)',
        '(raw.astype(str) == str(PLAN["positive_class"])).to_numpy(dtype=float)',
    ).replace("elif np.ptp(values) == 0:", "elif False:")
    blank_in = HARNESS.replace(
        "else column.notna())", "else column.notna() | True)"
    )
    assert HARNESS not in (by_text, blank_in)
    for source in (by_text, blank_in):
        _, second, _ = study(_blank_cells(), source=source, groups=BY_NOT, positive="1")
        assert second["state"] == "mismatch" and second["why"]


def test_an_outcome_of_one_value_is_no_evidence_of_no_difference(study):
    table = pd.DataFrame({"g": ["a", "b"] * 50, "y": "no"})
    said, *_ = study(table, positive="yes")
    assert said == "Not computed: the outcome holds one value in all 100 rows read"


def test_rare_events_do_not_read_as_no_difference_that_matters(study):
    """5% against 1%, 40 rows against 160, the size that matters 3 points: one study in ten said
    the two are alike, as two or no events leave Welch's interval no width."""
    rng, alike = np.random.default_rng(5), 0
    for _ in range(40):
        share = np.r_[np.full(40, 0.05), np.full(160, 0.01)]
        table = pd.DataFrame({"g": ["a"] * 40 + ["b"] * 160,
                              "y": np.where(rng.random(200) < share, "yes", "no")})  # fmt: skip
        said, second, _ = study(table, positive="yes", sesoi=0.03)
        if second is not None:
            assert second["state"] == "match"
            alike += said.conclusion == "equivalent"
    assert alike == 0


@pytest.mark.parametrize("amount", [False, True])
@pytest.mark.parametrize("how", [{}, {"impute": 5}])
def test_blanks_in_what_is_held_equal_are_not_read_as_an_effect(study, how, amount):
    """No difference, and a column that drives group and outcome blank in 30% of the rows. Filled
    with its median, 19 studies of 20 at this size found a difference."""
    rng, found = np.random.default_rng(7), 0
    for _ in range(8):
        x = rng.normal(size=1500)
        side = rng.random(1500) < 1 / (1 + np.exp(-1.2 * x))
        table = pd.DataFrame({"g": np.where(side, "a", "b"), "x": x,
                              "y": 1.5 * x + rng.normal(size=1500)})  # fmt: skip
        asked = dict(how)
        if amount:  # the same question of an amount in place of two groups
            table["g"] = 3 * x + rng.normal(size=1500) * 3
            asked["exposure"] = {"column": "g", "step": 3.0}
        table.loc[rng.random(1500) < 0.3, "x"] = np.nan
        said, second, ev = study(table, adjust=["x"], **asked)
        assert second["state"] == ("unproven" if how else "match")
        assert ev.n == (1500 if how else table.x.notna().sum())
        found += said.conclusion not in ("equivalent", "inconclusive")
    assert found <= 1


def _second(tmp_path, table, *, kind="continuous", question="describe", by=(), rules=(), **more):
    """The harness's answer and the second computation's, for a plan with units or a drawing."""
    positive = "yes" if kind == "binary" else None
    data = {"outcome": "y", "outcome_kind": kind, "positive_class": positive,
            "constraints": list(rules)}  # fmt: skip
    drawn = recount.drawing({"data": data})
    drawn = drawn and {
        "weight": drawn["weight"], "strata": drawn["stratum"], "clusters": drawn["cluster"]
    }
    plan = {
        "mode": "full", "question_type": question, "returns": "platform_method", "kind": kind,
        "outcome": "y", "positive_class": positive, "features": [], "scheme": "none",
        "configs": [], "metrics": [], "groups": None if question == "describe" else ARMS,
        "group_by": list(by), "survey": drawn, "adjust_for": [], **more,
    }  # fmt: skip
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    table.to_parquet(tmp_path / "table.parquet")
    with contextlib.chdir(tmp_path), contextlib.redirect_stdout(io.StringIO()):
        exec(compiled(HARNESS), {"__name__": "__main__"})  # noqa: S102
    facts = json.loads((tmp_path / "facts.json").read_text())["estimate"]
    n = facts.get("units") or facts.get("n") or facts["n_a"] + facts["n_b"]
    ev = registered(*np.load(tmp_path / "estimate.npy"), n, df=facts["df"])
    protocol = {
        "question_type": question, "decisions": {"outcome": "y", "groups": plan["groups"]},
        "data": data, "adjust_for": list(plan["adjust_for"]), "validation": {
            "group_by": list(by), "group_together": bool(more.get("group_together"))},
        "missing": {"primary": "complete_case"},
    }  # fmt: skip
    item = {"method": facts["method"], "evidence": ev.model_dump()}
    return ev, recount.check(table, protocol, {"part": "sealed", "items": [item]}), item, protocol


@pytest.mark.parametrize(("rows", "state"), [(300, "unproven"), (299, "mismatch")])
def test_an_estimator_of_the_study_is_held_to_the_rows_it_read(tmp_path, rows, state):
    """It gives the rows it read, 4,834 of 19 machines in a frozen run: no other answer."""
    rng = np.random.default_rng(4)
    t = pd.DataFrame({"g": rng.choice(["a", "b"], 300), "pc": np.arange(300) % 19,
                      "y": rng.normal(size=300)})  # fmt: skip
    _, _, item, protocol = _second(tmp_path, t, question="compare_groups", by=["pc"])
    item["method"] = "The estimator written for this study (clustered), t interval"
    item["evidence"]["n"] = rows
    found = recount.check(t, protocol, {"part": "sealed", "items": [item]})
    assert found["state"] == state


def test_one_row_of_the_class_too_many_is_another_count():
    """Stratified folds of unlike sizes: their mean share is not the share of the rows."""
    from sklearn.model_selection import StratifiedKFold

    y = np.random.default_rng(3).permutation(np.r_[np.ones(17), np.zeros(86)])
    table = pd.DataFrame({"y": np.where(y == 1, "yes", "no")})
    plan = {"question_type": "predict", "decisions": {"outcome": "y"},
            "data": {"outcome": "y", "outcome_kind": "binary", "positive_class": "yes"},
            "validation": {"scheme": "repeated_kfold", "folds": 5, "repeats": 2}}  # fmt: skip
    held = [y[t].mean() for r in range(2)
            for _, t in StratifiedKFold(5, shuffle=True, random_state=r).split(y, y)]

    def state(share, part, folds):
        arm = {"metric": "prevalence", "value": share, "folds": folds}
        return recount.shares(table, plan, {"part": part, "arms": [arm]})["state"]

    assert abs(np.mean(held) - y.mean()) > 1e-6
    assert state(np.mean(held), "development", 10) == state(17 / 103, "sealed", 1) == "unproven"
    assert state(np.mean(held) + 1 / 103, "development", 10) == "mismatch"
    assert state(18 / 103, "sealed", 1) == "mismatch"  # under one point apart


WEIGHED = ({"kind": "weights", "columns": ["w"], "value": None},
           {"kind": "survey_design", "columns": ["s", "c"],
            "value": {"stratum": ["s"], "cluster": ["c"]}})  # fmt: skip


@pytest.mark.parametrize(("question", "kind", "held"), [
    ("describe", "binary", ()), ("compare_groups", "continuous", ()),
    ("compare_groups", "continuous", ("x",)), ("compare_groups", "binary", ()),
])  # fmt: skip
def test_both_computations_follow_the_way_the_rows_were_drawn(tmp_path, question, kind, held):
    """Clusters numbered anew in each stratum, unequal weights, one weight blank."""
    rng = np.random.default_rng(8)
    n = 600
    s, c = np.arange(n) % 3, rng.integers(0, 8, n)
    y = 2.0 * s + rng.normal(size=(3, 8))[s, c] + rng.normal(size=n)
    w = np.array([1.0, 2.0, 7.0])[s] * rng.uniform(0.5, 1.5, n)
    t = pd.DataFrame({"g": rng.choice(["a", "b"], n), "s": s, "c": c, "w": w, "y": y})
    t["x"] = rng.normal(size=n)
    t.loc[5, "w"] = np.nan
    if kind == "binary":
        t["y"] = np.where(t.y > 3, "yes", "no")
    ev, second, item, protocol = _second(
        tmp_path, t, question=question, kind=kind, rules=WEIGHED, adjust_for=list(held)
    )
    assert second["state"] == "match" and second["interval"] and ev.n == 24
    assert ev.df <= 21
    # a run that forgot the weights is no answer to this plan
    item["method"] = item["method"].replace("; each row weighted by w", "")
    forgot = recount.check(t, protocol, {"part": "sealed", "items": [item]})
    assert forgot["state"] == "mismatch" and "weighs each row by w" in forgot["why"]


@pytest.mark.parametrize("by", [["pupil", "task"], ["pupil", "school"], ["pupil"]])
def test_both_computations_read_units_that_nest_cross_or_are_blank(tmp_path, by):
    rng = np.random.default_rng(9)
    pupil = rng.integers(0, 24, 300)
    t = pd.DataFrame({"g": np.where(pupil % 2, "a", "b"), "pupil": pupil.astype(float),
                      "task": rng.integers(0, 9, 300), "school": pupil // 4,
                      "y": rng.normal(size=24)[pupil] + rng.normal(size=300)})  # fmt: skip
    t.loc[:4, "pupil"] = np.nan
    ev, second, *_ = _second(tmp_path, t, question="compare_groups", by=by)
    assert second["state"] == "match" and second["interval"]
    # rows of pupils nobody named still belong to a school, and alone they are five more units
    assert ev.n == {"task": 9, "school": 6, "pupil": 29}[by[-1]]


@pytest.mark.parametrize("together", [True, False])
def test_the_same_columns_name_one_unit_together_or_two_that_cross(tmp_path, together):
    """Pupil 3 of one school is not pupil 3 of the next; a processor two machines share is one.
    The columns look the same, so the plan says which, and both computations read it."""
    rng = np.random.default_rng(3)
    school, nr = rng.integers(0, 6, 400), rng.integers(0, 8, 400)
    unit = rng.normal(size=48)[school * 8 + nr]
    name = [f"P{n}" + " " * (i % 2) for i, n in enumerate(nr)]  # typed with a space or without
    t = pd.DataFrame({"g": rng.choice(["a", "b"], 400), "school": school, "nr": name,
                      "y": unit + rng.normal(size=400)})  # fmt: skip
    ev, second, *_ = _second(tmp_path, t, question="compare_groups", by=["school", "nr"],
                             **({"group_together": True} if together else {}))  # fmt: skip
    assert second["state"] == "match" and ev.n == (48 if together else 6)
    if together:  # the rows kept aside are drawn by the same units
        assert len(set(group_codes(t, ["school", "nr"]))) == 48
