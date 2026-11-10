"""A column of the dictionary is never drawn as unmeasured, and a confounder code bars from the
adjustment set is declared as barred: the plan states it and says association only."""

import copy

import pytest
from logos_engine.harness import Actor

from logos_experiment_design.science.dag import backdoor_problems, dag_problems
from logos_experiment_design.tools.dag import limitations
from logos_experiment_design.workspace import put
from tests.support import world
from tests.support.world import call

BARRED = "Country"


def _bar(ws, **fields):
    rows = copy.deepcopy(ws.get("variables"))
    next(r for r in rows if r["column"] == BARRED).update(fields)
    put(ws, "variables", rows, Actor.code)


def _without_barred_in_set() -> dict:
    return {**world.DAG, "adjustment_set": [c for c in world.DAG["adjustment_set"] if c != BARRED]}


def test_a_dictionary_column_marked_not_measured_is_refused():
    dag = {
        "nodes": [
            {"name": "X", "measured": True},
            {"name": "Y", "measured": True},
            {"name": "Z", "measured": False},
        ],
        "edges": [["X", "Y"], ["Z", "X"], ["Z", "Y"]],
    }
    problems = dag_problems(dag, "X", "Y", {"X", "Y", "Z"})
    assert any("column of the dictionary" in p and "barred_confounders" in p for p in problems)
    assert dag_problems(dag, "X", "Y", {"X", "Y"}) == []  # positive control: not a column


def test_the_backdoor_check_ignores_a_barred_confounder_as_it_ignores_a_residual():
    dag = {
        "nodes": [
            {"name": "X", "measured": True},
            {"name": "Y", "measured": True},
            {"name": "Z", "measured": True},
        ],
        "edges": [["X", "Y"], ["Z", "X"], ["Z", "Y"]],
    }
    assert "open" in backdoor_problems(dag, "X", "Y", [])[0]
    assert backdoor_problems(dag, "X", "Y", [], barred=["Z"]) == []
    assert "adjusted for" in backdoor_problems(dag, "X", "Y", ["Z"], barred=["Z"])[0]


@pytest.mark.parametrize(
    ("fields", "reason"),
    [
        ({"time_axis": "concurrent"}, "does not place it before the exposure"),
        ({"role": "key"}, "it is a key"),
    ],
)
def test_a_barred_confounder_is_stated_with_the_reason_code_derives(fresh, fields, reason):
    ctx, ws = fresh
    _bar(ws, **fields)
    result = call(ctx, ws, "set_dag", **_without_barred_in_set(), barred_confounders=[BARRED])
    assert result["ok"] and result["barred_confounders"] == [BARRED]
    stored = ws.get("dags")["H1"]
    (barred,) = [i for i in stored["limitations"] if i["kind"] == "barred_confounding"]
    assert BARRED in barred["text"] and reason in barred["text"]
    assert "association" in barred["text"]
    assert any(i["kind"] == "emulation_not_held" for i in stored["limitations"])


def test_a_near_copy_of_the_outcome_is_barred(fresh):
    ctx, ws = fresh
    snapshot = copy.deepcopy(ws.get("snapshot"))
    snapshot.setdefault("profile", {}).setdefault("anomalies", []).append(
        {"kind": "near_copy", "columns": [BARRED, "JobSat"]}
    )
    put(ws, "snapshot", snapshot, Actor.code)
    result = call(ctx, ws, "set_dag", **_without_barred_in_set(), barred_confounders=[BARRED])
    assert result["ok"]
    (barred,) = [
        i for i in ws.get("dags")["H1"]["limitations"] if i["kind"] == "barred_confounding"
    ]
    assert "near copy of the outcome" in barred["text"]


def test_a_column_code_does_not_bar_is_refused_and_belongs_in_the_set(fresh):
    ctx, ws = fresh
    result = call(ctx, ws, "set_dag", **_without_barred_in_set(), barred_confounders=[BARRED])
    assert "may adjust" in result["error"] and BARRED in result["error"]


def test_an_empty_list_leaves_no_key_so_an_earlier_lock_keeps_its_bytes(fresh):
    ctx, ws = fresh
    assert call(ctx, ws, "set_dag", **world.DAG)["ok"]
    assert "barred_confounders" not in ws.get("dags")["H1"]


def test_a_column_that_is_no_longer_barred_leaves_the_limitation(fresh):
    ctx, ws = fresh
    _bar(ws, time_axis="concurrent")
    assert call(ctx, ws, "set_dag", **_without_barred_in_set(), barred_confounders=[BARRED])["ok"]
    dag = ws.get("dags")["H1"]
    kinds = {i["kind"] for i in limitations(ws, "H1", dag, "RemoteWork", "JobSat")}
    assert "barred_confounding" in kinds  # positive control: while it is barred the text is there
    _bar(ws, time_axis="before", role="covariate")
    found = limitations(ws, "H1", dag, "RemoteWork", "JobSat")
    assert not any(i["kind"] == "barred_confounding" for i in found)
    assert not any("(None)" in i["text"] for i in found)
