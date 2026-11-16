"""The family call of the workbench: a hypothesis with no family is left out of the task, and the
event of an outcome with two labels is named in the same call and checked against the labels."""

from __future__ import annotations

from logos_engine.harness import bound_workspace

from logos_experiment_design.workbench import families, state
from tests.workbench.test_design import _built


def test_a_hypothesis_with_no_family_is_left_out_of_the_task(tmp_path):
    _, ws, _ = _built(tmp_path)
    menus = dict(ws.get(state.MENU))
    left_out = sorted(menus)[-1]
    open_menus = {hid: options for hid, options in menus.items() if hid != left_out}
    with bound_workspace(ws):
        task = families._task(ws, open_menus, {})
    assert f"{left_out}:" not in task
    # positive control: a hypothesis that has a menu is in the task
    assert all(f"{hid}:" in task for hid in open_menus)


def test_the_task_and_the_schema_ask_for_the_event_of_an_outcome_with_two_labels(tmp_path):
    _, ws, _ = _built(tmp_path)
    menus = dict(ws.get(state.MENU))
    hid = sorted(menus)[0]
    events = {hid: ["no", "yes"]}
    with bound_workspace(ws):
        task = families._task(ws, menus, events)
    assert "'no' or 'yes'" in task
    schema = families._schema(menus, events)
    assert schema["properties"]["events"]["properties"] == {
        hid: {"type": "string", "enum": ["no", "yes"]}
    }
    assert schema["properties"]["events"]["required"] == [hid]


def test_an_event_that_is_not_a_label_of_the_outcome_is_refused(tmp_path):
    _, ws, _ = _built(tmp_path)
    menus = dict(ws.get(state.MENU))
    hid = sorted(menus)[0]
    picks = {h: options[0]["family"] for h, options in menus.items()}
    check = families._validate(menus, {hid: ["no", "yes"]})
    refused, problems = check({"families": picks, "events": {hid: "maybe"}}, None)
    assert refused is None and "is not a label of its outcome" in problems[0]
    # positive control: a label of the outcome passes
    accepted, problems = check({"families": picks, "events": {hid: "yes"}}, None)
    assert accepted is not None and problems == []


def test_a_family_of_an_event_is_on_the_menu_only_with_two_labels(tmp_path):
    _, ws, _ = _built(tmp_path)
    hid = sorted(ws.get(state.MENU))[0]
    with bound_workspace(ws):
        measures = dict(ws.get("measures") or {})
        logistic = {
            "family": "logistic_regression",
            "adjusts_for_covariates": True,
            "outcome_transform": None,
        }
        ws.put("measures", {**measures, hid: {"log_odds_ratio": [logistic]}}, state.Actor.code)
        ws.put(state.EVENT_OPTIONS, {}, state.Actor.code)
        assert families.menu(ws, hid) == []
        ws.put(state.EVENT_OPTIONS, {hid: ["no", "yes"]}, state.Actor.code)
        assert [o["family"] for o in families.menu(ws, hid)] == ["logistic_regression"]
